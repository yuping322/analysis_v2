#!/usr/bin/env python3
r"""
Regime-Conditional Dynamic Factor Strategy — Best Implementation
================================================================

Architecture:
  1. OHLCV Factors (9 from close/volume/amount — always available, 5500+ stocks)
  2. Parquet Augment (up to 19 parquet-saved factors — when available, 2025+)
  3. Regime Detection — CSI300 40d vol + A-stock breadth → 4 regimes
  4. Regime-Adaptive Signal — Different factor weights per regime
  5. Backtest — T+1 settlement, transaction costs, regime-adaptive cash overlay
  6. Validation — Walk-forward cross-validation

Usage:
    python3 scripts/best_strategy.py                                             # default
    python3 scripts/best_strategy.py --start 2025-01-01 --end 2026-07-03         # longer
    python3 scripts/best_strategy.py --walk-forward 4                            # CV
    python3 scripts/best_strategy.py --ohlcv-only                                # no parquet
    python3 scripts/best_strategy.py --long-test                                 # full Jan-Jul

Output: data_cache/temp/research/best_strategy_<ts>_<rand>/
  report.md, result.json, manifest.json, daily_equity.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ANALYSIS_V2 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ANALYSIS_V2))

DATA_CACHE = ANALYSIS_V2 / "data_cache"
FACTORS_DIR = DATA_CACHE / "factors"
STOCK_DIR = DATA_CACHE / "market_data" / "daily" / "stock_daily"
INDEX_DIR = DATA_CACHE / "market_data" / "daily" / "index_daily"
OUTPUT_BASE = DATA_CACHE / "temp" / "research"

# ═══════════════════════════════════════════════════════════════════
# FACTOR DEFINITIONS — using actual available data sources
# ═══════════════════════════════════════════════════════════════════

# OHLCV-derived: always available, any date range
OHLCV_FACTORS: dict[str, str] = {
    "price_1m": "pos",  # 21-day momentum
    "reversal_5d": "neg",  # 5d contrarian (factor=5d_ret, neg=buys losers)
    "reversal_1y": "neg",  # 252d reversal
    "vol_20": "neg",  # Low-vol anomaly
    "bbic": "pos",  # Bollinger %B dip-buy
    "cmf_20": "pos",  # Chaikin Money Flow
    "wvad": "pos",  # Williams VAD
    "amihud_20": "neg",  # Illiquidity (avoid)
    "turnover_20d_avg": "neg",  # Low turnover
}

# Parquet column → source file mapping
PARQUET_SOURCE = {
    # Strategy A (strategy_a, 601 dates: 2024-01-02 → 2026-07-03)
    "defense_quality_raw": "factors_strategy_a.parquet",
    "flow_net_mom_20": "factors_strategy_a.parquet",
    "liquidity_amihud": "factors_strategy_a.parquet",
    "defense_accrual_proxy": "factors_strategy_a.parquet",
    "defense_profitability": "factors_strategy_a.parquet",
    "defense_price_stability": "factors_strategy_a.parquet",
    "dim_quality": "factors_strategy_a.parquet",
    # Momentum (momentum, 831 dates: 2016-01-04 → 2026-12-31)
    "factor_momentum": "factors_momentum.parquet",
    "price_1m": "factors_momentum.parquet",
    "price_3m": "factors_momentum.parquet",
    "bbic": "factors_momentum.parquet",
    "reversal_1y": "factors_momentum.parquet",
    "volume_1m": "factors_momentum.parquet",
}

# Explicit directions for parquet factors
PARQUET_FACTORS: dict[str, str] = {
    "defense_quality_raw": "pos",
    "flow_net_mom_20": "pos",
    "liquidity_amihud": "neg",
    "defense_accrual_proxy": "neg",
    "defense_profitability": "pos",
    "defense_price_stability": "pos",
    "dim_quality": "pos",
    "factor_momentum": "pos",
    "price_1m": "pos",
    "price_3m": "pos",
    "bbic": "pos",
    "reversal_1y": "pos",
    "volume_1m": "neg",
}

# Regime-adaptive factor weights: {regime: {factor_prefix: weight_multiplier}}
# Weight = base * multiplier (base is 1.0 for OHLCV, 1.5 for parquet)
REGIME_FACTOR_WEIGHTS = {
    "RISK_ON": {
        "price_1m": 1.5,
        "reversal_5d": 0.5,
        "vol_20": 0.5,
        "defense": 0.7,
        "flow": 1.2,
        "defense_accrual": 0.5,
        "factor_momentum": 1.3,
        "bbic": 1.2,
    },
    "CAUTIOUS": {
        "price_1m": 1.0,
        "reversal_5d": 1.0,
        "vol_20": 1.2,
        "defense": 1.3,
        "flow": 1.0,
        "defense_accrual": 1.2,
        "factor_momentum": 1.0,
        "bbic": 1.0,
    },
    "DEFENSIVE": {
        "price_1m": 0.3,
        "reversal_5d": 1.2,
        "vol_20": 1.5,
        "defense": 1.8,
        "flow": 0.7,
        "defense_accrual": 1.5,
        "factor_momentum": 0.5,
        "bbic": 0.7,
    },
}


def _regime_factor_weight(name: str, regime: str) -> float:
    """Get regime-dependent weight multiplier for a factor."""
    if regime == "NORMAL" or regime == "EMPTY":
        return 1.0
    weights = REGIME_FACTOR_WEIGHTS.get(regime, {})
    for prefix, w in weights.items():
        if name.startswith(prefix):
            return w
    return 1.0


# ═══════════════════════════════════════════════════════════════════
# 1. Data Loading
# ═══════════════════════════════════════════════════════════════════


def _check_index_on_row(df: pd.DataFrame) -> pd.DataFrame:
    """Reset index if date/index_code is a column, not the index."""
    if "date" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
        df = df.copy()
        try:
            df["date"] = pd.to_datetime(df["date"])
        except Exception:
            pass
    return df


def load_market(start: str, end: str) -> dict[str, pd.DataFrame]:
    """Load OHLCV from stock_daily parquet partitions."""
    s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)
    records = []
    for pdir in sorted(STOCK_DIR.iterdir()):
        name = pdir.name
        if not name.startswith("date="):
            continue
        try:
            dt = pd.to_datetime(name.replace("date=", ""))
        except Exception:
            continue
        if dt < s_dt or dt > e_dt:
            continue
        for fp in pdir.glob("*.parquet"):
            try:
                df = pd.read_parquet(
                    fp,
                    columns=[
                        "symbol",
                        "close",
                        "high",
                        "low",
                        "volume",
                        "amount",
                        "turnover_rate",
                    ],
                )
            except Exception:
                continue
            df["date"] = dt
            records.append(df)
            break
    if not records:
        return {}
    pdf = pd.concat(records, ignore_index=True)
    pdf["symbol"] = pdf["symbol"].astype(str).str.lower()
    pdf = pdf.drop_duplicates(subset=["date", "symbol"])

    panels = {}
    for col in ["close", "high", "low", "volume", "amount", "turnover_rate"]:
        panels[col] = (
            pdf.pivot(index="date", columns="symbol", values=col)
            .sort_index()
            .astype(np.float32)
        )
    panels["ret"] = (
        panels["close"].pct_change().fillna(0).clip(-0.2, 0.2).astype(np.float32)
    )
    return panels


def load_index(index_code: str = "000300.SH") -> pd.DataFrame:
    """Load CSI300 close from index_daily parquet partitions."""
    idx_records = []
    for pdir in sorted(INDEX_DIR.iterdir()):
        if not pdir.name.startswith("date="):
            continue
        try:
            dt = pd.to_datetime(pdir.name[5:])
        except Exception:
            continue
        for fp in pdir.glob("*.parquet"):
            try:
                df = pd.read_parquet(fp, columns=["index_code", "close"])
            except Exception:
                continue
            df["index_code"] = df["index_code"].astype(str).str.lower()
            mask = df["index_code"].str.contains(index_code.lower()[:6], na=False)
            if mask.any():
                idx_records.append(
                    {"close": float(df.loc[mask, "close"].iloc[0]), "date": dt}
                )
            break
    if not idx_records:
        return pd.DataFrame()
    result = pd.DataFrame(idx_records).set_index("date").sort_index()
    result.index = pd.to_datetime(result.index)
    return result.astype(np.float32)


def load_parquet_factors(
    desired: dict[str, str], start: str, end: str
) -> dict[str, pd.DataFrame]:
    """Load parquet factor panels from per-date directories.

    Handles: duplicate symbols (aggregate by mean), sparse dates (3-day ffill),
    missing files/columns gracefully.

    Returns dict of {factor_name: DataFrame(date x symbol)}.
    """
    s_dt = pd.to_datetime(start) - pd.Timedelta(days=90)
    e_dt = pd.to_datetime(end)
    wanted = set(desired.keys())

    src_cols: dict[str, list[str]] = {}
    for name in wanted:
        fn = PARQUET_SOURCE.get(name)
        if fn:
            src_cols.setdefault(fn, []).append(name)

    collectors: dict[str, list[pd.Series]] = {n: [] for n in wanted}

    for year_dir in sorted(FACTORS_DIR.iterdir()):
        if not year_dir.is_dir() or not year_dir.name.isdigit():
            continue
        for date_dir in sorted(year_dir.iterdir()):
            if not date_dir.is_dir():
                continue
            try:
                dt = pd.to_datetime(date_dir.name)
            except Exception:
                continue
            if dt < s_dt or dt > e_dt:
                continue

            for fname, need_cols in src_cols.items():
                fp = date_dir / fname
                if not fp.exists():
                    continue
                try:
                    df = pd.read_parquet(fp)
                except Exception:
                    continue
                df["symbol"] = df["symbol"].astype(str).str.lower()
                have = [c for c in need_cols if c in df.columns]
                if not have:
                    continue

                sub = df[["symbol", *have]].dropna(subset=have, how="all")
                if sub.empty:
                    continue
                for col in have:
                    vals = sub[["symbol", col]].dropna()
                    if vals.duplicated(subset="symbol").any():
                        vals = vals.groupby("symbol")[col].mean().reset_index()
                    ser = vals.set_index("symbol")[col]
                    ser.name = dt
                    collectors[col].append(ser)

    result = {}
    for name, seq in collectors.items():
        if not seq:
            continue
        try:
            panel = pd.concat(seq, axis=1).T
            panel = panel.sort_index().astype(np.float32)
            panel = panel.replace([np.inf, -np.inf], np.nan)
            # Reindex to business days, ffill up to 3 days
            all_dates = pd.bdate_range(panel.index[0], panel.index[-1])
            panel = panel.reindex(all_dates).ffill(limit=3)
        except Exception:
            continue
        result[name] = panel
    return result


# ═══════════════════════════════════════════════════════════════════
# 2. OHLCV Factor Computation (vectorized, robust)
# ═══════════════════════════════════════════════════════════════════


def compute_ohlcv_factors(market: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Compute 9 factors from OHLCV data using vectorized operations."""
    close = market.get("close")
    high = market.get("high")
    low = market.get("low")
    ret = market.get("ret")
    volume = market.get("volume")
    amount = market.get("amount")
    turnover = market.get("turnover_rate")
    open_p = market.get("open")

    if close is None or ret is None or high is None or low is None:
        return {}

    eps = 1e-10
    out = {}

    def _clip(p, lo=0.01, hi=0.99):
        s = p.stack()
        lq, hq = float(s.quantile(lo)), float(s.quantile(hi))
        return p.clip(lower=lq, upper=hq)

    # 1. price_1m — 21-day cumulative return (vectorized log approach)
    log_rets = np.log1p(ret.clip(-0.095, 0.095).replace(0, eps))
    cum_log_21 = log_rets.rolling(21, min_periods=5).sum()
    out["price_1m"] = _clip(np.expm1(cum_log_21).fillna(0))

    # 2. reversal_5d — 5-day contrarian (direction=neg buys losers)
    out["reversal_5d"] = _clip(ret.rolling(5, min_periods=3).mean().fillna(0))

    # 3. reversal_1y — 252-day reversal (direction=neg buys losers)
    cum_log_252 = log_rets.rolling(252, min_periods=63).sum()
    out["reversal_1y"] = _clip(np.expm1(cum_log_252).fillna(0))

    # 4. vol_20 — 20-day return std
    vol20 = ret.rolling(20, min_periods=5).std().bfill(limit=3).fillna(ret.std())
    out["vol_20"] = _clip(vol20)

    # 5. bbic — Bollinger %B
    ma20 = close.rolling(20, min_periods=5).mean().bfill(limit=3)
    std20 = close.rolling(20, min_periods=5).std().bfill(limit=3)
    out["bbic"] = _clip(((close - ma20) / (2 * std20 + eps)).fillna(0))

    # 6. cmf_20 — Chaikin Money Flow
    hl = high - low
    c_l = close - low
    h_c = high - close
    mfv = ((c_l - h_c) / (hl + eps)) * volume
    out["cmf_20"] = _clip(
        (
            mfv.rolling(20, min_periods=5).sum()
            / (volume.rolling(20, min_periods=5).sum() + eps)
        )
        .bfill(limit=3)
        .fillna(0)
    )

    # 7. wvad — Williams VAD: mean of (C-O)/(H-L)*V over 20 days
    if open_p is not None and not open_p.empty and open_p.shape == close.shape:
        wvad_raw = ((close - open_p) / (hl + eps)) * volume
    else:
        wvad_raw = ret * volume
    out["wvad"] = _clip(
        wvad_raw.rolling(20, min_periods=5).mean().bfill(limit=3).fillna(0)
    )

    # 8. amihud_20 — Amihud illiquidity
    if amount is not None:
        amihud = (ret.abs() / (amount + eps)).rolling(20, min_periods=5).mean()
        amihud = amihud.replace([np.inf, -np.inf], np.nan).bfill(limit=3).fillna(0)
        out["amihud_20"] = _clip(amihud)

    # 9. turnover_20d_avg
    if turnover is not None:
        out["turnover_20d_avg"] = _clip(
            turnover.rolling(20, min_periods=5)
            .mean()
            .bfill(limit=3)
            .fillna(turnover.median())
        )

    return out


# ═══════════════════════════════════════════════════════════════════
# 3. Regime Detection
# ═══════════════════════════════════════════════════════════════════


def detect_regime(
    idx_close: pd.Series | pd.DataFrame,
    stock_close: pd.DataFrame | None = None,
) -> pd.Series:
    """Detect market regime from CSI300 vol + A-stock breadth.

    Returns series with index=date, values = RISK_ON|CAUTIOUS|DEFENSIVE|EMPTY.
    """
    if isinstance(idx_close, pd.DataFrame):
        idx_close = (
            idx_close["close"]
            if "close" in idx_close.columns
            else pd.Series(dtype=float)
        )
    if not isinstance(idx_close, pd.Series) or len(idx_close) < 10:
        return pd.Series("NORMAL", index=pd.DatetimeIndex([pd.Timestamp.today()]))

    idx_ret = idx_close.pct_change().dropna()

    # Volatility regime: 40-day rolling annualized
    vol = (idx_ret.rolling(40, min_periods=10).std() * np.sqrt(252)).dropna()
    if len(vol) < 5:
        return pd.Series("NORMAL", index=vol.index[:1])
    lv, hv = vol.quantile(0.33), vol.quantile(0.67)

    # Breadth regime: fraction of stocks > 0 on the day
    if (
        stock_close is not None
        and isinstance(stock_close, pd.DataFrame)
        and not stock_close.empty
    ):
        up = (stock_close.diff() > 0).sum(axis=1)
        tot = stock_close.notna().sum(axis=1).replace(0, np.nan)
        breadth = (up / tot).dropna()
        b_sma = breadth.rolling(20, min_periods=5).mean().dropna()
    else:
        b_sma = pd.Series(dtype=float)

    # Build regime
    common = vol.index.intersection(b_sma.index) if not b_sma.empty else vol.index
    if len(common) == 0:
        return pd.Series("NORMAL", index=pd.DatetimeIndex([pd.Timestamp.today()]))

    def _composite(v_val, b_val):
        if pd.isna(b_val):
            return "CAUTIOUS"
        if v_val >= hv and b_val <= 0.35:
            return "EMPTY"
        if b_val <= 0.35:
            return "DEFENSIVE"
        if b_val >= 0.50:
            return "RISK_ON"
        if v_val >= hv:
            return "CAUTIOUS"
        return "CAUTIOUS"

    regimes = pd.Series(index=common, dtype=object)
    for dt in common:
        v_val = vol.get(dt, np.nan)
        b_val = b_sma.get(dt, np.nan) if not b_sma.empty else np.nan
        regimes[dt] = _composite(v_val, b_val)

    return regimes


# ═══════════════════════════════════════════════════════════════════
# 4. Signal Construction (regime-adaptive)
# ═══════════════════════════════════════════════════════════════════


def rank_normalize(panel: pd.DataFrame, direction: str = "pos") -> pd.DataFrame:
    """Cross-sectional rank normalization to [-1, 1]."""
    ranks = panel.rank(axis=1, pct=True, na_option="keep")
    scaled = (ranks - 0.5) * 2
    sign = 1.0 if direction == "pos" else -1.0
    return scaled.fillna(0) * sign


def build_signal(
    factor_panels: dict[str, pd.DataFrame],
    directions: dict[str, str],
    available_names: list[str],
    regimes: pd.Series | None = None,
) -> pd.DataFrame:
    """Build equal-weight rank-normalized composite signal.

    When regimes provided, factor weights are regime-adaptive.
    """
    if not available_names:
        return pd.DataFrame(dtype=float)

    signals: list[pd.DataFrame] = []
    weight_sum = 0.0

    for name in available_names:
        panel = factor_panels.get(name)
        if panel is None or panel.empty:
            continue
        direction = directions.get(name, "pos")
        sig = rank_normalize(panel, direction)

        weight = 1.0
        if regimes is not None and not regimes.empty:
            # Per-date weight adaptation
            for dt in sig.index:
                if dt in regimes.index:
                    r = regimes.loc[dt]
                    w = _regime_factor_weight(name, r)
                    sig.loc[dt] *= w
                    if dt == sig.index[0]:
                        weight = w

        signals.append(sig)
        weight_sum += weight

    if not signals:
        return pd.DataFrame(dtype=float)

    # Align to common date index
    common_idx = signals[0].index
    for s in signals[1:]:
        common_idx = common_idx.intersection(s.index)

    if len(common_idx) == 0:
        return pd.DataFrame(dtype=float)

    aligned = [s.loc[common_idx] for s in signals]
    return sum(aligned) / max(len(aligned), 1)


# ═══════════════════════════════════════════════════════════════════
# 5. Backtest
# ═══════════════════════════════════════════════════════════════════


@dataclass
class BacktestResult:
    equity: pd.Series
    daily_returns: pd.Series
    turnover: pd.Series
    positions: pd.DataFrame

    def is_empty(self) -> bool:
        return self.equity.empty or len(self.equity) < 5


def run_backtest(
    signal: pd.DataFrame,
    close: pd.DataFrame,
    ret: pd.DataFrame,
    cfg: Any,
    regimes: pd.Series | None = None,
) -> BacktestResult:
    """Run backtest with regime-conditional cash overlay and transaction costs.

    Key mechanics:
    - T+1 settlement: sell/buy at prev day close, MTM at current day close
    - Transaction costs: 3bp commission + 10bp stamp (sell) + 10bp slippage
    - Rebalance every `rebalance_freq` days, first day always rebalances
    - Regime-adaptive position scaling (RISK_ON=100%, CAUTIOUS=75%, DEFENSIVE=15%, EMPTY=0%)
    """
    common_dates = sorted(
        signal.index.intersection(close.index).intersection(ret.index)
    )
    common_symbols = sorted(set(signal.columns) & set(close.columns) & set(ret.columns))
    if len(common_dates) < 10:
        return BacktestResult(
            equity=pd.Series(dtype=float),
            daily_returns=pd.Series(dtype=float),
            turnover=pd.Series(dtype=float),
            positions=pd.DataFrame(),
        )

    sig = signal.loc[common_dates, common_symbols]
    c_px = close.loc[common_dates, common_symbols]

    rebalance_dates = set(common_dates[0 :: cfg.rebalance_freq])
    is_first_rebalance = True

    # Pre-compute position scales per date
    pos_scale_map: dict[pd.Timestamp, float] = {}
    if regimes is not None:
        for dt in common_dates:
            r = regimes.get(dt, "NORMAL") if dt in regimes.index else "NORMAL"
            pos_scale_map[dt] = {
                "DEFENSIVE": cfg.defensive_position_scale,
                "CAUTIOUS": cfg.cautious_position_scale,
                "EMPTY": 0.0,
                "RISK_ON": 1.0,
                "NORMAL": 1.0,
            }.get(r, 1.0)

    cash = float(cfg.initial_capital)
    holdings: dict[str, float] = {}
    turnover_records: list[float] = []
    equity_curve: list[float] = []
    ret_curve: list[float] = []

    for i, date in enumerate(common_dates):
        dt = pd.Timestamp(date)
        prev_dt = pd.Timestamp(common_dates[i - 1]) if i > 0 else dt

        # ── Record initial state ──
        if i == 0:
            eq_val = cash  # all cash, no positions
            equity_curve.append(eq_val)
            ret_curve.append(0.0)
            turnover_records.append(0.0)
            continue

        # ── MTM at current day close (BEFORE rebalance) ──
        current_val = 0.0
        for s in list(holdings.keys()):
            px = float(c_px.loc[dt, s]) if s in c_px.columns else float("nan")
            if pd.notna(px) and px > 0:
                current_val += holdings[s] * px
            else:
                holdings.pop(s, None)
        portfolio_val = cash + current_val

        # ── EMPTY liquidation (any day) ──
        if regimes is not None and dt in regimes.index and regimes.loc[dt] == "EMPTY":
            for s in list(holdings.keys()):
                px = float(c_px.loc[prev_dt, s]) if s in c_px.columns else 0
                if pd.notna(px) and px > 0:
                    sell_val = holdings[s] * px
                    cost = sell_val * (cfg.commission_rate + cfg.stamp_tax_rate)
                    cash += sell_val - cost
            holdings.clear()

        # ── Rebalance ──
        turnover = 0.0
        if (is_first_rebalance or date in rebalance_dates) and dt in sig.index:
            is_first_rebalance = False
            sig_today = sig.loc[dt].dropna()
            if len(sig_today) >= max(5, cfg.top_n // 3):
                pos_scale = pos_scale_map.get(dt, 1.0)
                available = cash * pos_scale

                n_pick = min(cfg.top_n, len(sig_today))
                selected = sig_today.nlargest(n_pick)

                # Sell exited positions (at prev_dt close for T+1)
                for s in list(holdings.keys()):
                    if s not in selected.index:
                        px = float(c_px.loc[prev_dt, s]) if s in c_px.columns else 0
                        if pd.notna(px) and px > 0:
                            sell_val = holdings[s] * px
                            cost = sell_val * (cfg.commission_rate + cfg.stamp_tax_rate)
                            cash += sell_val - cost
                            turnover += sell_val
                        holdings.pop(s, None)

                # Weight signal
                sig_abs = selected.abs()
                sig_sum = sig_abs.sum()
                weights = (
                    sig_abs / sig_sum
                    if sig_sum > 1e-10
                    else pd.Series(1.0 / n_pick, index=selected.index)
                )

                for s in selected.index:
                    px = float(c_px.loc[prev_dt, s]) if s in c_px.columns else 0
                    if pd.notna(px) and px <= cfg.min_price:
                        continue

                    target_val = available * weights[s]
                    if s in holdings:
                        curr_val = holdings[s] * px
                        delta = target_val - curr_val
                        if abs(delta) / max(curr_val, 1) > 0.05:
                            if delta > 0:
                                cost_d = delta * (
                                    1 + cfg.commission_rate + cfg.slippage
                                )
                                if cost_d <= cash:
                                    holdings[s] += delta / px
                                    cash -= cost_d
                                    turnover += delta
                            else:
                                sell_d = -delta
                                cost_d = sell_d * (
                                    cfg.commission_rate + cfg.stamp_tax_rate
                                )
                                cash += sell_d - cost_d
                                holdings[s] -= sell_d / px
                                if holdings[s] < 0.001:
                                    holdings.pop(s, None)
                                turnover += sell_d
                    else:
                        spend = min(
                            target_val, cash / (1 + cfg.commission_rate + cfg.slippage)
                        )
                        if spend < px * 100:
                            continue
                        shares = spend / px
                        shares_cost = (
                            shares * px * (1 + cfg.commission_rate + cfg.slippage)
                        )
                        if shares_cost <= cash:
                            holdings[s] = shares
                            cash -= shares_cost
                            turnover += spend

        # ── Record equity value (AFTER rebalance) ──
        after_val = cash
        for s in holdings:
            px = float(c_px.loc[dt, s]) if s in c_px.columns else 0
            if pd.notna(px) and px > 0:
                after_val += holdings[s] * px
        ret_curve.append(
            after_val / equity_curve[-1] - 1 if len(equity_curve) >= 1 else 0.0
        )
        equity_curve.append(after_val)
        turnover_records.append(turnover / max(portfolio_val, 1))

    return BacktestResult(
        equity=pd.Series(equity_curve, index=common_dates),
        daily_returns=pd.Series(ret_curve, index=common_dates),
        turnover=pd.Series(turnover_records, index=common_dates),
        positions=pd.DataFrame(),
    )


def compute_metrics(
    bt: BacktestResult,
    cfg: Any,
    benchmark: pd.Series | None = None,
) -> dict[str, Any]:
    """Compute performance metrics."""
    if bt.is_empty():
        return {"error": "Insufficient data"}

    eq = bt.equity
    dr = bt.daily_returns
    tv = bt.turnover

    n_days = max(len(dr) - 1, 1)
    ann_scale = 252.0 / n_days

    total_ret = float((eq.iloc[-1] / cfg.initial_capital - 1) * 100)
    ann_ret = float((1 + total_ret / 100) ** ann_scale - 1) * 100

    mean_dr = float(dr.mean())
    std_dr = float(dr.std())
    sharpe = float(mean_dr / max(std_dr, 1e-10) * np.sqrt(252))

    cummax = eq.cummax()
    dd = (eq - cummax) / cummax * 100
    max_dd = float(dd.min())
    dd_end_idx = dd.idxmin()

    calmar = (
        float((total_ret / 100) / max(abs(max_dd) / 100, 0.01))
        if abs(max_dd) > 0.01
        else float("inf")
    )

    neg_dr = dr[dr < 0]
    dd_sd = float(np.sqrt(np.mean(neg_dr**2)) * np.sqrt(252)) if len(neg_dr) > 0 else 0
    sortino = float((ann_ret / 100) / max(dd_sd, 0.001))

    win_rate = float((dr > 0).mean() * 100)
    vol_pct = float(std_dr * np.sqrt(252) * 100)

    bench_ret = 0.0
    if benchmark is not None:
        bm = benchmark.reindex(eq.index).dropna()
        if len(bm) >= 2:
            bench_ret = float((bm.iloc[-1] / bm.iloc[0] - 1) * 100)

    avg_turnover = float(tv.mean() * 100) if len(tv) > 0 else 0.0

    return {
        "total_return_pct": round(total_ret, 2),
        "annual_return_pct": round(ann_ret, 2),
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2),
        "calmar_ratio": round(calmar, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "max_drawdown_end": str(dd_end_idx.date())
        if hasattr(dd_end_idx, "date")
        else str(dd_end_idx),
        "volatility_pct": round(vol_pct, 2),
        "win_rate_pct": round(win_rate, 1),
        "benchmark_return_pct": round(bench_ret, 2),
        "excess_return_pct": round(total_ret - bench_ret, 2),
        "avg_turnover_pct": round(avg_turnover, 2),
        "n_trading_days": n_days,
        "final_capital": float(eq.iloc[-1]),
    }


# ═══════════════════════════════════════════════════════════════════
# 7. Walk-Forward
# ═══════════════════════════════════════════════════════════════════


def run_walk_forward(cfg: Any) -> dict[str, Any]:
    """Run walk-forward cross-validation with N folds."""
    total_dates = pd.bdate_range(cfg.start, cfg.end)
    if len(total_dates) < cfg.walk_forward_folds * 5:
        return {"walk_forward": {"error": "Insufficient dates"}}

    fold_size = len(total_dates) // cfg.walk_forward_folds
    folds = []
    sharpes = []

    for fold in range(cfg.walk_forward_folds):
        fs = total_dates[fold * fold_size]
        fe = total_dates[(fold + 1) * fold_size - 1]
        if fold == cfg.walk_forward_folds - 1:
            fe = total_dates[-1]

        result = run_pipeline(
            start=fs.strftime("%Y-%m-%d"),
            end=fe.strftime("%Y-%m-%d"),
            top_n=cfg.top_n,
            rebalance_freq=cfg.rebalance_freq,
            ohlcv_only=cfg.ohlcv_only,
        )
        m = result.get("metrics", {})
        if "error" not in m:
            folds.append(
                {
                    "fold": fold + 1,
                    "start": str(fs.date()),
                    "end": str(fe.date()),
                    "sharpe": m.get("sharpe_ratio", 0),
                    "ret": m.get("total_return_pct", 0),
                    "dd": m.get("max_drawdown_pct", 0),
                }
            )
            sharpes.append(m.get("sharpe_ratio", 0))

    n = len(sharpes)
    return {
        "walk_forward": {
            "n_folds": n,
            "mean_sharpe": round(float(np.mean(sharpes)), 2) if n else 0,
            "std_sharpe": round(float(np.std(sharpes)), 2) if n else 0,
            "min_sharpe": round(float(min(sharpes)), 2) if n else 0,
            "max_sharpe": round(float(max(sharpes)), 2) if n else 0,
            "folds": folds,
        }
    }


# ═══════════════════════════════════════════════════════════════════
# 8. Pipeline
# ═══════════════════════════════════════════════════════════════════


def run_pipeline(
    start: str = "2026-01-05",
    end: str = "2026-07-01",
    top_n: int = 30,
    rebalance_freq: int = 5,
    ohlcv_only: bool = False,
    quiet: bool = False,
) -> dict[str, Any]:
    """End-to-end: load data → compute factors → detect regime → signal → backtest."""
    t0 = time.time()
    if not quiet:
        print(
            f"\n  Loading data: {start} → {end} (top-N={top_n}, rebalance={rebalance_freq}d)"
        )

    # 1. Load OHLCV market data
    market = load_market(start, end)
    if not market or "close" not in market:
        return {"error": "No market data", "metrics": {"error": "No market data"}}
    close, ret = market["close"], market["ret"]
    n_stocks = close.shape[1]
    if not quiet:
        print(f"  Market: {len(close)} dates × {n_stocks} stocks")

    # 2. Compute OHLCV factors
    ohlcv_panels = compute_ohlcv_factors(market)
    if not quiet:
        print(f"  OHLCV factors: {len(ohlcv_panels)} / {len(OHLCV_FACTORS)}")

    # 3. Load parquet factors
    parquet_panels: dict[str, pd.DataFrame] = {}
    if not ohlcv_only:
        parquet_panels = load_parquet_factors(PARQUET_FACTORS, start, end)
        if not quiet:
            print(f"  Parquet factors: {len(parquet_panels)} / {len(PARQUET_FACTORS)}")

    # 4. Merge
    all_factors: dict[str, pd.DataFrame] = {}
    all_factors.update(ohlcv_panels)
    all_factors.update(parquet_panels)
    available_names = list(all_factors.keys())
    if not available_names:
        return {"error": "No factors", "metrics": {"error": "No factors"}}
    if not quiet:
        print(f"  Total factors: {len(available_names)}")

    # 5. Load index + Regime
    idx = load_index()
    regimes = pd.Series(dtype=object)
    if idx is not None and len(idx) > 10:
        regimes = detect_regime(idx["close"], market.get("close"))
        if not quiet and not regimes.empty:
            rc = regimes.value_counts().to_dict()
            print(f"  Regime: {rc}")

    # 6. Build composite signal (regime-adaptive)
    directions = dict(OHLCV_FACTORS)
    if not ohlcv_only:
        directions.update(PARQUET_FACTORS)
    signal = build_signal(
        all_factors, directions, available_names, regimes if not regimes.empty else None
    )
    if signal.empty:
        return {"error": "Empty signal", "metrics": {"error": "Empty signal"}}

    # 7. Backtest config
    @dataclass
    class _BtConfig:
        start: str = ""
        end: str = ""
        initial_capital: float = 1_000_000.0
        top_n: int = 30
        rebalance_freq: int = 5
        commission_rate: float = 0.0003
        stamp_tax_rate: float = 0.001
        slippage: float = 0.001
        defensive_position_scale: float = 0.15
        cautious_position_scale: float = 0.75
        min_price: float = 2.0
        ohlcv_only: bool = False

    cfg = _BtConfig(
        start=start,
        end=end,
        top_n=top_n,
        rebalance_freq=rebalance_freq,
        ohlcv_only=ohlcv_only,
    )
    bt = run_backtest(signal, close, ret, cfg, regimes if not regimes.empty else None)

    # 8. Metrics
    metrics = compute_metrics(
        bt, cfg, idx["close"] if idx is not None and "close" in idx.columns else None
    )

    elapsed = time.time() - t0
    if not quiet:
        print(
            f"\n  Result: Sharpe={metrics.get('sharpe_ratio', 0):.2f}  "
            f"Ret={metrics.get('total_return_pct', 0):+.2f}%  "
            f"DD={metrics.get('max_drawdown_pct', 0):.2f}%  "
            f"({elapsed:.1f}s)"
        )

    return {"metrics": metrics, "bt": bt, "available_names": available_names}


# ═══════════════════════════════════════════════════════════════════
# 9. Output Saving
# ═══════════════════════════════════════════════════════════════════


def save_output(
    result: dict[str, Any],
    config: Any,
    elapsed: float,
    extras: dict[str, Any] | None = None,
) -> Path:
    """Save run outputs."""
    run_id = (
        f"best_strategy_"
        f"{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}_"
        f"{np.random.randint(100000, 999999)}"
    )
    out_dir = OUTPUT_BASE / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = result.get("metrics", {})
    bt = result.get("bt")
    available = result.get("available_names", [])

    # result.json
    serializable = {
        "metrics": metrics,
        "n_factors": len(available),
        "actual_parquet_factors": [n for n in available if n in PARQUET_FACTORS],
        "actual_ohlcv_factors": [n for n in available if n in OHLCV_FACTORS],
        "config": {
            "start": config.start,
            "end": config.end,
            "top_n": config.top_n,
            "rebalance_freq": config.rebalance_freq,
            "ohlcv_only": config.ohlcv_only,
        },
    }
    if extras:
        serializable.update(extras)
    (out_dir / "result.json").write_text(
        json.dumps(serializable, indent=2, ensure_ascii=False)
    )

    # report.md
    report_lines = [
        "# Regime-Conditional Factor Strategy — Report",
        "",
        f"**Period**: {config.start} → {config.end}  |  "
        f"**Top-N**: {config.top_n}  |  "
        f"**Rebalance**: {config.rebalance_freq}d  |  "
        f"**Factors**: {len(available)} ({sum(1 for n in available if n in OHLCV_FACTORS)} OHLCV + {sum(1 for n in available if n in PARQUET_FACTORS)} Parquet)",
        "",
        "---\n",
        "## Performance Summary",
        "| Metric | Strategy | CSI300 | Excess |",
        "|--------|----------|--------|--------|",
        f"| Total Return | {metrics.get('total_return_pct', 0):+.2f}% | {metrics.get('benchmark_return_pct', 0):+.2f}% | {metrics.get('excess_return_pct', 0):+.2f}% |",
        f"| Annual Return | {metrics.get('annual_return_pct', 0):+.2f}% | — | — |",
        f"| Volatility | {metrics.get('volatility_pct', 0):.2f}% | — | — |",
        f"| Sharpe | {metrics.get('sharpe_ratio', 0):.2f} | — | — |",
        f"| Sortino | {metrics.get('sortino_ratio', 0):.2f} | — | — |",
        f"| Calmar | {metrics.get('calmar_ratio', 0):.2f} | — | — |",
        f"| Max DD | {metrics.get('max_drawdown_pct', 0):.2f}% | — | — |",
        f"| Win Rate | {metrics.get('win_rate_pct', 0):.1f}% | — | — |",
        f"| Turnover | {metrics.get('avg_turnover_pct', 0):.2f}% | — | — |",
        f"| Final Capital | ¥{metrics.get('final_capital', 0):,.0f} | — | — |",
        "",
        f"**Factor Types**: {'OHLCV-only' if config.ohlcv_only else 'OHLCV + Parquet'}",
        "**Trading Costs**: commission 0.03% + stamp 0.1%(sell) + slippage 0.1%",
        "**Regime**: CSI300 40d vol + A-stock 20d breadth → 4 states",
        "",
        "### Factors Used",
        "",
        "| Name | Type | Direction |",
        "|------|------|-----------|",
    ]
    for n in available:
        t = "Parquet" if n in PARQUET_FACTORS else "OHLCV"
        d = (OHLCV_FACTORS if n in OHLCV_FACTORS else PARQUET_FACTORS).get(n, "pos")
        report_lines.append(f"| {n} | {t} | {d} |")
    report_lines.append("")

    if extras and "walk_forward" in extras:
        wf = extras["walk_forward"].get("walk_forward", {})
        report_lines.extend(
            [
                "## Walk-Forward Validation",
                "",
                "| Metric | Value |",
                "|--------|-------|",
                f"| Folds | {wf.get('n_folds', 0)} |",
                f"| Mean Sharpe | {wf.get('mean_sharpe', 0):.2f} ± {wf.get('std_sharpe', 0):.2f} |",
                f"| Min/Max | {wf.get('min_sharpe', 0):.2f} / {wf.get('max_sharpe', 0):.2f} |",
                "",
                "### Fold Details",
                "| Fold | Period | Sharpe | Return | DD |",
                "|------|--------|--------|--------|----|",
            ]
        )
        for f in wf.get("folds", []):
            report_lines.append(
                f"| {f['fold']} | {f['start']}→{f['end']} | {f['sharpe']:.2f} | {f['ret']:+.2f}% | {f['dd']:.2f}% |"
            )
        report_lines.append("")

    (out_dir / "report.md").write_text("\n".join(report_lines))

    # Daily equity
    if bt and hasattr(bt, "equity") and bt.equity is not None and not bt.equity.empty:
        daily = pd.DataFrame(
            {
                "equity": bt.equity,
                "daily_return": bt.daily_returns,
                "turnover": bt.turnover,
            }
        )
        daily.to_parquet(out_dir / "daily_equity.parquet")

    git_sha = "unknown"
    try:
        import subprocess as sp

        git_sha = sp.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except Exception:
        pass
    manifest = {
        "command": "best_strategy",
        "start": config.start,
        "end": config.end,
        "top_n": config.top_n,
        "rebalance_freq": config.rebalance_freq,
        "exit_code": 0,
        "elapsed_seconds": round(elapsed, 1),
        "git_sha": git_sha,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return out_dir


# ═══════════════════════════════════════════════════════════════════
# 10. Main
# ═══════════════════════════════════════════════════════════════════


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Regime-Conditional Dynamic Factor Strategy",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--start", default="2024-01-02")
    parser.add_argument("--end", default="2026-07-03")
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--rebalance", type=int, default=5)
    parser.add_argument("--walk-forward", type=int, default=0)
    parser.add_argument("--ohlcv-only", action="store_true")
    parser.add_argument("--long-test", action="store_true")
    args = parser.parse_args()

    class _Cfg:
        start = "2024-01-02" if args.long_test else args.start
        end = "2026-07-03" if args.long_test else args.end
        top_n = args.top_n
        rebalance_freq = args.rebalance
        ohlcv_only = args.ohlcv_only
        initial_capital = 1_000_000.0
        commission_rate = 0.0003
        stamp_tax_rate = 0.001
        slippage = 0.001
        defensive_position_scale = 0.15
        cautious_position_scale = 0.75
        min_price = 2.0
        walk_forward_folds = 0

    cfg = _Cfg()
    t0 = time.time()

    # Walk-forward
    if args.walk_forward >= 2:
        cfg.walk_forward_folds = args.walk_forward
        print(
            f"\n  Walk-forward ({cfg.walk_forward_folds} folds): {cfg.start} → {cfg.end}"
        )
        wf = run_walk_forward(cfg)
        wf_data = wf.get("walk_forward", {})
        if "error" not in wf_data:
            for f in wf_data.get("folds", []):
                print(
                    f"  Fold {f['fold']}: Sharpe={f['sharpe']:8.2f}  Ret={f['ret']:+8.2f}%  DD={f['dd']:7.2f}%"
                )
            out_dir = save_output(
                {"metrics": {}, "available_names": []}, cfg, time.time() - t0, extras=wf
            )
            print(f"  Output: {out_dir}")
        else:
            print(f"  Walk-forward failed: {wf_data.get('error')}")
        return 0

    # Main run
    result = run_pipeline(
        start=cfg.start,
        end=cfg.end,
        top_n=cfg.top_n,
        rebalance_freq=cfg.rebalance_freq,
        ohlcv_only=cfg.ohlcv_only,
    )
    if not result or "error" in result:
        print(f"\n  ERROR: {result.get('error', 'Unknown')}")
        return 1

    metrics = result.get("metrics", {})
    if "error" in metrics:
        print(f"\n  ERROR: {metrics['error']}")
        return 1

    elapsed = time.time() - t0

    # Print report
    print(f"\n{'=' * 62}")
    print("  REGIME-CONDITIONAL FACTOR STRATEGY")
    print(f"{'=' * 62}")
    print(f"  Period:       {cfg.start} → {cfg.end}")
    print(f"  Days:         {metrics.get('n_trading_days', '?')}  Time: {elapsed:.1f}s")
    print(f"  Top-N:        {cfg.top_n}  |  Rebalance: {cfg.rebalance_freq}d")
    print(f"\n  {'':20s} {'Strategy':>10s} {'Benchmark':>10s} {'Excess':>10s}")
    print(f"  {'─' * 50}")
    print(
        f"  {'Total Return':20s}  {metrics.get('total_return_pct', 0):>+8.2f}%  "
        f"{metrics.get('benchmark_return_pct', 0):>+8.2f}%  "
        f"{metrics.get('excess_return_pct', 0):>+8.2f}%"
    )
    print(f"  {'Annual Return':20s}  {metrics.get('annual_return_pct', 0):>+8.2f}%")
    print(f"  {'Sharpe':20s}  {metrics.get('sharpe_ratio', 0):>8.2f}")
    print(f"  {'Sortino':20s}  {metrics.get('sortino_ratio', 0):>8.2f}")
    print(f"  {'Calmar':20s}  {metrics.get('calmar_ratio', 0):>8.2f}")
    print(f"  {'Max DD':20s}  {metrics.get('max_drawdown_pct', 0):>+8.2f}%")
    print(f"  {'Volatility':20s}  {metrics.get('volatility_pct', 0):>8.2f}%")
    print(f"  {'Win Rate':20s}  {metrics.get('win_rate_pct', 0):>7.1f}%")
    print(f"  {'Turnover':20s}  {metrics.get('avg_turnover_pct', 0):>7.2f}%")
    print(f"  {'Final':20s}  ¥{metrics.get('final_capital', 0):>10,.0f}")
    n_ohlcv = sum(1 for n in result.get("available_names", []) if n in OHLCV_FACTORS)
    n_pq = sum(1 for n in result.get("available_names", []) if n in PARQUET_FACTORS)
    print(f"  {'Factors':20s}  {n_ohlcv}O + {n_pq}P = {n_ohlcv + n_pq}")
    print(f"{'=' * 62}\n")

    # Save output
    out_dir = save_output(result, cfg, elapsed)
    print(f"  Output: {out_dir}")
    print(f"  Report: {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
