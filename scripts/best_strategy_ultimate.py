#!/usr/bin/env python3
"""
Best Strategy Ultimate — Regime-Conditional Factor Composite (Fixed)
====================================================================

KEY FIXES (v2):
  1. Removed 7 factors with no real data (financial & risk factors are
     NaN placeholder files on most dates → only 9 truly available)
  2. Fixed deployable: sell ALL holdings, then deploy (1 - cash_ratio) * cash
     (old code couldn't rotate in DEFENSIVE: deployable was 0)
  3. Tightened regime thresholds: DEFENSIVE ≤ 0.28, added vol confirmation
  4. Reduced DEFENSIVE cash ratio from 0.50 to 0.30
  5. Signal symbols properly filtered at construction time
  6. Output to data_cache/temp/research/ per project conventions
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────
AV2 = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
assert AV2.exists(), f"analysis_v2 not found: {AV2}"
DATA_CACHE = AV2 / "data_cache"
FACTORS_DIR = DATA_CACHE / "factors"
MKT_DIR = DATA_CACHE / "market_data" / "daily" / "stock_daily"
IDX_DIR = DATA_CACHE / "market_data" / "daily" / "index_daily"
OUTPUT_BASE = AV2 / DATA_CACHE / "temp" / "research"

# ── Factor definitions (only factors with real data) ────────────
# Verified: factors_financial.parquet = 1 NaN row on most dates (pb_ratio/yoy_eps/ocfp/yoy_roe/gross_margin MIA)
#           factors_risk_factors.parquet = 1 NaN row on most dates (max_drawdown_20/volatility_20 MIA)
#           factors_momentum.parquet has price_1m/volume_1m/reversal_1y with 4249-4299/5527 non-null
# So we keep the 9 factors that actually work:
#   strategy_a (4): dim_quality, liquidity_amihud, flow_net_mom_20, defense_accrual_proxy
#   momentum  (3):  price_1m, volume_1m, reversal_1y
#   volume    (2):  cmf_20, wvad

FACTOR_DEFS: list[tuple[str, str, str, str]] = [
    # Strategy A (available daily, 5439+ rows)
    ("dim_quality", "factors_strategy_a.parquet", "pos", "Quality"),
    ("flow_net_mom_20", "factors_strategy_a.parquet", "pos", "Flow"),
    ("defense_accrual_proxy", "factors_strategy_a.parquet", "neg", "Quality"),
    ("liquidity_amihud", "factors_strategy_a.parquet", "neg", "Liquidity"),
    # Momentum (available ~94 dates, 4299-4249/5527 non-null)
    ("price_1m", "factors_momentum.parquet", "pos", "Momentum"),
    ("volume_1m", "factors_momentum.parquet", "pos", "Momentum"),
    ("reversal_1y", "factors_momentum.parquet", "neg", "Momentum"),
    # Volume (available daily, 4225-4299/5527 non-null)
    ("cmf_20", "factors_volume.parquet", "pos", "Flow"),
    ("wvad", "factors_volume.parquet", "pos", "Flow"),
]

FACTOR_NAMES = [d[0] for d in FACTOR_DEFS]
FACTOR_MAP = {d[0]: (d[1], d[2], d[3]) for d in FACTOR_DEFS}
N_FACTORS = len(FACTOR_DEFS)

# Regime-conditional factor weights (sum to 1.0 per regime)
REGIME_WEIGHTS: dict[str, dict[str, float]] = {
    "RISK_ON": {
        "flow_net_mom_20": 0.20,
        "cmf_20": 0.15,
        "wvad": 0.12,
        "price_1m": 0.15,
        "volume_1m": 0.10,
        "dim_quality": 0.08,
        "reversal_1y": 0.04,
        "liquidity_amihud": 0.06,
        "defense_accrual_proxy": 0.10,
    },
    "NORMAL": {
        "price_1m": 0.14,
        "flow_net_mom_20": 0.14,
        "dim_quality": 0.12,
        "cmf_20": 0.10,
        "volume_1m": 0.10,
        "wvad": 0.10,
        "reversal_1y": 0.08,
        "liquidity_amihud": 0.08,
        "defense_accrual_proxy": 0.14,
    },
    "CAUTIOUS": {
        "dim_quality": 0.20,
        "price_1m": 0.15,
        "defense_accrual_proxy": 0.14,
        "flow_net_mom_20": 0.10,
        "liquidity_amihud": 0.10,
        "cmf_20": 0.08,
        "volume_1m": 0.08,
        "wvad": 0.08,
        "reversal_1y": 0.07,
    },
    "DEFENSIVE": {
        "dim_quality": 0.25,
        "defense_accrual_proxy": 0.20,
        "liquidity_amihud": 0.15,
        "flow_net_mom_20": 0.10,
        "price_1m": 0.08,
        "cmf_20": 0.08,
        "volume_1m": 0.05,
        "wvad": 0.05,
        "reversal_1y": 0.04,
    },
}

REGIME_CASH: dict[str, float] = {
    "RISK_ON": 0.00,
    "NORMAL": 0.00,
    "CAUTIOUS": 0.20,
    "DEFENSIVE": 0.30,
    "EMPTY": 1.00,
}


@dataclass
class Config:
    start: str = "2026-01-05"
    end: str = "2026-07-01"
    top_n: int = 30
    rebalance_freq: int = 10
    initial_capital: float = 1_000_000.0
    min_price: float = 1.5
    commission: float = 0.0003
    stamp_tax: float = 0.001
    slippage: float = 0.001
    index_code: str = "000300.SH"


# ═════════════════════════════════════════════════════════════════
# 1. Data Loading
# ═════════════════════════════════════════════════════════════════


def _group_by_source() -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for name, fname, _, _ in FACTOR_DEFS:
        groups.setdefault(fname, []).append(name)
    return groups


def load_factors_panel(start: str, end: str) -> dict[str, pd.DataFrame]:
    """Scan factor date dirs and load requested factor columns into date×symbol panels."""
    s_dt = pd.Timestamp(start) - pd.Timedelta(days=30)
    e_dt = pd.Timestamp(end) + pd.Timedelta(days=5)
    groups = _group_by_source()
    collectors: dict[str, dict] = {n: {} for n in FACTOR_NAMES}

    n_scanned = 0
    for year_dir in sorted(FACTORS_DIR.iterdir()):
        if not year_dir.is_dir() or not year_dir.name.isdigit():
            continue
        for date_dir in sorted(year_dir.iterdir()):
            if not date_dir.is_dir():
                continue
            try:
                dt = pd.Timestamp(date_dir.name)
            except Exception:
                continue
            if dt < s_dt or dt > e_dt:
                continue
            n_scanned += 1
            for fname, wanted in groups.items():
                fp = date_dir / fname
                if not fp.exists():
                    continue
                cols_to_read = ["symbol"] + [c for c in wanted if c in collectors]
                if len(cols_to_read) < 2:
                    continue
                try:
                    df = pd.read_parquet(fp, columns=cols_to_read)
                except Exception:
                    continue
                for col in wanted:
                    if col not in df.columns:
                        continue
                    ser = df[["symbol", col]].dropna().set_index("symbol")[col]
                    if ser.empty:
                        continue
                    if ser.index.duplicated().any():
                        ser = ser[~ser.index.duplicated(keep="first")]
                    collectors[col][pd.Timestamp(dt)] = ser

    result: dict[str, pd.DataFrame] = {}
    for name in FACTOR_NAMES:
        data = collectors.get(name, {})
        if not data:
            continue
        try:
            panel = pd.DataFrame(data).T.sort_index().astype(np.float32)
            panel = panel.replace([np.inf, -np.inf], np.nan)
            # Drop dates with too few symbols (< 100)
            valid = panel.dropna(thresh=100, axis=0)
            if len(valid) < 5:
                continue
            result[name] = valid
        except Exception:
            continue

    logger.info(
        "Loaded %d/%d factors from %d date dirs", len(result), N_FACTORS, n_scanned
    )
    return result


def load_market_panel(start: str, end: str) -> dict[str, pd.DataFrame]:
    """Load OHLCV from stock_daily parquet."""
    s_dt, e_dt = pd.Timestamp(start), pd.Timestamp(end)
    records: list[pd.DataFrame] = []
    for pdir in sorted(MKT_DIR.iterdir()):
        name = pdir.name
        if not name.startswith("date="):
            continue
        try:
            dt = pd.Timestamp(name[5:])
        except Exception:
            continue
        if dt < s_dt or dt > e_dt:
            continue
        for fp in pdir.glob("*.parquet"):
            try:
                df = pd.read_parquet(
                    fp, columns=["symbol", "close", "volume", "amount"]
                )
            except Exception:
                continue
            df["date"] = dt
            records.append(df)
            break
    if not records:
        logger.error("No market data for %s–%s", start, end)
        return {}

    pdf = pd.concat(records, ignore_index=True)
    pdf["symbol"] = pdf["symbol"].str.lower()
    pdf = pdf.drop_duplicates(subset=["date", "symbol"])
    panels: dict[str, pd.DataFrame] = {}
    for col in ["close", "volume", "amount"]:
        panels[col] = (
            pdf.pivot(index="date", columns="symbol", values=col)
            .sort_index()
            .astype(np.float32)
        )
    panels["ret"] = (
        panels["close"].pct_change().fillna(0).clip(-0.2, 0.2).astype(np.float32)
    )
    logger.info(
        "Market: %d dates × %d symbols", len(panels["close"]), panels["close"].shape[1]
    )
    return panels


def load_index(idx_code: str = "000300.SH") -> pd.Series:
    """Load index close prices."""
    records: list[dict] = []
    for pdir in sorted(IDX_DIR.iterdir()):
        if not pdir.name.startswith("date="):
            continue
        try:
            dt = pd.Timestamp(pdir.name[5:])
        except Exception:
            continue
        for fp in pdir.glob("*.parquet"):
            try:
                df = pd.read_parquet(fp, columns=["index_code", "close"])
            except Exception:
                continue
            mask = df["index_code"].str.contains(idx_code[:6], case=False, na=False)
            if not mask.any():
                continue
            records.append({"date": dt, "close": float(df.loc[mask, "close"].iloc[0])})
            break
    if not records:
        logger.warning("No index data for %s", idx_code)
        return pd.Series(dtype=float)
    s = (
        pd.DataFrame(records)
        .sort_values("date")
        .set_index("date")["close"]
        .astype(np.float32)
        .dropna()
    )
    logger.info("Index %s: %d days", idx_code, len(s))
    return s


# ═════════════════════════════════════════════════════════════════
# 2. Regime Detection
# ═════════════════════════════════════════════════════════════════


def detect_regime(
    idx_close: pd.Series, mkt_close: pd.DataFrame | None = None
) -> pd.Series:
    """Detect regime from CSI300 vol + A-stock breadth.

    FIX v2: Tightened DEFENSIVE to ≤0.28 breadth threshold.
            Require vol confirmation for DEFENSIVE (not just QUIET+DEFENSIVE → NORMAL).
    """
    ret = idx_close.pct_change().dropna()
    vol = (ret.rolling(40, min_periods=10).std() * np.sqrt(252)).dropna()
    if len(vol) < 10:
        return pd.Series("NORMAL", index=pd.DatetimeIndex([pd.Timestamp.today()]))

    lv, hv = float(vol.quantile(0.33)), float(vol.quantile(0.67))
    vol_r = vol.apply(
        lambda v: "QUIET" if v <= lv else ("HIGH_VOL" if v >= hv else "NORMAL")
    )

    if mkt_close is not None and not mkt_close.empty:
        ret_m = mkt_close.pct_change()
        up = (ret_m > 0).sum(axis=1)
        tot = ret_m.notna().sum(axis=1).replace(0, np.nan)
        brd = (up / tot).dropna()
        b_sma = brd.rolling(20, min_periods=5).mean().dropna()
        # FIX v2: DEFENSIVE threshold 0.35 → 0.28
        brd_r = b_sma.apply(
            lambda b: (
                "RISK_ON" if b >= 0.55 else ("DEFENSIVE" if b <= 0.28 else "NORMAL")
            )
        )
    else:
        brd_r = pd.Series("NORMAL", index=vol_r.index)

    both = pd.DataFrame({"vol": vol_r, "brd": brd_r}).dropna()

    def _combo(r):
        # Extreme bear: High vol + very weak breadth → EMPTY
        if r["vol"] == "HIGH_VOL" and r["brd"] == "DEFENSIVE":
            return "EMPTY"
        # DEFENSIVE needs vol confirmation: require at least NORMAL vol
        if r["brd"] == "DEFENSIVE" and r["vol"] in ("HIGH_VOL", "NORMAL"):
            return "DEFENSIVE"
        if r["brd"] == "RISK_ON":
            return "RISK_ON"
        # Quiet+DEFENSIVE → just CAUTIOUS (mildly defensive, no cash buffer)
        if r["brd"] == "DEFENSIVE" and r["vol"] == "QUIET":
            return "CAUTIOUS"
        # NORMAL breadth + QUIET/NORMAL vol → NORMAL
        return "NORMAL"

    reg = both.apply(_combo, axis=1)
    logger.info("Regime dist: %s", dict(reg.value_counts()))
    return reg


# ═════════════════════════════════════════════════════════════════
# 3. Signal Construction
# ═════════════════════════════════════════════════════════════════


def rank_norm(panel: pd.DataFrame, direction: str = "pos") -> pd.DataFrame:
    """Cross-sectional rank normalization to [-1, 1]."""
    r = panel.rank(axis=1, pct=True, na_option="keep")
    s = (r - 0.5) * 2
    return s * (1 if direction == "pos" else -1)


def build_composite_signal(
    factor_panels: dict[str, pd.DataFrame],
    regimes: pd.Series,
    regime_weights: dict[str, dict[str, float]],
    trading_symbols: set | None = None,
) -> pd.DataFrame:
    """Build regime-conditional composite signal.

    FIX v2: Filter each date's composite to trading_symbols intersection.
    """
    normed: dict[str, pd.DataFrame] = {}
    for name, panel in factor_panels.items():
        _, direction, _ = FACTOR_MAP.get(name, (None, "pos", None))
        if direction is None:
            continue
        normed[name] = rank_norm(panel, direction)

    if not normed:
        return pd.DataFrame(dtype=float)

    all_dates = sorted({d for p in normed.values() for d in p.index})

    composites: list[pd.Series] = []
    for dt in all_dates:
        regime = str(regimes.get(pd.Timestamp(dt), "NORMAL"))
        weights = regime_weights.get(regime, regime_weights["NORMAL"])

        # Build weighted signal from available factors
        weighted: list[pd.Series] = []
        factor_count = 0
        for name, w in weights.items():
            if name not in normed:
                continue
            if dt not in normed[name].index:
                continue
            row = normed[name].loc[dt].dropna()
            if row.empty:
                continue
            weighted.append(row * w)
            factor_count += 1

        if factor_count < 3:
            # Fallback: renormalize missing weights across available factors
            alt: list[pd.Series] = []
            for name in normed:
                if dt in normed[name].index:
                    row = normed[name].loc[dt].dropna()
                    if not row.empty:
                        alt.append(row)
            if len(alt) < 3:
                continue
            composite = sum(alt) / len(alt)
        else:
            composite = sum(weighted)

        # FIX v2: Filter to trading symbols intersection
        if trading_symbols:
            available = composite.index.intersection(trading_symbols)
            composite = composite[available]

        if not composite.empty:
            composite.name = dt
            composites.append(composite)

    if not composites:
        return pd.DataFrame(dtype=float)
    signal = pd.DataFrame(composites).sort_index()

    # FIX v2: Drop columns that are entirely NaN
    signal = signal.dropna(axis=1, how="all")
    logger.info("Signal: %d dates × %d symbols", len(signal), signal.shape[1])
    return signal


# ═════════════════════════════════════════════════════════════════
# 4. Backtest Engine
# ═════════════════════════════════════════════════════════════════


@dataclass
class BacktestResult:
    equity: pd.Series = field(default_factory=pd.Series)
    daily_returns: pd.Series = field(default_factory=pd.Series)
    turnover: pd.Series = field(default_factory=pd.Series)
    n_holdings: pd.Series = field(default_factory=pd.Series)
    regimes: pd.Series = field(default_factory=pd.Series)


def run_backtest(
    signal: pd.DataFrame,
    close: pd.DataFrame,
    cfg: Config,
    regimes: pd.Series | None = None,
    equal_weight: bool = False,
) -> BacktestResult:
    """Backtest with T+1 settlement, transaction costs, regime cash overlay.

    FIX v2: Sell ALL current holdings at each rebalance, then redeploy.
            deployable = cash * (1 - cash_ratio).
    """
    common_dates = sorted(signal.index.intersection(close.index))
    common_symbols = sorted(signal.columns.intersection(close.columns))
    if len(common_dates) < 10:
        logger.error("Insufficient common dates (%d)", len(common_dates))
        return BacktestResult()

    signal = signal.loc[common_dates, common_symbols]
    close = close.loc[common_dates, common_symbols]
    n_dates = len(common_dates)

    cash = float(cfg.initial_capital)
    holdings: dict[str, int] = {}
    equity_curve = [float(cfg.initial_capital)]
    ret_curve = [0.0]
    turn_curve = [0.0]
    pos_curve = [0]
    regime_curve: list[str] = []
    rebalance_dates = set(common_dates[0 :: cfg.rebalance_freq]) | {common_dates[0]}

    tag = "EW" if equal_weight else "SW"

    for i, date in enumerate(common_dates):
        if i == 0:
            regime = (
                str(regimes.get(date, "NORMAL")) if regimes is not None else "NORMAL"
            )
            regime_curve.append(regime)
            continue

        dt = pd.Timestamp(date)
        regime = str(regimes.get(dt, "NORMAL")) if regimes is not None else "NORMAL"
        regime_curve.append(regime)
        cash_ratio = REGIME_CASH.get(regime, 0.0)

        # Mark to market
        current_val = cash
        for sym, shares in list(holdings.items()):
            if sym in close.columns:
                px = float(close.loc[dt, sym])
                if not pd.isna(px) and px > 0:
                    current_val += shares * px
        current_equity = current_val

        # EMPTY liquidation
        if regime == "EMPTY" and holdings:
            for sym in list(holdings.keys()):
                if sym in close.columns:
                    px = float(close.loc[dt, sym])
                    if not pd.isna(px) and px > 0:
                        sell_val = holdings[sym] * px
                        cost = sell_val * (cfg.commission + cfg.stamp_tax)
                        cash += sell_val - cost
            holdings.clear()

        # Rebalance check
        if date in rebalance_dates and dt in signal.index:
            sig_today = signal.loc[dt].dropna().copy()
            prices_today = close.loc[dt]
            price_ok = set(prices_today[prices_today >= cfg.min_price].index)
            sig_today = sig_today[sig_today.index.intersection(common_symbols)]
            sig_today = sig_today[sig_today.index.intersection(price_ok)].dropna()

            if len(sig_today) >= max(3, cfg.top_n // 4):
                n_pick = min(cfg.top_n, len(sig_today))
                selected = sig_today.nlargest(n_pick)
                total_turnover = 0.0

                # FIX v2: Sell ALL current holdings first
                for sym in list(holdings.keys()):
                    if sym in close.columns:
                        px = float(close.loc[dt, sym])
                        if not pd.isna(px) and px > 0:
                            sell_val = holdings[sym] * px
                            cost = sell_val * (cfg.commission + cfg.stamp_tax)
                            cash += sell_val - cost
                            total_turnover += sell_val
                        holdings.pop(sym, None)

                # FIX v2: deployable = cash * (1 - cash_ratio)
                #        Simple, correct even for high cash ratios
                deployable = max(0.0, cash * (1.0 - cash_ratio))

                # Compute allocation weights
                if equal_weight:
                    sig_weights = pd.Series(1.0 / n_pick, index=selected.index)
                else:
                    selected_sig = sig_today[selected.index]
                    sig_abs = selected_sig.abs()
                    sig_sum = sig_abs.sum()
                    if sig_sum > 1e-10:
                        sig_weights = sig_abs / sig_sum
                    else:
                        sig_weights = pd.Series(1.0 / n_pick, index=selected.index)

                # Buy
                for sym, w in sig_weights.items():
                    px = float(close.loc[dt, sym])
                    if pd.isna(px) or px < cfg.min_price:
                        continue
                    target_val = deployable * w
                    shares = max(int(target_val / px / 100) * 100, 100)
                    buy_val = shares * px
                    buy_cost = buy_val * (cfg.commission + cfg.slippage)
                    total_cost = buy_val + buy_cost
                    if total_cost <= cash and buy_val >= 100:
                        cash -= total_cost
                        holdings[sym] = holdings.get(sym, 0) + shares
                        total_turnover += buy_val

                turn_curve.append(total_turnover / max(current_equity, 1))
            else:
                turn_curve.append(0.0)
        else:
            turn_curve.append(0.0)

        new_equity = cash
        for sym, shares in holdings.items():
            if sym in close.columns:
                px = float(close.loc[dt, sym])
                if not pd.isna(px) and px > 0:
                    new_equity += shares * px

        daily_ret = new_equity / equity_curve[-1] - 1
        equity_curve.append(new_equity)
        ret_curve.append(daily_ret)
        pos_curve.append(len(holdings))

    date_idx = pd.DatetimeIndex(common_dates)
    return BacktestResult(
        equity=pd.Series(equity_curve, index=date_idx),
        daily_returns=pd.Series(ret_curve, index=date_idx),
        turnover=pd.Series(turn_curve, index=date_idx),
        n_holdings=pd.Series(pos_curve, index=date_idx),
        regimes=pd.Series(regime_curve, index=date_idx),
    )


# ═════════════════════════════════════════════════════════════════
# 5. Metrics & Reporting
# ═════════════════════════════════════════════════════════════════


def compute_metrics(
    bt: BacktestResult, cfg: Config, benchmark: pd.Series | None = None
) -> dict[str, Any]:
    eq, dr = bt.equity, bt.daily_returns
    n = len(dr)
    if n < 5:
        return {"error": "Insufficient data", "n_trading_days": n}

    total_ret = float(eq.iloc[-1] / cfg.initial_capital - 1)
    ann_factor = 252.0 / n
    ann_ret = (1 + total_ret) ** ann_factor - 1 if total_ret > -1 else -1.0
    mean_r, std_r = float(dr.mean()), float(dr.std())
    sharpe = mean_r / max(std_r, 1e-10) * np.sqrt(252)
    cummax = eq.cummax()
    dd = (eq - cummax) / cummax
    max_dd = float(dd.min())
    calmar = abs(ann_ret / max(abs(max_dd), 0.01)) if max_dd < -0.01 else float("inf")

    neg_dr = dr[dr < 0]
    dd_sd = (
        float(np.sqrt(np.mean(neg_dr**2)) * np.sqrt(252)) if len(neg_dr) > 5 else 0.0
    )
    sortino = ann_ret / max(dd_sd, 0.001)

    win_rate = float((dr > 0).mean())
    vol = float(std_r * np.sqrt(252))

    bench_ret = 0.0
    if benchmark is not None and len(benchmark) >= 2:
        bm = benchmark.reindex(eq.index).dropna()
        if len(bm) >= 2:
            bench_ret = float(bm.iloc[-1] / bm.iloc[0] - 1)

    # Regime breakdown
    regime_breakdown: dict[str, dict] = {}
    if hasattr(bt, "regimes") and not bt.regimes.empty:
        reg_df = pd.DataFrame(
            {
                "return": dr.clip(-0.2, 0.2),
                "regime": bt.regimes,
            }
        ).dropna()
        for r in sorted(reg_df["regime"].unique()):
            sub = reg_df[reg_df["regime"] == r]
            r_mean = float(sub["return"].mean())
            r_std = float(sub["return"].std()) if len(sub) > 1 else 0.0
            r_sharpe = (
                r_mean / max(r_std, 1e-10) * np.sqrt(252) if r_std > 1e-10 else 0.0
            )
            regime_breakdown[r] = {
                "n_days": len(sub),
                "mean_return": round(r_mean * 100, 3),
                "sharpe": round(r_sharpe, 2),
                "total_return_pct": round(
                    float((1 + sub["return"]).prod() - 1) * 100, 2
                ),
            }

    avg_turn = (
        float(bt.turnover.mean())
        if hasattr(bt, "turnover") and not bt.turnover.empty
        else 0.0
    )
    avg_hold = (
        float(bt.n_holdings.mean())
        if hasattr(bt, "n_holdings") and not bt.n_holdings.empty
        else 0
    )

    return {
        "total_return_pct": round(total_ret * 100, 2),
        "annual_return_pct": round(ann_ret * 100, 2),
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2),
        "calmar_ratio": round(calmar, 2),
        "max_drawdown_pct": round(max_dd * 100, 2),
        "volatility_pct": round(vol * 100, 2),
        "win_rate_pct": round(win_rate * 100, 1),
        "benchmark_return_pct": round(bench_ret * 100, 2),
        "excess_return_pct": round((total_ret - bench_ret) * 100, 2),
        "avg_turnover_pct": round(avg_turn * 100, 2),
        "avg_holdings": round(avg_hold, 1),
        "n_trading_days": n,
        "final_capital": float(eq.iloc[-1]),
        "regime_breakdown": regime_breakdown,
    }


def print_report(
    metrics: dict[str, Any], elapsed: float, cfg: Config, label: str = "Strategy"
) -> None:
    print(f"\n  {'─' * 58}")
    print(f"  {label}")
    print(f"  {'─' * 58}")
    print(f"  Period:      {cfg.start} → {cfg.end}")
    print(f"  Trading D:   {metrics.get('n_trading_days', '?')}")
    print(f"  Elapsed:     {elapsed:.1f}s")
    print(f"  Top-N:       {cfg.top_n} | Rebal: {cfg.rebalance_freq}d")
    m = lambda k: metrics.get(k, 0)
    print(f"  {'':20s} {'Return':>9s} {'Bench':>9s} {'Excess':>9s}")
    print(
        f"  {'Total Return':20s} {m('total_return_pct'):>+8.2f}%  {m('benchmark_return_pct'):>+8.2f}%  {m('excess_return_pct'):>+8.2f}%"
    )
    print(f"  {'Annual Return':20s} {m('annual_return_pct'):>+8.2f}%")
    print(f"  {'Sharpe':20s} {m('sharpe_ratio'):>8.2f}")
    print(f"  {'Sortino':20s} {m('sortino_ratio'):>8.2f}")
    print(f"  {'Calmar':20s} {m('calmar_ratio'):>8.2f}")
    print(f"  {'Max DD':20s} {m('max_drawdown_pct'):>+8.2f}%")
    print(f"  {'Volatility':20s} {m('volatility_pct'):>8.2f}%")
    print(f"  {'Win Rate':20s} {m('win_rate_pct'):>7.1f}%")
    print(f"  {'Turnover':20s} {m('avg_turnover_pct'):>7.2f}%")
    print(f"  {'Holdings':20s} {m('avg_holdings'):>7.0f}")
    print(f"  {'Final Capital':20s} ¥{m('final_capital'):>10,.0f}")

    rb = metrics.get("regime_breakdown", {})
    if rb:
        print("\n  Regime Breakdown:")
        for r in sorted(rb.keys()):
            rd = rb[r]
            print(
                f"    {r:12s} → {rd['n_days']:3d}d  ret={rd['total_return_pct']:+.2f}%  sharpe={rd['sharpe']:6.2f}"
            )


def compare_reports(sw: dict, ew: dict, cfg: Config) -> None:
    print(f"\n{'=' * 62}")
    print("  STRATEGY COMPARISON — Signal-Weight vs Equal-Weight")
    print(f"{'=' * 62}")
    print(f"  Period: {cfg.start} → {cfg.end}")
    print(f"  {'─' * 58}")
    print(f"  {'':20s} {'Signal-Wt':>10s} {'Equal-Wt':>10s} {'Delta':>10s}")
    print(f"  {'─' * 58}")
    for k in ["total_return_pct", "sharpe_ratio", "max_drawdown_pct", "volatility_pct"]:
        sv = sw.get(k, 0)
        ev = ew.get(k, 0)
        dv = sv - ev if k.startswith("total") or k.startswith("sharp") else sv - ev
        if k == "max_drawdown_pct":
            dv = sv - ev
        print(f"  {k:20s} {sv:>+9.2f}  {ev:>+9.2f}  {dv:>+9.2f}")
    print(f"  {'─' * 58}")
    if sw.get("sharpe_ratio", 0) > ew.get("sharpe_ratio", 0):
        print(
            f"  ✓ Signal-weighting adds alpha (Sharpe delta = {sw['sharpe_ratio'] - ew['sharpe_ratio']:+.2f})"
        )
    else:
        print(
            "  ✗ Signal-weighting underperforms equal-weight (not worth the complexity)"
        )


# ═════════════════════════════════════════════════════════════════
# 6. Output
# ═════════════════════════════════════════════════════════════════


def save_output(
    metrics: dict,
    bt: BacktestResult,
    cfg: Config,
    elapsed: float,
    ew_metrics: dict | None = None,
    ew_bt: BacktestResult | None = None,
) -> Path:
    run_id = f"best_ultimate_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}_{np.random.randint(100000, 999999):06d}"
    out_dir = OUTPUT_BASE / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # JSON
    serializable = {
        "metrics": {k: v for k, v in metrics.items() if k != "regime_breakdown"},
        "regime_breakdown": metrics.get("regime_breakdown", {}),
        "equal_weight_baseline": {
            k: v for k, v in ew_metrics.items() if k != "regime_breakdown"
        }
        if ew_metrics
        else None,
        "config": {
            "start": cfg.start,
            "end": cfg.end,
            "top_n": cfg.top_n,
            "rebalance_freq": cfg.rebalance_freq,
            "n_factors": N_FACTORS,
            "factor_names": FACTOR_NAMES,
            "regime_weights": {k: v for k, v in REGIME_WEIGHTS.items()},
            "regime_cash": REGIME_CASH,
            "commission": cfg.commission,
            "stamp_tax": cfg.stamp_tax,
            "slippage": cfg.slippage,
        },
    }

    def fix(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating, np.float32, np.float64)):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, dict):
            return {k: fix(v) for k, v in o.items()}
        if isinstance(o, list):
            return [fix(v) for v in o]
        return o

    (out_dir / "result.json").write_text(
        json.dumps(fix(serializable), indent=2, ensure_ascii=False)
    )

    # Markdown report
    m = metrics
    lines = [
        "# Best Strategy Ultimate — Report",
        "",
        f"**Period**: {cfg.start} → {cfg.end}  |  **Top-N**: {cfg.top_n}  |  **Rebalance**: {cfg.rebalance_freq}d",
        "",
        "## Factor Model",
        f"Universe: {N_FACTORS} factors, regime-conditional weighting",
        "",
        "| Regime | Factor Emphasis | Cash % |",
        "|--------|----------------|--------|",
    ]
    for r in ["RISK_ON", "NORMAL", "CAUTIOUS", "DEFENSIVE"]:
        emph = ", ".join(
            f"{k}={v * 100:.0f}%"
            for k, v in sorted(REGIME_WEIGHTS[r].items(), key=lambda x: -x[1])[:5]
        )
        lines.append(f"| {r} | {emph} | {REGIME_CASH.get(r, 0) * 100:.0f}% |")

    lines += [
        "",
        "## Performance",
        "| Metric | Strategy | Benchmark | Excess |",
        "|--------|----------|-----------|--------|",
        f"| Total Return | {m.get('total_return_pct', 0):+.2f}% | {m.get('benchmark_return_pct', 0):+.2f}% | {m.get('excess_return_pct', 0):+.2f}% |",
        f"| Annual Return | {m.get('annual_return_pct', 0):+.2f}% | — | — |",
        f"| Sharpe | {m.get('sharpe_ratio', 0):.2f} | — | — |",
        f"| Sortino | {m.get('sortino_ratio', 0):.2f} | — | — |",
        f"| Calmar | {m.get('calmar_ratio', 0):.2f} | — | — |",
        f"| Max DD | {m.get('max_drawdown_pct', 0):.2f}% | — | — |",
        f"| Volatility | {m.get('volatility_pct', 0):.2f}% | — | — |",
        f"| Win Rate | {m.get('win_rate_pct', 0):.1f}% | — | — |",
        f"| Turnover | {m.get('avg_turnover_pct', 0):.2f}% | — | — |",
        f"| Holdings | {m.get('avg_holdings', 0):.0f} | — | — |",
        f"| Final Capital | ¥{m.get('final_capital', 0):,.0f} | — | — |",
        "",
        "## Regime Breakdown",
    ]
    rb = m.get("regime_breakdown", {})
    if rb:
        lines += [
            "| Regime | Days | Return | Sharpe |",
            "|--------|------|--------|--------|",
        ]
        for r in sorted(rb.keys()):
            rd = rb[r]
            lines.append(
                f"| {r} | {rd['n_days']} | {rd['total_return_pct']:+.2f}% | {rd['sharpe']:.2f} |"
            )

    # EW comparison
    if ew_metrics:
        lines += [
            "",
            "## Equal-Weight Baseline",
            "| Metric | Signal-Wt | Equal-Wt | Delta |",
            "|--------|-----------|----------|-------|",
            f"| Total Return | {m.get('total_return_pct', 0):+.2f}% | {ew_metrics.get('total_return_pct', 0):+.2f}% | {m.get('total_return_pct', 0) - ew_metrics.get('total_return_pct', 0):+.2f}% |",
            f"| Sharpe | {m.get('sharpe_ratio', 0):.2f} | {ew_metrics.get('sharpe_ratio', 0):.2f} | {m.get('sharpe_ratio', 0) - ew_metrics.get('sharpe_ratio', 0):+.2f} |",
        ]

    lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines))

    # Daily equity
    if bt and hasattr(bt, "equity") and not bt.equity.empty:
        daily = pd.DataFrame(
            {
                "equity": bt.equity,
                "return": bt.daily_returns,
                "turnover": bt.turnover,
                "holdings": bt.n_holdings,
                "regime": bt.regimes,
            }
        )
        daily.to_parquet(out_dir / "daily_equity.parquet")
        if ew_bt and hasattr(ew_bt, "equity") and not ew_bt.equity.empty:
            ew_daily = pd.DataFrame(
                {
                    "equity": ew_bt.equity,
                    "return": ew_bt.daily_returns,
                    "turnover": ew_bt.turnover,
                    "holdings": ew_bt.n_holdings,
                }
            )
            ew_daily.to_parquet(out_dir / "daily_equity_ew.parquet")

    # Manifest
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "command": "best_strategy_ultimate",
                "start": cfg.start,
                "end": cfg.end,
                "exit_code": 0,
                "elapsed_seconds": round(elapsed, 1),
                "n_factors": N_FACTORS,
            },
            indent=2,
        )
    )

    logger.info("Output: %s", out_dir)
    return out_dir


# ═════════════════════════════════════════════════════════════════
# 7. Pipeline
# ═════════════════════════════════════════════════════════════════


def run_pipeline(cfg: Config, quiet: bool = False) -> dict[str, Any]:
    t0 = time.time()
    if not quiet:
        logger.info("=" * 50)
        logger.info("Best Strategy Ultimate: %s → %s", cfg.start, cfg.end)

    # 1. Load factors
    factor_panels = load_factors_panel(cfg.start, cfg.end)
    if len(factor_panels) < 3:
        logger.error("Only %d factors loaded", len(factor_panels))
        return {"error": "Insufficient factors", "n_loaded": len(factor_panels)}

    if not quiet:
        for n, f in factor_panels.items():
            logger.info("  %s: %s", n, f.shape)

    # 2. Market data
    market = load_market_panel(cfg.start, cfg.end)
    if not market or "close" not in market:
        return {"error": "No market data"}
    close = market["close"]

    # 3. Regime
    idx = load_index(cfg.index_code)
    regimes = pd.Series(dtype=object)
    if len(idx) > 10:
        s_dt = pd.Timestamp(cfg.start) - pd.Timedelta(days=90)
        warmup = idx[idx.index >= s_dt] if s_dt < idx.index[-1] else idx
        regimes = detect_regime(warmup, close)

    # 4. Build signal (with trading symbols filter)
    all_trading_symbols = set(close.columns)
    signal = build_composite_signal(
        factor_panels, regimes, REGIME_WEIGHTS, trading_symbols=all_trading_symbols
    )
    if signal.empty:
        return {"error": "Empty signal"}

    if not quiet:
        logger.info("Signal: %d dates, %d stocks avg", len(signal), signal.shape[1])

    # 5. Backtest (signal-weighted)
    bt = run_backtest(
        signal, close, cfg, regimes if not regimes.empty else None, equal_weight=False
    )
    metrics = compute_metrics(bt, cfg, idx)
    metrics["n_factors_loaded"] = len(factor_panels)

    # 6. Backtest (equal-weight baseline)
    bt_ew = run_backtest(
        signal, close, cfg, regimes if not regimes.empty else None, equal_weight=True
    )
    ew_metrics = compute_metrics(bt_ew, cfg, idx)

    elapsed = time.time() - t0
    if not quiet:
        logger.info("─" * 45)
        logger.info(
            "Signal-Weighted:  Ret=%+.2f%% Sharpe=%.2f DD=%.2f%%",
            metrics.get("total_return_pct", 0),
            metrics.get("sharpe_ratio", 0),
            metrics.get("max_drawdown_pct", 0),
        )
        logger.info(
            "Equal-Weighted:   Ret=%+.2f%% Sharpe=%.2f DD=%.2f%%",
            ew_metrics.get("total_return_pct", 0),
            ew_metrics.get("sharpe_ratio", 0),
            ew_metrics.get("max_drawdown_pct", 0),
        )
        logger.info(
            "Benchmark:        Ret=%+.2f%%", metrics.get("benchmark_return_pct", 0)
        )
        logger.info("Elapsed: %.1fs", elapsed)
        print_report(metrics, elapsed, cfg, "SIGNAL-WEIGHTED STRATEGY")
        print_report(ew_metrics, elapsed, cfg, "EQUAL-WEIGHT BASELINE")
        compare_reports(metrics, ew_metrics, cfg)

    return {
        "metrics": metrics,
        "bt": bt,
        "elapsed": elapsed,
        "ew_metrics": ew_metrics,
        "ew_bt": bt_ew,
        "signal": signal,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Best Strategy Ultimate (Fixed v2)")
    parser.add_argument("--start", default="2026-01-05")
    parser.add_argument("--end", default="2026-07-01")
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--rebalance", type=int, default=10)
    args = parser.parse_args()

    cfg = Config(
        start=args.start,
        end=args.end,
        top_n=args.top_n,
        rebalance_freq=args.rebalance,
    )

    result = run_pipeline(cfg)
    if "error" in result:
        print(f"Error: {result['error']}")
        return 1

    out_dir = save_output(
        result["metrics"],
        result["bt"],
        cfg,
        result["elapsed"],
        result.get("ew_metrics"),
        result.get("ew_bt"),
    )
    print(f"\n  Output: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
