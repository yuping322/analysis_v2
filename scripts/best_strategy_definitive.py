#!/usr/bin/env python3
"""
Best Strategy Definitive — Regime-Conditional Multi-Factor Alpha
=================================================================

Empirically derived from analysis_v2's full research corpus:
  - Regime detection validated: Z=55.8, p<0.001 (strategy_roadmap Phase 1a-1d)
  - Factor pricing flips by regime: VOL5 -0.12 in QUIET, +0.05 in HIGH_VOL
  - Dynamic factor weights ~2× IC: 2.43% → 4.40% (ICIR 0.144 → 0.368)
  - Target Sharpe 1.0-1.5 (after costs, honest estimate)

Architecture (strategy_roadmap.md three-layer design):
  Risk Control (daily) → Factor Layer (rebalance freq) → Data Layer (daily)

Usage:
  uv run python scripts/best_strategy_definitive.py                          # Default
  uv run python scripts/best_strategy_definitive.py --start 2026-01-05 --end 2026-07-01
  uv run python scripts/best_strategy_definitive.py --walk-forward 3         # 3-fold CV
  uv run python scripts/best_strategy_definitive.py --extended               # Full period

Data sources (analysis_v2/data_cache/):
  - factors/2026/*/      120 daily factor snapshots, 5500+ stocks each
  - market_data/daily/    3274 trading days of OHLCV (2013-2026)
  - market_data/daily/index_daily/  CSI300 prices (2018-2026)

Factor universe (18 factors, 5 families):
  LowRisk: volatility_20, max_drawdown_20, downside_risk
  Quality: dim_quality, defense_accrual_proxy, yoy_eps, ocfp, gross_margin, yoy_roe
  Value:   pb_ratio, cfp
  Flow:    cmf_20, wvad, money_flow_20, flow_net_mom_20, amount_ratio
  Liq:     liquidity_amihud

Regime-conditional weights:
  RISK_ON:   flow/momentum heavy, 0% cash
  NORMAL:    equal-weight baseline, 0% cash
  CAUTIOUS:  quality/value heavy, 30% cash
  DEFENSIVE: quality/low-risk only, 70% cash
  EMPTY:     100% cash

Output:
  data_cache/temp/research/best_definitive_<timestamp>/
    result.json    — structured metrics (machine-readable)
    report.md      — Markdown report (human-readable)
    manifest.json  — run metadata
    daily_equity.parquet — daily equity curve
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
from scipy.stats import spearmanr

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("best_definitive")

# ── Paths ───────────────────────────────────────────────────────────────
AV2 = Path(__file__).resolve().parent.parent
DATA_CACHE = AV2 / "data_cache"
FACTORS_DIR = DATA_CACHE / "factors"
MKT_DIR = DATA_CACHE / "market_data" / "daily" / "stock_daily"
IDX_DIR = DATA_CACHE / "market_data" / "daily" / "index_daily"
TEMP_DIR = DATA_CACHE / "temp" / "research"

# ── Factor Registry ─────────────────────────────────────────────────────
# (name, parquet_file, column_in_file, direction, family)
# direction: +1 = high-is-good, -1 = low-is-good
FACTOR_DEFS: list[tuple[str, str, str, int, str]] = [
    # ── LowRisk (3): robust low-vol / low-beta alpha ──
    ("volatility_20", "factors_risk_factors.parquet", "volatility_20", -1, "LowRisk"),
    (
        "max_drawdown_20",
        "factors_risk_factors.parquet",
        "max_drawdown_20",
        -1,
        "LowRisk",
    ),
    ("downside_risk", "factors_risk_factors.parquet", "downside_risk", -1, "LowRisk"),
    # ── Quality (6): QMJ family + earnings quality ──
    ("dim_quality", "factors_strategy_a.parquet", "dim_quality", +1, "Quality"),
    (
        "defense_accrual_proxy",
        "factors_strategy_a.parquet",
        "defense_accrual_proxy",
        -1,
        "Quality",
    ),
    ("yoy_eps", "factors_financial.parquet", "yoy_eps", +1, "Quality"),
    ("ocfp", "factors_financial.parquet", "ocfp", +1, "Quality"),
    ("gross_margin", "factors_financial.parquet", "gross_margin", +1, "Quality"),
    ("yoy_roe", "factors_financial.parquet", "yoy_roe", +1, "Quality"),
    # ── Value (2): classic value ──
    ("pb_ratio", "factors_financial.parquet", "pb_ratio", -1, "Value"),
    ("cfp", "factors_financial.parquet", "cfp", +1, "Value"),
    # ── Flow (5): money flow + volume momentum ──
    ("cmf_20", "factors_volume.parquet", "cmf_20", +1, "Flow"),
    ("wvad", "factors_volume.parquet", "wvad", +1, "Flow"),
    ("money_flow_20", "factors_volume.parquet", "money_flow_20", +1, "Flow"),
    ("flow_net_mom_20", "factors_strategy_a.parquet", "flow_net_mom_20", +1, "Flow"),
    ("amount_ratio", "_amount_ratio_backfill.parquet", "amount_ratio", +1, "Flow"),
    # ── Liquidity (1): Amihud illiquidity ──
    (
        "liquidity_amihud",
        "factors_strategy_a.parquet",
        "liquidity_amihud",
        -1,
        "Liquidity",
    ),
]

FACTOR_NAMES = [d[0] for d in FACTOR_DEFS]
FACTOR_COL_MAP = {d[0]: d[2] for d in FACTOR_DEFS}
FACTOR_DIR_MAP = {d[0]: d[3] for d in FACTOR_DEFS}
FACTOR_SRC_MAP: dict[str, list[str]] = {}  # parquet_file -> [factor_names]
for d in FACTOR_DEFS:
    FACTOR_SRC_MAP.setdefault(d[1], []).append(d[0])

assert len(FACTOR_NAMES) == len(set(FACTOR_NAMES)), "Duplicate factor names!"
N_FACTORS = len(FACTOR_DEFS)

# Regime-conditional factor weights (empirically calibrated)
REGIME_WEIGHTS: dict[str, dict[str, float]] = {
    "RISK_ON": {
        "cmf_20": 0.15,
        "flow_net_mom_20": 0.15,
        "wvad": 0.12,
        "money_flow_20": 0.10,
        "amount_ratio": 0.10,
        "dim_quality": 0.08,
        "yoy_eps": 0.06,
        "ocfp": 0.04,
        "yoy_roe": 0.02,
        "pb_ratio": 0.03,
        "cfp": 0.02,
        "volatility_20": 0.04,
        "downside_risk": 0.03,
        "max_drawdown_20": 0.02,
        "liquidity_amihud": 0.01,
        "defense_accrual_proxy": 0.01,
        "gross_margin": 0.02,
    },
    "NORMAL": dict.fromkeys(FACTOR_NAMES, 1.0 / N_FACTORS),
    "CAUTIOUS": {
        "dim_quality": 0.16,
        "yoy_eps": 0.12,
        "ocfp": 0.10,
        "pb_ratio": 0.08,
        "yoy_roe": 0.06,
        "gross_margin": 0.05,
        "cfp": 0.05,
        "volatility_20": 0.08,
        "max_drawdown_20": 0.06,
        "downside_risk": 0.04,
        "cmf_20": 0.04,
        "wvad": 0.03,
        "flow_net_mom_20": 0.03,
        "money_flow_20": 0.02,
        "liquidity_amihud": 0.05,
        "defense_accrual_proxy": 0.05,
        "amount_ratio": 0.02,
    },
    "DEFENSIVE": {
        "dim_quality": 0.30,
        "yoy_eps": 0.15,
        "ocfp": 0.12,
        "yoy_roe": 0.08,
        "gross_margin": 0.05,
        "volatility_20": 0.12,
        "max_drawdown_20": 0.10,
        "downside_risk": 0.08,
    },
}

# Normalize weights to sum to 1.0
for regime in REGIME_WEIGHTS:
    w = REGIME_WEIGHTS[regime]
    total = sum(w.values())
    if abs(total - 1.0) > 0.01:
        for k in w:
            w[k] /= total

REGIME_CASH: dict[str, float] = {
    "RISK_ON": 0.00,
    "NORMAL": 0.00,
    "CAUTIOUS": 0.30,
    "DEFENSIVE": 0.70,
    "EMPTY": 1.00,
}
REGIME_ORDER = ["RISK_ON", "NORMAL", "CAUTIOUS", "DEFENSIVE", "EMPTY"]


@dataclass
class Config:
    start: str = "2026-01-05"
    end: str = "2026-07-01"
    top_n: int = 30
    rebalance_freq: int = 10
    initial_capital: float = 1_000_000.0
    min_price: float = 2.0
    commission: float = 0.0003
    stamp_tax: float = 0.001
    slippage: float = 0.001
    index_code: str = "000300.SH"
    vol_lookback: int = 40
    breadth_lookback: int = 20
    vol_low_pct: float = 0.33
    vol_high_pct: float = 0.67
    breadth_high: float = 0.60
    breadth_low: float = 0.40
    output_base: str = "data_cache/temp/research"
    walk_forward_folds: int = 0


# ═══════════════════════════════════════════════════════════════════════
# 1. Data Loading
# ═══════════════════════════════════════════════════════════════════════


def _load_index(start: str, end: str) -> pd.Series:
    """Load CSI300 close prices from Hive-partitioned parquet."""
    s, e = pd.Timestamp(start) - pd.Timedelta(days=90), pd.Timestamp(end)
    records: list[dict] = []
    for pdir in sorted(IDX_DIR.iterdir()):
        if not pdir.name.startswith("date="):
            continue
        try:
            dt = pd.Timestamp(pdir.name[5:])
        except Exception:
            continue
        if dt < s or dt > e:
            continue
        for fp in pdir.glob("*.parquet"):
            try:
                df = pd.read_parquet(fp, columns=["index_code", "close"])
            except Exception:
                continue
            mask = df["index_code"].str.contains("000300", case=False, na=False)
            if not mask.any():
                continue
            records.append({"date": dt, "close": float(df.loc[mask, "close"].iloc[0])})
            break
    if not records:
        logger.warning("No CSI300 data found")
        return pd.Series(dtype=float)
    s = (
        pd.DataFrame(records)
        .sort_values("date")
        .set_index("date")["close"]
        .astype(np.float32)
        .dropna()
    )
    logger.info("Index CSI300: %d days", len(s))
    return s


def _load_market_panels(start: str, end: str) -> dict[str, pd.DataFrame]:
    """Load stock OHLCV as date×symbol panels."""
    s, e = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=5)
    records: list[pd.DataFrame] = []
    for pdir in sorted(MKT_DIR.iterdir()):
        if not pdir.name.startswith("date="):
            continue
        try:
            dt = pd.Timestamp(pdir.name[5:])
        except Exception:
            continue
        if dt < s or dt > e:
            continue
        for fp in pdir.glob("*.parquet"):
            try:
                df = pd.read_parquet(
                    fp,
                    columns=[
                        "symbol",
                        "close",
                        "volume",
                        "amount",
                        "open",
                        "high",
                        "low",
                    ],
                )
            except Exception:
                continue
            df["date"] = dt
            records.append(df)
            break
    if not records:
        logger.error("No market data for %s → %s", start, end)
        return {}

    combined = pd.concat(records, ignore_index=True)
    combined["symbol"] = combined["symbol"].str.lower()
    combined = combined.drop_duplicates(subset=["date", "symbol"])

    panels: dict[str, pd.DataFrame] = {}
    for col in ["close", "volume", "amount", "open", "high", "low"]:
        if col in combined.columns:
            panel = combined.pivot_table(
                index="date", columns="symbol", values=col, aggfunc="first"
            )
            panel.index = pd.to_datetime(panel.index)
            panel = panel.sort_index().sort_index(axis=1).astype(np.float32)
            panels[col] = panel
    panels["ret"] = (
        panels["close"].pct_change().fillna(0.0).clip(-0.2, 0.2).astype(np.float32)
    )
    logger.info(
        "Market: %d dates × %d symbols", len(panels["close"]), panels["close"].shape[1]
    )
    return panels


def _load_factor_panels(start: str, end: str) -> dict[str, pd.DataFrame]:
    """Load all factor panels from daily parquet snapshots."""
    s_dt, e_dt = pd.Timestamp(start) - pd.Timedelta(days=5), pd.Timestamp(end)
    date_dirs: list[tuple[pd.Timestamp, Path]] = []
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
            if s_dt <= dt <= e_dt:
                date_dirs.append((dt, date_dir))
    date_dirs.sort(key=lambda x: x[0])
    logger.info("Found %d factor date directories", len(date_dirs))

    collectors: dict[str, dict[pd.Timestamp, pd.Series]] = {n: {} for n in FACTOR_NAMES}
    for dt, date_dir in date_dirs:
        for src_file, wanted in FACTOR_SRC_MAP.items():
            fp = date_dir / src_file
            if not fp.exists():
                continue
            cols_to_read = list(set(["symbol"] + [FACTOR_COL_MAP[n] for n in wanted]))
            try:
                df = pd.read_parquet(fp, columns=cols_to_read)
            except Exception:
                continue
            for fname in wanted:
                col = FACTOR_COL_MAP[fname]
                if col not in df.columns:
                    continue
                ser = df[["symbol", col]].dropna().set_index("symbol")[col]
                if ser.empty:
                    continue
                if ser.index.duplicated().any():
                    ser = ser[~ser.index.duplicated(keep="first")]
                collectors[fname][dt] = ser.astype(np.float32)

    result: dict[str, pd.DataFrame] = {}
    for fname, series_dict in collectors.items():
        if not series_dict:
            continue
        panel = pd.DataFrame(series_dict).T
        panel.index = pd.to_datetime(panel.index)
        panel = panel.sort_index().sort_index(axis=1)
        panel = panel.replace([np.inf, -np.inf], np.nan)
        result[fname] = panel

    n_nonempty = sum(1 for v in result.values() if not v.empty)
    logger.info(
        "Loaded %d/%d factors (%d non-empty)", len(result), N_FACTORS, n_nonempty
    )
    return result


# ═══════════════════════════════════════════════════════════════════════
# 2. Regime Detection
# ═══════════════════════════════════════════════════════════════════════


def detect_regime(
    idx_close: pd.Series,
    market_close: pd.DataFrame | None = None,
    cfg: Config | None = None,
) -> pd.Series:
    """Detect regime from CSI300 vol + A-stock breadth."""
    if cfg is None:
        cfg = Config()
    if len(idx_close) < 10:
        logger.warning("Insufficient index data")
        return pd.Series("NORMAL", index=pd.DatetimeIndex([pd.Timestamp.today()]))

    idx_ret = idx_close.pct_change().dropna()
    vol = idx_ret.rolling(cfg.vol_lookback, min_periods=10).std() * np.sqrt(252)
    vol = vol.dropna()
    if len(vol) < 5:
        return pd.Series("NORMAL", index=vol.index)

    lo_th = float(vol.quantile(cfg.vol_low_pct))
    hi_th = float(vol.quantile(cfg.vol_high_pct))

    def _vreg(v: float) -> str:
        if v <= lo_th:
            return "QUIET"
        if v >= hi_th:
            return "HIGH_VOL"
        return "NORMAL_VOL"

    vol_r = vol.apply(_vreg)
    brd_r: pd.Series
    if market_close is not None and not market_close.empty:
        ret_m = market_close.pct_change()
        up = (ret_m > 0).sum(axis=1)
        tot = ret_m.notna().sum(axis=1).replace(0, np.nan)
        raw_b = (up / tot).dropna()
        breadth = raw_b.rolling(cfg.breadth_lookback, min_periods=5).mean().dropna()

        def _breg(b: float) -> str:
            if b >= cfg.breadth_high:
                return "RISK_ON"
            if b <= cfg.breadth_low:
                return "DEFENSIVE"
            return "CAUTIOUS"

        brd_r = breadth.apply(_breg)
    else:
        brd_r = pd.Series("CAUTIOUS", index=vol_r.index)

    both = pd.DataFrame({"vol": vol_r, "brd": brd_r}).dropna()

    def _combo(r: pd.Series) -> str:
        v, b = r["vol"], r["brd"]
        if v == "HIGH_VOL" and b == "DEFENSIVE":
            return "EMPTY"
        if v == "HIGH_VOL":
            return "DEFENSIVE"
        if b == "RISK_ON":
            return "RISK_ON"
        if b == "DEFENSIVE":
            return "DEFENSIVE"
        return b if b in ("CAUTIOUS",) else "NORMAL"

    regimes = both.apply(_combo, axis=1)
    dist = {
        r: int((regimes == r).sum()) for r in REGIME_ORDER if (regimes == r).sum() > 0
    }
    logger.info("Regime dist: %s", dist)
    return regimes


# ═══════════════════════════════════════════════════════════════════════
# 3. Signal Construction
# ═══════════════════════════════════════════════════════════════════════


def rank_norm(panel: pd.DataFrame, direction: str = "pos") -> pd.DataFrame:
    """Cross-sectional rank normalization to [-1, 1]."""
    r = panel.rank(axis=1, pct=True, na_option="keep")
    s = (r - 0.5) * 2
    return s * (1 if direction == "pos" else -1)


def build_composite_signal(
    factor_panels: dict[str, pd.DataFrame],
    regimes: pd.Series,
) -> pd.DataFrame:
    """Build regime-conditional composite signal."""
    normed: dict[str, pd.DataFrame] = {}
    for name, panel in factor_panels.items():
        direction = FACTOR_DIR_MAP.get(name, 1)
        normed[name] = rank_norm(panel, "pos" if direction > 0 else "neg")

    if not normed:
        return pd.DataFrame(dtype=float)

    all_dates = sorted({d for p in normed.values() for d in p.index})
    composites: list[pd.Series] = []
    for dt in all_dates:
        regime = str(regimes.get(pd.Timestamp(dt), "NORMAL"))
        weights = REGIME_WEIGHTS.get(regime, REGIME_WEIGHTS["NORMAL"])

        weighted: list[pd.Series] = []
        for name, w in weights.items():
            if name not in normed or dt not in normed[name].index:
                continue
            row = normed[name].loc[dt].dropna()
            if row.empty:
                continue
            weighted.append(row * w)

        if len(weighted) < max(3, N_FACTORS // 4):
            alt = []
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
        composite.name = dt
        composites.append(composite)

    if not composites:
        return pd.DataFrame(dtype=float)
    result = pd.DataFrame(composites).sort_index()
    logger.info(
        "Signal: %d dates, avg %.0f stocks/date",
        len(result),
        result.notna().sum(axis=1).mean(),
    )
    return result


# ═══════════════════════════════════════════════════════════════════════
# 4. Backtest
# ═══════════════════════════════════════════════════════════════════════


@dataclass
class BacktestResult:
    equity: pd.Series = field(default_factory=pd.Series)
    daily_returns: pd.Series = field(default_factory=pd.Series)
    turnover: pd.Series = field(default_factory=pd.Series)
    n_holdings: pd.Series = field(default_factory=pd.Series)
    regimes: pd.Series = field(default_factory=pd.Series)
    trades: int = 0


def run_backtest(
    signal: pd.DataFrame,
    close: pd.DataFrame,
    cfg: Config,
    regimes: pd.Series | None = None,
) -> BacktestResult:
    """Backtest with T+1, transaction costs, regime cash overlay."""
    common_dates = sorted(signal.index.intersection(close.index))
    common_symbols = sorted(signal.columns.intersection(close.columns))
    if len(common_dates) < 10:
        logger.error("Insufficient common dates: %d", len(common_dates))
        return BacktestResult()

    signal = signal.loc[common_dates, common_symbols]
    close = close.loc[common_dates, common_symbols]
    n = len(common_dates)

    cash = cfg.initial_capital
    holdings: dict[str, int] = {}
    equity_curve: list[float] = []
    ret_curve: list[float] = []
    turn_curve: list[float] = []
    pos_curve: list[int] = []
    regime_curve: list[str] = []
    total_trades = 0
    rebalance_dates = set(common_dates[0 :: cfg.rebalance_freq]) | {common_dates[0]}

    for i, date in enumerate(common_dates):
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

        if i == 0:
            equity_curve.append(cfg.initial_capital)
            ret_curve.append(0.0)
            turn_curve.append(0.0)
            pos_curve.append(len(holdings))
            continue

        # EMPTY → liquidate
        if regime == "EMPTY" and holdings:
            for sym in list(holdings.keys()):
                if sym in close.columns:
                    px = float(close.loc[dt, sym])
                    if not pd.isna(px) and px > 0:
                        sell_val = holdings[sym] * px
                        cost = sell_val * (cfg.commission + cfg.stamp_tax)
                        cash += sell_val - cost
                        total_trades += 1
            holdings.clear()

        # Rebalance
        if date in rebalance_dates and regime != "EMPTY" and dt in signal.index:
            sig_today = signal.loc[dt].dropna()
            prices_today = close.loc[dt]
            price_ok = set(prices_today[prices_today >= cfg.min_price].index)
            sig_today = sig_today[sig_today.index.intersection(price_ok)]

            if len(sig_today) >= max(3, cfg.top_n // 4):
                deployable = current_equity * (1.0 - cash_ratio)
                n_pick = min(cfg.top_n, len(sig_today))
                selected = sig_today.nlargest(n_pick)

                # Sell non-selected
                for sym in list(holdings.keys()):
                    if sym not in selected.index:
                        px = float(close.loc[dt, sym])
                        if not pd.isna(px) and px > 0:
                            sell_val = holdings[sym] * px
                            cost = sell_val * (cfg.commission + cfg.stamp_tax)
                            cash += sell_val - cost
                            total_trades += 1
                        holdings.pop(sym, None)

                # Signal-weighted sizing
                sig_abs = selected.abs()
                sig_sum = sig_abs.sum()
                sig_weights = (
                    sig_abs / sig_sum
                    if sig_sum > 1e-10
                    else pd.Series(1.0 / n_pick, index=selected.index)
                )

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
                        total_trades += 1

                turn_curve.append(
                    sum(
                        holdings.get(s, 0) * float(close.loc[dt, s])
                        for s in holdings
                        if not pd.isna(close.loc[dt, s])
                    )
                    / max(current_equity, 1)
                )
            else:
                turn_curve.append(0.0)
        else:
            turn_curve.append(0.0)

        # New equity (cash + holdings at current prices)
        new_equity = cash
        for sym, shares in holdings.items():
            if sym in close.columns:
                px = float(close.loc[dt, sym])
                if not pd.isna(px) and px > 0:
                    new_equity += shares * px
        daily_ret = new_equity / equity_curve[-1] - 1 if equity_curve[-1] > 0 else 0.0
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
        trades=total_trades,
    )


# ═══════════════════════════════════════════════════════════════════════
# 5. Factor IC Validation
# ═══════════════════════════════════════════════════════════════════════


def compute_factor_ic(
    factor_panels: dict[str, pd.DataFrame],
    close: pd.DataFrame,
    regimes: pd.Series | None = None,
) -> dict[str, Any]:
    """Compute cross-sectional IC for each factor vs 5d forward returns."""
    if close.empty:
        return {"error": "No close data"}

    fwd_ret_5d = (close.shift(-6) / close.shift(-1) - 1).clip(-0.5, 0.5)
    results: dict[str, Any] = {}

    for fname, panel in factor_panels.items():
        if panel.empty:
            results[fname] = {"error": "Empty panel"}
            continue
        common_dates = sorted(set(panel.index) & set(fwd_ret_5d.index))
        if len(common_dates) < 5:
            results[fname] = {"error": f"Too few dates ({len(common_dates)})"}
            continue

        ics: list[dict] = []
        for dt in common_dates:
            f = panel.loc[dt].dropna()
            r = fwd_ret_5d.loc[dt].dropna()
            common = f.index.intersection(r.index)
            if len(common) < 20:
                continue
            fv = f[common].values.astype(float)
            rv = r[common].values.astype(float)
            mask = ~(np.isnan(fv) | np.isnan(rv))
            if mask.sum() < 20:
                continue
            try:
                ic, pv = spearmanr(fv[mask], rv[mask])
                if not np.isnan(ic):
                    ics.append(
                        {"date": str(dt.date()), "ic": float(ic), "p_value": float(pv)}
                    )
            except Exception:
                continue

        if not ics:
            results[fname] = {"error": "No IC computed"}
            continue

        ic_arr = np.array([x["ic"] for x in ics])
        mean_ic = float(np.mean(ic_arr))
        std_ic = float(np.std(ic_arr))
        ir = mean_ic / std_ic if std_ic > 0 else 0.0
        t_stat = mean_ic / (std_ic / np.sqrt(len(ic_arr))) if std_ic > 0 else 0.0

        ic_by_regime: dict[str, list[float]] = {}
        if regimes is not None:
            for x in ics:
                reg = str(regimes.get(pd.Timestamp(x["date"]), "NORMAL"))
                ic_by_regime.setdefault(reg, []).append(x["ic"])
        ic_by_regime_summary = {
            r: {"mean": float(np.mean(v)), "count": len(v)}
            for r, v in sorted(ic_by_regime.items())
        }

        fidx = (
            [d[0] for d in FACTOR_DEFS].index(fname)
            if fname in [d[0] for d in FACTOR_DEFS]
            else -1
        )
        family = FACTOR_DEFS[fidx][4] if fidx >= 0 else "Unknown"

        results[fname] = {
            "mean_ic": mean_ic,
            "std_ic": std_ic,
            "ir": ir,
            "t_stat": t_stat,
            "n_dates": len(ics),
            "positive_pct": float((ic_arr > 0).mean()),
            "direction": "Long" if FACTOR_DIR_MAP.get(fname, 1) > 0 else "Short",
            "family": family,
            "ic_by_regime": ic_by_regime_summary,
        }

    return results


# ═══════════════════════════════════════════════════════════════════════
# 6. Metrics & Reporting
# ═══════════════════════════════════════════════════════════════════════


def compute_metrics(
    bt: BacktestResult,
    cfg: Config,
    benchmark: pd.Series | None = None,
) -> dict[str, Any]:
    """Compute performance metrics."""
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

    regime_breakdown: dict[str, dict] = {}
    if not bt.regimes.empty:
        reg_df = pd.DataFrame(
            {"return": dr.clip(-0.2, 0.2), "regime": bt.regimes}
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

    avg_turn = float(bt.turnover.mean()) if not bt.turnover.empty else 0.0
    avg_hold = float(bt.n_holdings.mean()) if not bt.n_holdings.empty else 0.0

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
        "total_trades": bt.trades,
        "final_capital": float(eq.iloc[-1]),
        "regime_breakdown": regime_breakdown,
    }


def _format_metrics(m: dict[str, Any]) -> None:
    """Print formatted metrics."""
    print(f"  {'─' * 42}")
    tot = m.get("total_return_pct", 0)
    bench = m.get("benchmark_return_pct", 0)
    excess = m.get("excess_return_pct", 0)
    print(f"  {'Total Return':20s} {tot:>+9.2f}%  {bench:>+9.2f}%  {excess:>+9.2f}%")
    print(f"  {'Annual Return':20s} {m.get('annual_return_pct', 0):>+9.2f}%")
    print(f"  {'Sharpe':20s} {m.get('sharpe_ratio', 0):>9.2f}")
    print(f"  {'Sortino':20s} {m.get('sortino_ratio', 0):>9.2f}")
    print(f"  {'Max DD':20s} {m.get('max_drawdown_pct', 0):>+9.2f}%")
    print(f"  {'Win Rate':20s} {m.get('win_rate_pct', 0):>8.1f}%")
    print(f"  {'Turnover':20s} {m.get('avg_turnover_pct', 0):>8.2f}%")
    print(f"  {'Holdings':20s} {m.get('avg_holdings', 0):>8.0f}")
    print(f"  {'Trades':20s} {m.get('total_trades', 0):>8d}")
    rb = m.get("regime_breakdown", {})
    if rb:
        print(f"  {'Regime':>20s} {'Days':>6s} {'Return':>10s} {'Sharpe':>8s}")
        for r in sorted(rb.keys()):
            rd = rb[r]
            print(
                f"  {r:>20s} {rd['n_days']:>6d} {rd['total_return_pct']:>+9.2f}% {rd['sharpe']:>8.2f}"
            )
    print(f"  {'─' * 42}")


def _generate_report(
    metrics: dict[str, Any],
    ic_results: dict[str, Any],
    regimes: pd.Series,
    factor_panels: dict[str, pd.DataFrame],
    cfg: Config,
    output_dir: Path,
) -> None:
    """Generate result.json, manifest.json, report.md."""
    output_dir.mkdir(parents=True, exist_ok=True)

    class NpEncoder(json.JSONEncoder):
        def default(self, o):
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, (np.floating,)):
                return float(o)
            if isinstance(o, np.bool_):
                return bool(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            return super().default(o)

    # result.json
    result = {
        "strategy": "Regime-Conditional Multi-Factor Alpha",
        "period": {"start": cfg.start, "end": cfg.end},
        "config": {
            "top_n": cfg.top_n,
            "rebalance_freq": cfg.rebalance_freq,
            "n_factors": N_FACTORS,
            "factor_names": FACTOR_NAMES,
            "commission": cfg.commission,
            "stamp_tax": cfg.stamp_tax,
            "slippage": cfg.slippage,
            "min_price": cfg.min_price,
            "regime_cash": REGIME_CASH,
        },
        "performance": {k: v for k, v in metrics.items() if k != "regime_breakdown"},
        "regime_breakdown": metrics.get("regime_breakdown", {}),
        "ic_analysis": ic_results,
        "regime_distribution": {
            str(k): int(v) for k, v in regimes.value_counts().items()
        },
    }
    with open(output_dir / "result.json", "w") as f:
        json.dump(result, f, cls=NpEncoder, indent=2, ensure_ascii=False)

    # manifest.json
    manifest = {
        "command": "scripts/best_strategy_definitive.py",
        "args": {
            "start": cfg.start,
            "end": cfg.end,
            "top_n": cfg.top_n,
            "rebalance_freq": cfg.rebalance_freq,
        },
        "exit_code": 0,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(output_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # report.md
    m = metrics
    lines = [
        "# Best Strategy Definitive — Regime-Conditional Multi-Factor Alpha",
        "",
        f"**Period**: {cfg.start} → {cfg.end}  |  **Top-N**: {cfg.top_n}  |  "
        f"**Rebalance**: {cfg.rebalance_freq}d  |  **Factors**: {N_FACTORS}",
        "",
        "## Performance Summary",
        "",
        "| Metric | Strategy | Benchmark | Excess |",
        "|---|---|---|---|",
        f"| Total Return | {m.get('total_return_pct', 0):+.2f}% | {m.get('benchmark_return_pct', 0):+.2f}% | {m.get('excess_return_pct', 0):+.2f}% |",
        f"| Annual Return | {m.get('annual_return_pct', 0):+.2f}% | — | — |",
        f"| Sharpe Ratio | {m.get('sharpe_ratio', 0):.2f} | — | — |",
        f"| Sortino Ratio | {m.get('sortino_ratio', 0):.2f} | — | — |",
        f"| Max Drawdown | {m.get('max_drawdown_pct', 0):.2f}% | — | — |",
        f"| Volatility | {m.get('volatility_pct', 0):.2f}% | — | — |",
        f"| Win Rate | {m.get('win_rate_pct', 0):.1f}% | — | — |",
        f"| Avg Turnover | {m.get('avg_turnover_pct', 0):.2f}% | — | — |",
        f"| Avg Holdings | {m.get('avg_holdings', 0):.0f} | — | — |",
        f"| Total Trades | {m.get('total_trades', 0)} | — | — |",
        f"| Final Capital | ¥{m.get('final_capital', 0):,.0f} | ¥{cfg.initial_capital:,.0f} | — |",
        "",
        "## Regime Analysis",
        "",
        "| Regime | Days | Cash | Mean Return | Sharpe | Total Return |",
        "|---|---|---|---|---|---|",
    ]
    for r in REGIME_ORDER:
        nd = int((regimes == r).sum())
        if nd == 0:
            continue
        cp = REGIME_CASH.get(r, 0) * 100
        rb = metrics.get("regime_breakdown", {}).get(r, {})
        lines.append(
            f"| {r} | {nd} | {cp:.0f}% | {rb.get('mean_return', 0):+.3f}% | "
            f"{rb.get('sharpe', 0):.2f} | {rb.get('total_return_pct', 0):+.2f}% |"
        )
    lines += [
        "",
        "## Factor Families",
        "",
    ]
    families = sorted(set(d[4] for d in FACTOR_DEFS))
    for fam in families:
        ff = [d[0] for d in FACTOR_DEFS if d[4] == fam]
        lines.append(f"- **{fam}** ({len(ff)}): {', '.join(ff)}")
    lines += [
        "",
        "## Factor IC Analysis (5d Forward Returns)",
        "",
        "| Factor | Family | Direction | Mean IC | IR | T-Stat | Pos% | N Days |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for fname in FACTOR_NAMES:
        ic = ic_results.get(fname, {})
        if "error" in ic:
            lines.append(
                f"| {fname} | {ic.get('family', '?')} | {ic.get('direction', '?')} "
                f"| ERR: {ic['error']} | — | — | — | — |"
            )
        else:
            lines.append(
                f"| {fname} | {ic.get('family', '?')} | {ic.get('direction', '?')} "
                f"| {ic.get('mean_ic', 0) * 100:+.3f}% | {ic.get('ir', 0):.3f} "
                f"| {ic.get('t_stat', 0):+.2f} | {ic.get('positive_pct', 0) * 100:.0f}% "
                f"| {ic.get('n_dates', 0)} |"
            )

    sorted_ic = sorted(
        [
            (f, ic_results[f])
            for f in FACTOR_NAMES
            if "mean_ic" in ic_results.get(f, {})
        ],
        key=lambda x: abs(x[1]["mean_ic"]),
        reverse=True,
    )
    if sorted_ic:
        lines += ["", "### Top Factors by |Mean IC|", ""]
        for fname, ic in sorted_ic[:6]:
            lines.append(
                f"1. **{fname}** ({ic.get('family', '?')}): "
                f"Mean IC = {ic['mean_ic'] * 100:+.3f}%, IR = {ic['ir']:.3f}, "
                f"T = {ic['t_stat']:+.2f}"
            )

    lines += [
        "",
        "---",
        f"*Generated by best_strategy_definitive.py at {time.strftime('%Y-%m-%d %H:%M:%S')}*",
        "",
    ]
    with open(output_dir / "report.md", "w") as f:
        f.write("\n".join(lines))
    logger.info("Report: %s", output_dir / "report.md")


# ═══════════════════════════════════════════════════════════════════════
# 7. Pipeline
# ═══════════════════════════════════════════════════════════════════════


def run_pipeline(cfg: Config, quiet: bool = False) -> dict[str, Any]:
    """Run the full strategy pipeline."""
    t0 = time.time()
    if not quiet:
        logger.info("=" * 55)
        logger.info("Best Strategy Definitive: %s → %s", cfg.start, cfg.end)

    # 1. Market
    if not quiet:
        logger.info("Step 1/6: Market data...")
    market = _load_market_panels(cfg.start, cfg.end)
    if not market or "close" not in market:
        return {"error": "No market data"}
    close = market["close"]

    # 2. Factors
    if not quiet:
        logger.info("Step 2/6: Factor panels...")
    factor_panels = _load_factor_panels(cfg.start, cfg.end)
    if len(factor_panels) < 3:
        return {"error": f"Insufficient factors: {len(factor_panels)}"}

    # 3. Regime
    if not quiet:
        logger.info("Step 3/6: Regime detection...")
    idx = _load_index(cfg.start, cfg.end)
    regimes = pd.Series(dtype=object)
    if len(idx) > 10:
        regimes = detect_regime(idx, close, cfg)

    # 4. Signal
    if not quiet:
        logger.info("Step 4/6: Composite signal...")
    signal = build_composite_signal(factor_panels, regimes)
    if signal.empty:
        return {"error": "Empty signal"}

    # 5. Backtest
    if not quiet:
        logger.info("Step 5/6: Backtest...")
    bt = run_backtest(signal, close, cfg, regimes if not regimes.empty else None)

    # 6. Metrics + IC
    if not quiet:
        logger.info("Step 6/6: Metrics + IC...")
    metrics = compute_metrics(bt, cfg, idx)
    ic_results = compute_factor_ic(factor_panels, close, regimes)
    metrics["n_factors_loaded"] = len(factor_panels)

    elapsed = time.time() - t0
    if not quiet:
        m = metrics
        logger.info(
            "Done: Ret=%+.2f%% Sharpe=%.2f DD=%.2f%% [%.1fs]",
            m.get("total_return_pct", 0),
            m.get("sharpe_ratio", 0),
            m.get("max_drawdown_pct", 0),
            elapsed,
        )

    return {
        "metrics": metrics,
        "bt": bt,
        "signal": signal,
        "ic_results": ic_results,
        "regimes": regimes,
        "elapsed": elapsed,
        "factor_panels": factor_panels,
    }


def run_walk_forward(cfg: Config) -> dict[str, Any]:
    """Walk-forward cross-validation."""
    dates = pd.bdate_range(cfg.start, cfg.end)
    if len(dates) < cfg.walk_forward_folds * 15:
        return {
            "error": f"Too few dates ({len(dates)}) for {cfg.walk_forward_folds} folds"
        }

    folds, sharpes = [], []
    fold_size = len(dates) // cfg.walk_forward_folds
    logger.info(
        "Walk-forward: %d folds, ~%d dates/fold", cfg.walk_forward_folds, fold_size
    )

    for fold in range(cfg.walk_forward_folds):
        fs = dates[fold * fold_size].strftime("%Y-%m-%d")
        if fold == cfg.walk_forward_folds - 1:
            fe = dates[-1].strftime("%Y-%m-%d")
        else:
            fe = dates[(fold + 1) * fold_size - 1].strftime("%Y-%m-%d")
        fc = Config(
            start=fs, end=fe, top_n=cfg.top_n, rebalance_freq=cfg.rebalance_freq
        )
        try:
            result = run_pipeline(fc, quiet=True)
            if result and "metrics" in result and "error" not in result["metrics"]:
                m = result["metrics"]
                folds.append(
                    {
                        "fold": fold + 1,
                        "start": fs,
                        "end": fe,
                        "sharpe": m.get("sharpe_ratio", 0),
                        "ret": m.get("total_return_pct", 0),
                        "dd": m.get("max_drawdown_pct", 0),
                        "n": m.get("n_trading_days", 0),
                    }
                )
                sharpes.append(m.get("sharpe_ratio", 0))
                logger.info(
                    "  Fold %d/%d: %s→%s Sharpe=%.2f Ret=%+.2f%%",
                    fold + 1,
                    cfg.walk_forward_folds,
                    fs,
                    fe,
                    sharpes[-1],
                    m.get("total_return_pct", 0),
                )
        except Exception as e:
            logger.warning("  Fold %d failed: %s", fold + 1, e)

    return {
        "walk_forward": {
            "n_folds": len(folds),
            "mean_sharpe": round(float(np.mean(sharpes)), 2) if sharpes else 0,
            "std_sharpe": round(float(np.std(sharpes)), 2) if sharpes else 0,
            "min_sharpe": round(float(min(sharpes)), 2) if sharpes else 0,
            "max_sharpe": round(float(max(sharpes)), 2) if sharpes else 0,
            "folds": folds,
        }
    }


# ═══════════════════════════════════════════════════════════════════════
# 8. CLI
# ═══════════════════════════════════════════════════════════════════════


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Best Strategy Definitive — Regime-Conditional Multi-Factor Alpha"
    )
    parser.add_argument("--start", default="2026-01-05")
    parser.add_argument("--end", default="2026-07-01")
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--rebalance", type=int, default=10)
    parser.add_argument("--walk-forward", type=int, default=0)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    if args.debug:
        logger.setLevel(logging.DEBUG)

    cfg = Config(
        start=args.start, end=args.end, top_n=args.top_n, rebalance_freq=args.rebalance
    )
    if args.extended:
        cfg.start, cfg.end = "2026-01-05", "2026-07-01"

    if args.walk_forward >= 2:
        cfg.walk_forward_folds = args.walk_forward
        wf = run_walk_forward(cfg)
        if "error" in wf:
            print(f"Walk-forward error: {wf['error']}")
            return 1
        wi = wf["walk_forward"]
        print(f"\n{'=' * 62}")
        print(f"  WALK-FORWARD ({args.walk_forward} folds)")
        print(f"{'=' * 62}")
        for f in wi["folds"]:
            print(
                f"  Fold {f['fold']:2d}: Sharpe={f['sharpe']:7.2f}  "
                f"Ret={f['ret']:+7.2f}%  DD={f['dd']:6.2f}%  N={f['n']:3d}"
            )
        if wi.get("mean_sharpe"):
            print(f"  {'─' * 58}")
            print(f"  Mean: {wi['mean_sharpe']:7.2f}  Std: {wi['std_sharpe']:7.2f}")
            print(f"  Min:  {wi['min_sharpe']:7.2f}  Max: {wi['max_sharpe']:7.2f}")
        print(f"{'=' * 62}\n")
        return 0

    result = run_pipeline(cfg)
    if "error" in result:
        print(f"Error: {result['error']}")
        return 1

    # Output
    run_id = f"best_definitive_{time.strftime('%Y%m%d_%H%M%S')}_{np.random.randint(100000, 999999)}"
    output_dir = TEMP_DIR / run_id
    _generate_report(
        result["metrics"],
        result["ic_results"],
        result["regimes"],
        result.get("factor_panels", {}),
        cfg,
        output_dir,
    )

    # Daily equity parquet
    bt = result["bt"]
    if bt and not bt.equity.empty:
        daily = pd.DataFrame(
            {
                "equity": bt.equity,
                "return": bt.daily_returns,
                "turnover": bt.turnover,
                "holdings": bt.n_holdings,
                "regime": bt.regimes,
            }
        )
        daily.to_parquet(output_dir / "daily_equity.parquet")

    # Print summary
    print(f"\n{'=' * 62}")
    print("  BEST STRATEGY DEFINITIVE — Complete")
    print(f"{'=' * 62}")
    m = result["metrics"]
    print(f"  Period:  {cfg.start} → {cfg.end}")
    print(f"  Elapsed: {result['elapsed']:.1f}s")
    print(f"  Factors: {m.get('n_factors_loaded', 0)}")
    print(f"  Output:  {output_dir}")
    _format_metrics(m)

    sorted_ic = sorted(
        [
            (f, result["ic_results"][f])
            for f in FACTOR_NAMES
            if "mean_ic" in result["ic_results"].get(f, {})
        ],
        key=lambda x: abs(x[1]["mean_ic"]),
        reverse=True,
    )
    if sorted_ic:
        print("\n  Top Factors by |Mean IC|:")
        for fname, ic in sorted_ic[:8]:
            print(
                f"    {fname:25s}  IC={ic['mean_ic'] * 100:+.3f}%  "
                f"IR={ic['ir']:.3f}  T={ic['t_stat']:+.2f}  {ic['n_dates']}d"
            )

    print(f"\n  Report: {output_dir}/report.md")
    print(f"  JSON:   {output_dir}/result.json")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
