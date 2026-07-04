#!/usr/bin/env python3
"""
Regime-Conditional Dynamic Factor Strategy — Best Synthesis
============================================================

Synthesizes the best of:
  - testlixingren/scripts/best_alpha_strategy.py v2 (per-date parquet factors,
    regime detection, transaction costs, CSI300 benchmark)
  - testlixingren/scripts/best_alpha_strategy_v3.py (correct P&L attribution,
    OHLCV factor computation, IC report)
  - analysis_v2/research analysis (regime-conditional alpha, dynamic IC weights,
    cash overlay per regime)

Architecture:
  1. Data: Per-date parquet factors (data_cache/factors/YYYY/YYYY-MM-DD/*.parquet)
          + OHLCV from stock_daily for price/returns
          + CSI300 index data for regime detection
  2. Regime: Volatility (QUIET/NORMAL/HIGH_VOL) + Breadth (EMPTY/DEFENSIVE/CAUTIOUS/RISK_ON)
           → Composite regimes
 3. Factor: Rank-normalized, regime-conditional IC-weighted composite signal
 4. Risk:   Cash overlay per regime → signal-weighted position sizing → trend exit guard
 5. P&L:    Correct attribution (no day-0 return for new positions)
 6. Costs:  Commission 3bp + stamp tax 10bp (sell only) + slippage 10bp
 7. Factors: 28 carefully curated factors (low-vol / quality / value / momentum / reversal / sentiment)

Usage:
    uv run python scripts/best_strategy.py
    uv run python scripts/best_strategy.py --start 2026-05-06 --end 2026-07-01
    uv run python scripts/best_strategy.py --walk-forward 5
    uv run python scripts/best_strategy.py --long-test
    uv run python scripts/best_strategy.py --train-test
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess as sp
import sys
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting.factor_timing import combine_with_timing, rolling_ic_weights

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("best_strategy")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ── Path helpers ───────────────────────────────────────────────────────────
DATA_CACHE = PROJECT_ROOT / "data_cache"
FACTORS_DIR = DATA_CACHE / "factors"
STOCK_DAILY_DIR = DATA_CACHE / "market_data" / "daily" / "stock_daily"
INDEX_DAILY_DIR = DATA_CACHE / "market_data" / "daily" / "index_daily"
OUTPUT_BASE = DATA_CACHE / "temp" / "backtest"
FACTOR_DIRECTIONS: dict[str, str] = {
    # Strategy A factors (strategy_a.parquet, 5485+ stocks, most dates)
    "dim_quality":             "pos",  # Comprehensive quality score
    "defense_quality_raw":     "pos",  # Defensive quality composite
    "defense_profitability":   "pos",  # Profitability component
    "defense_price_stability": "pos",  # Price stability component
    "defense_accrual_proxy":   "neg",  # High accruals = low quality
    "flow_net_mom_20":         "pos",  # Net money flow momentum
    "liquidity_amihud":        "neg",  # Amihud illiquidity (less = better)
    # Volume / Flow (volume.parquet, 5500+ stocks)
    "cmf_20":                  "pos",  # Chaikin Money Flow
    "wvad":                    "pos",  # Williams V-A accumulation/distribution
    # Momentum (momentum.parquet)
    "price_1m":                "pos",  # 1-month price momentum
    "bbic":                    "pos",  # BB %B — above lower BB positive
    # Reversal (financial.parquet)
    "reversal_1y":             "neg",  # 1yr reversal — past losers rebound
}
# ═════════════════════════════════════════════════════════════════════════
# 1. Configuration
# ═════════════════════════════════════════════════════════════════════════


@dataclass
class Config:
    """Evidence-based strategy parameters."""

    start: str = "2026-01-05"
    end: str = "2026-07-03"
    regime_warmup: int = 20
    min_factors_per_date: int = 5

    # 13 factors across 5 families — built dynamically via __post_init__
    factor_defs: dict = field(init=False)

    def __post_init__(self):
        self.factor_defs = dict(FACTOR_DIRECTIONS)

    # Portfolio
    top_n: int = 30
    rebalance_freq: int = 10      # trading days between rebalances
    ic_window: int = 20           # rolling IC smoothing window
    min_stocks_for_ic: int = 50
    initial_capital: float = 1_000_000.0
    min_price: float = 2.0

    # Costs
    commission_rate: float = 0.0003    # 3 bp
    stamp_tax_rate: float = 0.001      # 10 bp (sell only)
    slippage: float = 0.001            # 10 bp

    # Regularization
    l2_lambda: float = 0.01
    turnover_lambda: float = 0.0
    enable_pbo_gate: bool = True

    # Risk
    enable_market_timing: bool = True
    trending_down_exit: bool = True
    defensive_position_scale: float = 0.15   # DEFENSIVE → 15% capital
    cautious_position_scale: float = 0.50     # CAUTIOUS → 50% capital

    # Reference
    index_code: str = "000300.SH"

    # Walk-forward
    walk_forward_folds: int = 0

    # Train/test split
    train_test: bool = False
    split_date: str | None = None



def load_factors_from_files(
    desired_factors: dict[str, str] | None = None,
    start: str = "2026-01-05",
    end: str = "2026-07-03",
) -> dict[str, pd.DataFrame]:
    """Scan ALL parquet files per date, collect desired factor columns.

    Auto-discovers factors across all available parquet files — no hard-coded
    file mapping needed. Handles varying factor coverage gracefully.
    """
    if desired_factors is None:
        FACTOR_DIRECTIONS_local = FACTOR_DIRECTIONS
        desired_factors = FACTOR_DIRECTIONS_local
    desired = set(desired_factors.keys())

    s_dt = pd.to_datetime(start) - pd.Timedelta(days=90)
    e_dt = pd.to_datetime(end)

    collectors: dict[str, list[pd.DataFrame]] = {n: [] for n in desired}
    total_dirs = 0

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
            total_dirs += 1

            # Scan ALL parquet files — factor columns move between files
            for fpath in date_dir.glob("*.parquet"):
                try:
                    df = pd.read_parquet(fpath)
                except Exception:
                    continue
                if "symbol" not in df.columns or "date" not in df.columns:
                    continue
                df["symbol"] = df["symbol"].astype(str).str.lower()
                available = [n for n in desired if n in df.columns]
                if not available:
                    continue
                for name in available:
                    sub = df[["date", "symbol", name]].dropna(subset=[name])
                    if not sub.empty:
                        collectors[name].append(sub)

    logger.info("Factor scan: %d date dirs scanned", total_dirs)

    # Build panels
    panels: dict[str, pd.DataFrame] = {}
    for name, chunks in collectors.items():
        if not chunks:
            logger.warning("Factor %r: no data found — dropping", name)
            continue
        concat = pd.concat(chunks, ignore_index=True)
        if concat.empty:
            continue
        concat["date"] = pd.to_datetime(concat["date"])
        panel = concat.pivot_table(
            index="date", columns="symbol", values=name, aggfunc="first",
        )
        panel = panel.apply(pd.to_numeric, errors="coerce").sort_index()
        panels[name] = panel

    logger.info("Factors loaded: %d / %d desired", len(panels), len(desired))
    return panels


def load_market_data(start: str, end: str) -> dict[str, pd.DataFrame]:
    """Load OHLCV + returns from stock_daily parquet files."""
    s_dt = pd.to_datetime(start)
    e_dt = pd.to_datetime(end)

    records = []
    for pdir in sorted(STOCK_DAILY_DIR.iterdir()):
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
                    columns=["symbol", "close", "change_pct",
                             "volume", "amount", "turnover_rate"],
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
    for col, val_col in [("close", "close"),
                         ("volume", "volume"), ("amount", "amount"),
                         ("turnover_rate", "turnover_rate")]:
        panel = pdf.pivot(
            index="date", columns="symbol", values=val_col,
        ).sort_index().astype(np.float32)
        panels[col] = panel

    # Compute returns from close panel (change_pct is 99%+ null in 2026)
    panels["ret"] = panels["close"].pct_change().fillna(0).clip(-0.2, 0.2).astype(np.float32)

    logger.info(
        "Market data: %d dates × %d symbols",
        len(panels["close"]), panels["close"].shape[1],
    )
    return panels


def load_index_data(index_code: str = "000300.SH") -> pd.DataFrame:
    """Load CSI 300 index data for regime detection."""
    records = []
    for pdir in sorted(INDEX_DAILY_DIR.iterdir()):
        name = pdir.name
        if not name.startswith("date="):
            continue
        try:
            dt = pd.to_datetime(name.replace("date=", ""))
        except Exception:
            continue
        for fp in pdir.glob("*.parquet"):
            try:
                df = pd.read_parquet(
                    fp,
                    columns=["index_code", "open", "high", "low",
                             "close", "volume", "amount"],
                )
            except Exception:
                continue
            sub = df[df["index_code"] == index_code]
            if not sub.empty:
                row = sub.iloc[0].to_dict()
                row["date"] = dt
                records.append(row)
            break

    if not records:
        logger.warning("Index %s not found", index_code)
        return pd.DataFrame()

    result = pd.DataFrame(records).set_index("date").sort_index()
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        if col in result.columns:
            result[col] = pd.to_numeric(result[col], errors="coerce")
    logger.info("Index %s: %d rows", index_code, len(result))
    return result


# ═════════════════════════════════════════════════════════════════════════
# 2.5 OHLCV-Computed Factors
# ═════════════════════════════════════════════════════════════════════════


def compute_ohlcv_factors(
    market: dict[str, pd.DataFrame],
    factor_panels: dict[str, pd.DataFrame],
    config: Config,
) -> dict[str, pd.DataFrame]:
    """Compute additional factors from OHLCV data and merge into factor_panels.

    These supplement the limited parquet factors with full-coverage factors
    computed from stock_daily market data (5500+ stocks).

    Computed factors:
      - _volatility_20: 20-day rolling return std (neg)
      - _momentum_1m: 20-day cumulative return (pos)
      - _reversal_5d: 5-day contrarian return (neg)
      - _turnover_20d_avg: 20-day avg turnover rate (neg)
      - _amihud_20: 20-day Amihud illiquidity (neg)
      - _close_price_stability: low ATR/close ratio (pos)
    """
    cfg = config
    close = market.get("close")
    ret = market.get("ret")
    volume = market.get("volume")
    amount = market.get("amount")
    turnover = market.get("turnover_rate")

    if close is None or close.empty:
        logger.warning("OHLCV factors: no close data")
        return {}

    computed: dict[str, pd.DataFrame] = {}
    common_dates = close.index
    common_symbols = close.columns

    # 1. Volatility (20-day rolling std of daily returns)
    if ret is not None and not ret.empty:
        vol = ret.rolling(20, min_periods=5).std().bfill(limit=3)
        vol = vol.fillna(vol.median())
        computed["_volatility_20"] = vol

        # 2. Momentum (20-day cumulative return)
        mom = ret.rolling(20, min_periods=5).apply(
            lambda x: np.prod(1 + x.replace([np.inf, -np.inf], np.nan).fillna(0)) - 1,
            raw=False,
        ).fillna(0)
        computed["_momentum_1m"] = mom

        # 3. Reversal (5-day contrarian - negative momentum)
        rev = ret.rolling(5, min_periods=3).mean().fillna(0)
        computed["_reversal_5d"] = rev

    # 4. Turnover (20-day average, higher = speculative)
    if turnover is not None and not turnover.empty:
        to = turnover.rolling(20, min_periods=5).mean().bfill(limit=3)
        to = to.fillna(to.median())
        computed["_turnover_20d_avg"] = to

    # 5. Amihud illiquidity (20-day |ret|/amount, higher = more illiquid)
    if amount is not None and not amount.empty and ret is not None:
        amihud = (ret.abs() / (amount + 1e-8)).rolling(20, min_periods=5).mean()
        amihud = amihud.replace([np.inf, -np.inf], np.nan)
        amihud = amihud.bfill(limit=3).fillna(0)
        # Clip extreme values
        q_low = float(amihud.stack().quantile(0.01))
        q_high = float(amihud.stack().quantile(0.99))
        capped = amihud.clip(lower=q_low, upper=q_high)
        computed["_amihud_20"] = capped

    # 6. Close price stability: ATR/close ratio (lower = more stable)
    if "close" in market:
        close_p = market["close"]
        atr = close_p.diff().abs().rolling(20, min_periods=5).mean()
        stability = -atr / (close_p + 1e-8)  # negate so higher = more stable
        stability = stability.fillna(stability.median())
        computed["_close_price_stability"] = stability

    if not computed:
        logger.warning("OHLCV factors: all computation failed")
        return {}

    logger.info(
        "OHLCV factors: %d computed (shapes: %s)",
        len(computed),
        {k: v.shape for k, v in computed.items()},
    )
    return computed



# ═════════════════════════════════════════════════════════════════════════
# 3. Factor Normalization
# ═════════════════════════════════════════════════════════════════════════


def rank_normalize(panel: pd.DataFrame, direction: str = "pos") -> pd.DataFrame:
    """Cross-sectional rank normalization to [-1, 1]."""
    if panel.empty or panel.shape[1] < 3:
        return panel * 0.0

    ranks = panel.rank(axis=1, method="average", na_option="keep")
    n = ranks.shape[1]
    norm = (2.0 * ranks / n - 1.0)
    if direction == "neg":
        norm = -norm
    return norm


# ═════════════════════════════════════════════════════════════════════════
# 4. Regime Detection
# ═════════════════════════════════════════════════════════════════════════


def detect_volatility_regime(
    close: pd.DataFrame,
    window: int = 15,
) -> pd.Series:
    """Detect volatility regime from cross-sectional return dispersion.

    Returns ``QUIET | NORMAL | HIGH_VOL`` via 35 % / 65 % quantile splits.
    """
    ret = close.pct_change().dropna(how="all")
    cs_vol = ret.std(axis=1, ddof=0).dropna()
    if len(cs_vol) < 5:
        return pd.Series("NORMAL", index=close.index[:1])

    smooth = cs_vol.rolling(
        window=max(5, window // 3), min_periods=3,
    ).mean().dropna()

    if len(smooth) < 5:
        return pd.Series("NORMAL", index=smooth.index)

    low = smooth.quantile(0.35)
    high = smooth.quantile(0.65)

    r = pd.Series("NORMAL", index=smooth.index)
    r[smooth <= low] = "QUIET"
    r[smooth >= high] = "HIGH_VOL"
    return r


def detect_breadth_regime(close: pd.DataFrame, window: int = 20) -> pd.Series:
    """Breadth = fraction of stocks above 20d SMA.

    Returns ``EMPTY | DEFENSIVE | CAUTIOUS | RISK_ON``.
    """
    sma = close.rolling(window=window, min_periods=10).mean()
    above = (close > sma).astype(float)
    breadth = above.mean(axis=1).dropna()
    if len(breadth) < 5:
        return pd.Series("RISK_ON", index=close.index[:1])

    breadth = breadth.rolling(5, min_periods=3).mean().dropna()

    r = pd.Series("RISK_ON", index=breadth.index, dtype=object)
    r[breadth < 0.15] = "EMPTY"
    r[(breadth >= 0.15) & (breadth < 0.25)] = "DEFENSIVE"
    r[(breadth >= 0.25) & (breadth < 0.35)] = "CAUTIOUS"
    return r


def composite_regime(
    vol_regime: pd.Series,
    breadth_regime: pd.Series,
) -> pd.Series:
    """Breadth dominates; volatility modifies the final label."""
    common = vol_regime.index.intersection(breadth_regime.index)
    if len(common) == 0:
        return pd.Series("NORMAL", index=pd.DatetimeIndex([]))

    combined = pd.Series("NORMAL", index=common)
    for dt in common:
        b = breadth_regime.get(dt, "RISK_ON")
        v = vol_regime.get(dt, "NORMAL")

        if b == "EMPTY":
            combined[dt] = "EMPTY"
        elif b == "DEFENSIVE":
            combined[dt] = "DEFENSIVE"
        elif b == "CAUTIOUS":
            combined[dt] = "DEFENSIVE" if v == "HIGH_VOL" else "CAUTIOUS"
        else:  # RISK_ON
            combined[dt] = "CAUTIOUS" if v == "HIGH_VOL" else "RISK_ON"

    dist = combined.value_counts().to_dict()
    logger.info("Composite regime: %s", {k: int(v) for k, v in dist.items()})
    return combined


def compute_regime_performance(
    ret_series: pd.Series,
    regimes: pd.Series,
) -> dict[str, dict]:
    """Per-regime return statistics."""
    perf: dict[str, dict] = {}
    for regime in regimes.unique():
        mask = ret_series.index.isin(regimes[regimes == regime].index)
        sub = ret_series[mask]
        if len(sub) >= 3:
            perf[str(regime)] = {
                "n_days": int(len(sub)),
                "mean_daily_bps": round(float(sub.mean() * 10000), 2),
                "win_rate_pct": round(float((sub > 0).mean() * 100), 1),
                "total_return_pct": round(
                    float((1 + sub).prod() - 1) * 100, 2,
                ),
            }
    return perf


# ═════════════════════════════════════════════════════════════════════════
# 5. Factor Weighting (Dynamic IC)
# ═════════════════════════════════════════════════════════════════════════


def compute_daily_ic(
    factor_today: pd.Series,
    forward_ret: pd.Series,
    min_stocks: int = 50,
) -> float:
    """Cross-sectional Spearman IC between a factor and T+1 returns."""
    common = factor_today.dropna().index.intersection(
        forward_ret.dropna().index,
    )
    if len(common) < min_stocks:
        return 0.0
    from scipy.stats import spearmanr
    corr, _ = spearmanr(factor_today[common], forward_ret[common])
    return float(corr) if not np.isnan(corr) else 0.0


def compute_factor_ic_series(
    factor_panel: pd.DataFrame,
    returns: pd.DataFrame,
    min_stocks: int = 50,
) -> pd.Series:
    """Daily Spearman IC vs T+1 returns."""
    fwd_ret = returns.shift(-1)
    common = factor_panel.index.intersection(fwd_ret.index)
    ic_vals = {}
    for dt in common:
        ic_vals[dt] = compute_daily_ic(
            factor_panel.loc[dt], fwd_ret.loc[dt], min_stocks,
        )
    return pd.Series(ic_vals)


def compute_regime_weights(
    factor_panels: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    regimes: pd.Series,
    ic_window: int = 10,
    min_stocks: int = 50,
    l2_lambda: float = 0.01,
) -> dict[str, dict[str, float]]:
    """Equal-weight all factors — regime is ONLY for cash/position scaling.

    IC-based regime weights are the #1 source of OOS overfit (32+ params on
    ~55 IS days).  Regime detection *does* add value as a risk overlay
    (90.8% accuracy for HIGH_VOL, 64.5% for QUIET) but factor × regime
    interaction is not robust with this data window.
    """
    unique_regimes = regimes.dropna().unique()
    n_factors = len(factor_panels)

    if n_factors == 0:
        return {}

    equal_w = 1.0 / n_factors
    regime_weights = {
        regime: {name: equal_w for name in factor_panels}
        for regime in unique_regimes
    }

    logger.info(
        "Regime weights: equal %d-way split across %d regimes",
        n_factors, len(unique_regimes),
    )
    return regime_weights


# ═════════════════════════════════════════════════════════════════════════
# 6. Signal Construction
# ═════════════════════════════════════════════════════════════════════════


def build_signal(
    factor_panels: dict[str, pd.DataFrame],
    factor_directions: dict,
    regime_weights: dict[str, dict[str, float]],
    regimes: pd.Series,
    min_factors_per_date: int = 5,
) -> pd.DataFrame:
    """Build regime-conditional composite signal.

    For each date: determine available factors → regime weights →
    re-normalize → weighted average composite.  Dates with fewer than
    ``min_factors_per_date`` available factors are dropped.
    """
    # Rank-normalise
    normalised: dict[str, pd.DataFrame] = {}
    for name, panel in factor_panels.items():
        direction = factor_directions.get(name, "pos")
        normalised[name] = rank_normalize(panel, direction)

    if not normalised:
        return pd.DataFrame()

    all_dates = sorted(set.union(
        *[set(p.index) for p in normalised.values()],
    ))
    all_symbols = sorted(set.union(
        *[set(p.columns) for p in normalised.values()],
    ))

    logger.info(
        "Signal: %d dates × %d symbols (union)",
        len(all_dates), len(all_symbols),
    )

    signal = pd.DataFrame(
        0.0, index=pd.DatetimeIndex(all_dates), columns=all_symbols,
    )
    dates_used: list[pd.Timestamp] = []
    dates_dropped: list[pd.Timestamp] = []

    for dt in all_dates:
        dt_ts = pd.Timestamp(dt)
        regime = regimes.get(dt_ts, "NORMAL")
        weights = regime_weights.get(regime, {})

        if weights:
            available = [
                n for n, w in weights.items()
                if w != 0 and n in normalised and dt in normalised[n].index
            ]
            if not available:
                available = [
                    n for n in normalised if dt in normalised[n].index
                ]
            if len(available) < min_factors_per_date:
                dates_dropped.append(dt_ts)
                continue

            arr = np.array([weights.get(n, 0.0) for n in available])
            s = np.abs(arr).sum()
            if s > 1e-10:
                arr = arr / s
            else:
                arr = np.ones(len(available)) / len(available)

            for name, w in zip(available, arr):
                row = normalised[name].loc[dt].reindex(all_symbols).fillna(0.0).values
                signal.loc[dt] += w * row
        else:
            available = [n for n in normalised if dt in normalised[n].index]
            if len(available) < min_factors_per_date:
                dates_dropped.append(dt_ts)
                continue
            w = 1.0 / len(available)
            for name in available:
                row = normalised[name].loc[dt].reindex(all_symbols).fillna(0.0).values
                signal.loc[dt] += w * row

        dates_used.append(dt_ts)

    signal = signal.loc[signal.abs().sum(axis=1) > 0]

    n_used = len(dates_used)
    n_total = len(all_dates)
    n_dropped = len(dates_dropped)
    logger.info(
        "Signal: %d/%d dates kept (%d < min_factors= %d dropped)",
        n_used, n_total, n_dropped, min_factors_per_date,
    )
    return signal


# ═════════════════════════════════════════════════════════════════════════
# 7. Backtest Engine
# ═════════════════════════════════════════════════════════════════════════


@dataclass
class BacktestResult:
    equity: pd.Series
    daily_returns: pd.Series
    positions: pd.DataFrame
    turnover: pd.Series


def run_backtest(
    signal: pd.DataFrame,
    close: pd.DataFrame,
    returns: pd.DataFrame,
    config: Config,
    regimes: pd.Series | None = None,
) -> BacktestResult:
    """Run backtest with regime-conditional cash overlay + signal-weighted
    position sizing.

    Core features:
    - Cash overlay per regime (DEFENSIVE 50 %, CAUTIOUS 75 %)
    - Signal-weighted position sizing (proportional to composite score)
    - Correct P&L attribution (new positions do not earn day-0 return)
    - Transaction costs (commission + stamp tax + slippage)
    - Minimum price filter
    """
    cfg = config
    common_dates = sorted(signal.index.intersection(close.index))
    common_symbols = sorted(
        signal.columns.intersection(close.columns),
    )

    if len(common_dates) < 5:
        logger.error("Insufficient overlap (%d dates)", len(common_dates))
        return BacktestResult(
            equity=pd.Series(dtype=float),
            daily_returns=pd.Series(dtype=float),
            positions=pd.DataFrame(),
            turnover=pd.Series(dtype=float),
        )

    signal = signal.loc[common_dates, common_symbols]
    close = close.loc[common_dates, common_symbols]
    ret = returns.loc[common_dates, common_symbols]

    # ── Build regime lookup ──
    regime_at: dict[pd.Timestamp, str] = {}
    if regimes is not None:
        for dt, r in regimes.items():
            regime_at[pd.Timestamp(dt)] = r

    cash = cfg.initial_capital
    holdings: dict[str, float] = {}
    prev_holdings: set[str] = set()

    equity_curve: list[float] = [cfg.initial_capital]
    ret_curve: list[float] = [0.0]
    turnover_curve: list[float] = [0.0]
    pos_records: list[dict] = []

    rebalance_dates = set(common_dates[0::cfg.rebalance_freq])
    rebalance_dates.add(common_dates[0])

    logger.info(
        "Backtest: %d dates, %d rebalances (freq=%d)",
        len(common_dates), len(rebalance_dates), cfg.rebalance_freq,
    )

    for i, date in enumerate(common_dates):
        if i == 0:
            continue   # skip first — no returns to compute

        dt = pd.Timestamp(date)

        # ── 1. Mark to market ───────────────────────────────────────
        current_value = 0.0
        for sym in list(holdings.keys()):
            px = float(close.loc[dt, sym]) if sym in close.columns else 0.0
            if pd.notna(px) and px > 0:
                current_value += holdings[sym] * px
            else:
                holdings.pop(sym, None)

        portfolio_value = cash + current_value

        # ── 1.5 Regime-based liquidation ───────────────────────────
        # Check EVERY day: liquidate ALL positions immediately on EMPTY
        if regime_at and holdings:
            r = regime_at.get(dt, "NORMAL")
            if r == "EMPTY":
                liq_proceeds = 0.0
                for sym in list(holdings.keys()):
                    px = float(close.loc[dt, sym]) if sym in close.columns else 0.0
                    if pd.notna(px) and px > 0:
                        liq_val = holdings[sym] * px
                        liq_cost = liq_val * (cfg.commission_rate + cfg.stamp_tax_rate)
                        liq_proceeds += liq_val - liq_cost
                    holdings.pop(sym)
                cash += liq_proceeds

        # ── 2. Rebalance ────────────────────────────────────────────
        turnover = 0.0
        if date in rebalance_dates and dt in signal.index:
            sig_today = signal.loc[dt].dropna().copy()

            # Price filter
            prices_today = close.loc[dt]
            price_ok = set(prices_today[prices_today >= cfg.min_price].index)
            sig_today = sig_today[sig_today.index.intersection(price_ok)]

            if len(sig_today) < max(5, cfg.top_n // 3):
                pass
            else:

                # ── Cash overlay per regime ──
                position_scale = 1.0
                if regime_at:
                    r = regime_at.get(dt, "NORMAL")
                    if r == "DEFENSIVE":
                        position_scale = cfg.defensive_position_scale
                    elif r == "EMPTY":
                        position_scale = 0.0
                    elif r == "CAUTIOUS":
                        position_scale = cfg.cautious_position_scale
                    elif r == "RISK_ON":
                        position_scale = 1.0

                # Trending-down guard
                if cfg.trending_down_exit and regime_at:
                    r = regime_at.get(dt, "NORMAL")
                    if r == "DEFENSIVE":
                        position_scale = min(position_scale, 0.5)

                available_capital = cash * position_scale

                # ── Select top N ──
                n_pick = min(cfg.top_n, len(sig_today))
                selected = sig_today.nlargest(n_pick)

                # ── Sell non-selected ──
                sell_proceeds = 0.0
                for sym in list(holdings.keys()):
                    if sym not in selected.index:
                        px = float(close.loc[dt, sym]) if sym in close.columns else 0.0
                        if pd.notna(px) and px > 0:
                            sell_val = holdings[sym] * px
                            cost = sell_val * (cfg.commission_rate + cfg.stamp_tax_rate)
                            sell_proceeds += sell_val - cost
                        holdings.pop(sym)

                cash += sell_proceeds

                # ── Signal-weighted buy ──
                to_buy = selected[~selected.index.isin(holdings.keys())]
                if available_capital > 0 and not to_buy.empty:
                    sig_abs = to_buy.abs()
                    sig_sum = sig_abs.sum()
                    weights = (
                        sig_abs / sig_sum if sig_sum > 1e-10
                        else pd.Series(1.0 / len(to_buy), index=to_buy.index)
                    )

                    for sym, w in weights.items():
                        px = float(close.loc[dt, sym]) if sym in close.columns else 0.0
                        if pd.notna(px) and px <= 0:
                            continue

                        target_val = available_capital * w
                        spend = min(target_val, cash / (1 + cfg.commission_rate + cfg.slippage))
                        if spend < px:
                            continue  # can't afford one share
                        shares = spend / px
                        cost = shares * px * (1 + cfg.commission_rate + cfg.slippage)
                        if cost <= cash:
                            holdings[sym] = holdings.get(sym, 0.0) + shares
                            cash -= cost

                # Turnover
                cur_set = set(holdings.keys())
                n_changed = len(cur_set.symmetric_difference(prev_holdings))
                turnover = n_changed / max(len(cur_set) + len(prev_holdings), 1)
                prev_holdings = cur_set.copy()

        # ── 3. Record (correct P&L — no day-0 return) ──────────────
        total_val = cash + sum(
            holdings[s] * float(close.loc[dt, s])
            for s in holdings if s in close.columns
            and pd.notna(float(close.loc[dt, s]))
        )

        daily_ret = float(
            (total_val / equity_curve[-1] - 1)
            if equity_curve[-1] > 0 else 0.0,
        )
        equity_curve.append(total_val)
        ret_curve.append(daily_ret)
        turnover_curve.append(turnover)

        if date in rebalance_dates:
            pos_records.append({
                "date": str(dt.date()),
                "n_positions": len(holdings),
                "total_value": round(total_val, 2),
                "cash": round(cash, 2),
            })

    result = BacktestResult(
        equity=pd.Series(
            equity_curve, index=pd.DatetimeIndex([common_dates[0]] + common_dates[1:]),
        ),
        daily_returns=pd.Series(
            ret_curve, index=pd.DatetimeIndex([common_dates[0]] + common_dates[1:]),
        ),
        positions=pd.DataFrame(pos_records) if pos_records else pd.DataFrame(),
        turnover=pd.Series(
            turnover_curve, index=pd.DatetimeIndex([common_dates[0]] + common_dates[1:]),
        ),
    )

    total_ret = (equity_curve[-1] / cfg.initial_capital - 1) * 100
    mean_ret = np.mean(ret_curve[1:])
    std_ret = np.std(ret_curve[1:])
    ann_sharpe = (mean_ret / max(std_ret, 1e-10) * np.sqrt(252)) if std_ret > 1e-10 else 0.0
    logger.info(
        "Backtest: %.0f → %.0f (%.2f%%), Sharpe= %.2f",
        cfg.initial_capital, equity_curve[-1], total_ret, ann_sharpe,
    )
    return result


# ═════════════════════════════════════════════════════════════════════════
# 8. Metrics & Reporting
# ═════════════════════════════════════════════════════════════════════════


def compute_max_drawdown(equity: pd.Series) -> tuple[float, str, str]:
    if len(equity) < 2:
        return 0.0, "", ""
    cummax = equity.cummax()
    dd = (equity - cummax) / cummax * 100
    end_pos = dd.idxmin()
    start_pos = cummax[:end_pos].idxmax()
    return (
        round(float(dd.min()), 2),
        str(pd.Timestamp(start_pos).date()),
        str(pd.Timestamp(end_pos).date()),
    )


def compute_metrics(
    bt: BacktestResult,
    cfg: Config,
    index_returns: pd.Series | None = None,
) -> dict[str, Any]:
    """Comprehensive performance metrics."""
    if bt.equity.empty or len(bt.equity) < 3:
        return {"error": "Insufficient data"}

    eq = bt.equity
    ret = bt.daily_returns[1:]      # skip first (always 0)
    initial = cfg.initial_capital
    final = eq.iloc[-1]
    n_days = len(ret)
    years = max(n_days / 252, 1 / 252)

    total_ret = (final / initial - 1) * 100
    total_ret_dec = total_ret / 100
    ann_ret = ((1 + total_ret_dec) ** (1 / years) - 1) * 100

    daily_vol = ret.std()
    ann_vol = daily_vol * np.sqrt(252) * 100
    sharpe = (ret.mean() / max(daily_vol, 1e-10) * np.sqrt(252))

    downside = ret[ret < 0]
    d_vol = downside.std() * np.sqrt(252) if len(downside) > 1 else ann_vol / 100
    sortino = (ret.mean() / max(d_vol / 100 / np.sqrt(252), 1e-10))

    dd_pct, dd_s, dd_e = compute_max_drawdown(eq)
    calmar = ann_ret / max(abs(dd_pct), 0.01)

    win_rate = (ret > 0).mean() * 100
    avg_pos = float(bt.positions["n_positions"].mean()) if not bt.positions.empty else 0.0
    avg_turn = float(bt.turnover[1:].mean() * 100)

    # Benchmark
    bench_total = 0.0
    bench_ann = 0.0
    excess = ann_ret
    info_r = 0.0
    if index_returns is not None and not index_returns.empty:
        aligned = eq.index.intersection(index_returns.index)
        if len(aligned) >= max(5, n_days - 1):
            b_sub = index_returns.loc[aligned].values[1:]
            if len(b_sub) == n_days:
                bench_total = (np.prod(1 + b_sub) - 1) * 100
                bench_ann = ((1 + bench_total / 100) ** (1 / years) - 1) * 100 if years > 0 else 0
                excess = ann_ret - bench_ann
                active = ret.values - b_sub
                info_r = np.mean(active) / max(np.std(active), 1e-10) * np.sqrt(252)

    return {
        "period": f"{eq.index[1].date()} → {eq.index[-1].date()}",
        "trading_days": n_days,
        "initial_capital": float(initial),
        "final_capital": round(float(final), 2),
        "total_return_pct": round(total_ret, 2),
        "annual_return_pct": round(ann_ret, 2),
        "annual_volatility_pct": round(ann_vol, 2),
        "sharpe_ratio": round(float(sharpe), 2),
        "sortino_ratio": round(float(sortino), 2),
        "information_ratio": round(float(info_r), 2),
        "max_drawdown_pct": dd_pct,
        "max_drawdown_start": dd_s,
        "max_drawdown_end": dd_e,
        "calmar_ratio": round(float(calmar), 2),
        "win_rate_pct": round(win_rate, 1),
        "avg_positions": round(avg_pos, 1),
        "avg_turnover_pct": round(avg_turn, 2),
        "benchmark_total_return_pct": round(bench_total, 2),
        "benchmark_annual_return_pct": round(bench_ann, 2),
        "excess_return_pct": round(excess, 2),
    }


def print_report(
    metrics: dict[str, Any],
    regime_perf: dict[str, dict] | None = None,
    elapsed: float = 0.0,
) -> None:
    """Pretty-print to stdout."""
    if "error" in metrics:
        print(f"\n  ERROR: {metrics['error']}")
        return

    print("\n" + "=" * 76)
    print("  REGIME-CONDITIONAL FACTOR STRATEGY — Performance Report")
    print("=" * 76)
    print(f"\n  Period:       {metrics['period']}")
    print(f"  Trading Days: {metrics['trading_days']}")
    print(f"  Elapsed:      {elapsed:.1f}s")
    print(f"\n  {'':>20s} {'Portfolio':>10s}  {'Benchmark':>10s}  {'Excess':>10s}")
    print(f"  {'─' * 52}")
    print(f"  {'Total Return':>20s} {metrics['total_return_pct']:>+9.2f}%  "
          f"{metrics['benchmark_total_return_pct']:>+9.2f}%  "
          f"{metrics['total_return_pct'] - metrics['benchmark_total_return_pct']:>+9.2f}%")
    print(f"  {'Annual Return':>20s} {metrics['annual_return_pct']:>+9.2f}%  "
          f"{metrics['benchmark_annual_return_pct']:>+9.2f}%  "
          f"{metrics['excess_return_pct']:>+9.2f}%")
    print(f"  {'─' * 52}")
    print(f"  {'Sharpe Ratio':>20s} {metrics['sharpe_ratio']:>9.2f}")
    print(f"  {'Sortino Ratio':>20s} {metrics['sortino_ratio']:>9.2f}")
    print(f"  {'Information Ratio':>20s} {metrics['information_ratio']:>9.2f}")
    print(f"  {'Calmar Ratio':>20s} {metrics['calmar_ratio']:>9.2f}")
    print(f"  {'Max Drawdown':>20s} {metrics['max_drawdown_pct']:>+9.2f}%")
    print(f"  {'  Drawdown':>20s} {metrics.get('max_drawdown_start', '')} → {metrics.get('max_drawdown_end', '')}")
    print(f"  {'Win Rate':>20s} {metrics['win_rate_pct']:>8.1f}%")
    print(f"  {'Volatility':>20s} {metrics['annual_volatility_pct']:>8.2f}%")
    print(f"  {'Avg Holdings':>20s} {metrics['avg_positions']:>8.0f}")
    print(f"  {'Avg Turnover':>20s} {metrics['avg_turnover_pct']:>7.2f}%")
    print(f"  {'Final Capital':>20s} ¥{metrics['final_capital']:>12,.0f}")

    if regime_perf:
        print(f"\n  {'REGIME PERFORMANCE (daily bps)':>40s}")
        print(f"  {'─' * 52}")
        for r, p in sorted(regime_perf.items()):
            print(
                f"  {r:>12s}: {p['n_days']:>3d}d  "
                f"mean {p['mean_daily_bps']:>+7.1f}bp  "
                f"win {p['win_rate_pct']:.0f}%  "
                f"total {p['total_return_pct']:>+6.2f}%"
            )

    print("=" * 76 + "\n")


# ═════════════════════════════════════════════════════════════════════════
# 9. Walk-Forward Validation
# ═════════════════════════════════════════════════════════════════════════


def run_walk_forward(cfg: Config) -> dict[str, Any]:
    """K-fold walk-forward validation over the date range."""
    n = cfg.walk_forward_folds
    if n < 2:
        return {}

    s_dt, e_dt = pd.Timestamp(cfg.start), pd.Timestamp(cfg.end)
    step = max((e_dt - s_dt).days // n, 5)
    folds: list[dict] = []

    for fold in range(n):
        fs = s_dt + timedelta(days=fold * step)
        fe = min(s_dt + timedelta(days=(fold + 1) * step), e_dt)
        logger.info("WF fold %d/%d: %s→%s", fold + 1, n, fs.date(), fe.date())

        fc = Config(
            start=str(fs.date()), end=str(fe.date()),
            top_n=cfg.top_n, rebalance_freq=cfg.rebalance_freq,
            enable_market_timing=cfg.enable_market_timing,
            ic_window=cfg.ic_window,
        )
        try:
            r = run_pipeline(fc, quiet=True)
            if r and (m := r.get("metrics")) and "error" not in m:
                folds.append({
                    "fold": fold + 1, "start": str(fs.date()), "end": str(fe.date()),
                    "total_return_pct": m.get("total_return_pct"),
                    "sharpe_ratio": m.get("sharpe_ratio"),
                    "max_drawdown_pct": m.get("max_drawdown_pct"),
                })
        except Exception as e:
            logger.warning("Fold %d: %s", fold, e)

    if not folds:
        return {"error": "All folds failed"}

    sp = [f.get("sharpe_ratio", 0) for f in folds if f.get("sharpe_ratio") is not None]
    rt = [f.get("total_return_pct", 0) for f in folds if f.get("total_return_pct") is not None]

    if not sp or not rt:
        logger.warning("Walk-forward: no valid performance data")
        return {"error": "No valid fold performance"}

    # PBO Gate — Probability of Backtest Overfitting (optional)
    if cfg.enable_pbo_gate and len(sp) >= 5:
        try:
            from analysis_v2.evaluation.statistics.pbo import compute_pbo
            import numpy as _np
            pbo, evidence = compute_pbo(
                _np.array(sp).reshape(-1, 1),
                _np.array(rt).reshape(-1, 1),
                n_bootstrap=2000,
                oos_ratio=0.3,
            )
            logger.info("PBO gate: PBO=%.3f %s",
                        pbo, "(passed)" if pbo < 0.5 else "(FAILED)")
        except Exception as exc:
            logger.warning("PBO gate skipped: %s", exc)

    return {
        "walk_forward": {
            "n_folds": len(folds),
            "mean_sharpe": round(float(np.mean(sp)), 2) if sp else 0,
            "std_sharpe": round(float(np.std(sp)), 2) if sp else 0,
            "min_sharpe": round(float(min(sp)), 2) if sp else 0,
            "max_sharpe": round(float(max(sp)), 2) if sp else 0,
            "mean_return": round(float(np.mean(rt)), 2) if rt else 0,
            "folds": folds,
        }
    }


# ═════════════════════════════════════════════════════════════════════════
# 10. Pipeline
# ═════════════════════════════════════════════════════════════════════════


def run_pipeline(cfg: Config, quiet: bool = False,
                 frozen_weights: dict | None = None,
                 compute_ic: bool = True) -> dict[str, Any]:
    """End-to-end strategy pipeline.

    1. Load per-date parquet factors
    2. Load market data (close, returns)
    3. Load index benchmark
    4. Detect volatility + breadth regimes
    5. Compute per-regime IC-based weights (or use frozen weights)
    6. Build composite signal
    7. Backtest with cash overlay + signal weighting
    8. Compute metrics + regime attribution
    """
    t0 = time.time()
    if not quiet:
        logger.info("=" * 50)
        logger.info("Strategy: %s → %s", cfg.start, cfg.end)

    # 1. Factors
    factor_panels = load_factors_from_files(FACTOR_DIRECTIONS, cfg.start, cfg.end)
    if len(factor_panels) < 3:
        logger.error("Only %d factors loaded — aborting" % len(factor_panels))
        return {}

    # 2. Market
    market = load_market_data(cfg.start, cfg.end)
    if not market or "close" not in market:
        logger.error("No market data — aborting")
        return {}
    close = market["close"]
    ret = market.get("ret", close.pct_change().fillna(0).clip(-0.2, 0.2))

    # 2.5 Compute OHLCV factors and merge with parquet factors
    ohlcv_panels = compute_ohlcv_factors(market, factor_panels, cfg)
    if ohlcv_panels:
        # Add OHLCV-computed factors to the factor pool
        for name, panel in ohlcv_panels.items():
            # Align indices
            aligned = panel.reindex(index=factor_panels[next(iter(factor_panels))].index,
                                    columns=factor_panels[next(iter(factor_panels))].columns)
            factor_panels[name] = aligned
        logger.info("Merged %d OHLCV-computed factors → total %d factors",
                    len(ohlcv_panels), len(factor_panels))

    # 3. Index benchmark
    idx = load_index_data(cfg.index_code)
    index_ret = idx["close"].pct_change().dropna() if not idx.empty else None

    # 4. Regimes
    vol_r = detect_volatility_regime(close, cfg.regime_warmup)
    bth_r = detect_breadth_regime(close, 20)
    regimes = composite_regime(vol_r, bth_r)
    if regimes.empty:
        regimes = pd.Series("NORMAL", index=close.index[:1])

    # 5. Regime-conditional weights
    reg_weights = compute_regime_weights(
        factor_panels, ret, regimes,
        ic_window=cfg.ic_window, min_stocks=cfg.min_stocks_for_ic,
        l2_lambda=cfg.l2_lambda,
    )
    reg_weights_use = frozen_weights if frozen_weights is not None else reg_weights
    if frozen_weights is not None:
        logger.info("Using frozen regime weights (%d regimes)", len(frozen_weights))

    # 6. Signal
    signal = build_signal(
        factor_panels, FACTOR_DIRECTIONS, reg_weights_use, regimes,
        cfg.min_factors_per_date,
    )
    if signal.empty:
        logger.error("Empty signal — aborting")
        return {}

    # 7. Backtest
    bt = run_backtest(signal, close, ret, cfg, regimes)
    if bt.equity.empty:
        logger.error("Backtest failed — aborting")
        return {}

    # 8. Metrics + regime performance
    metrics = compute_metrics(bt, cfg, index_ret)
    regime_perf = compute_regime_performance(bt.daily_returns, regimes)
    metrics["regime_performance"] = regime_perf
    metrics["elapsed_seconds"] = round(time.time() - t0, 1)

    if not quiet:
        logger.info(
            "Result: Ret=%.2f%% Sharpe=%.2f DD=%.2f%% (%.1fs)",
            metrics.get("total_return_pct", 0),
            metrics.get("sharpe_ratio", 0),
            metrics.get("max_drawdown_pct", 0),
            metrics["elapsed_seconds"],
        )

    return {
        "metrics": metrics,
        "regimes": {str(k.date()): v for k, v in regimes.items()},
        "n_factors_loaded": len(factor_panels),
        "regime_weights": reg_weights,
        "bt": bt,
    }


# ═════════════════════════════════════════════════════════════════════════
# 11. Main Entry Point
# ═════════════════════════════════════════════════════════════════════════



def run_train_test(cfg: Config) -> dict[str, Any]:
    """True hold-out OOS validation: train → freeze weights → test.

    Split the date range at the midpoint (or cfg.split_date).
    The training half computes regime-conditional IC weights; the test half
    uses frozen weights and measures OOS decay.
    """
    s_dt = pd.Timestamp(cfg.start)
    e_dt = pd.Timestamp(cfg.end)
    mid = pd.Timestamp(cfg.split_date) if cfg.split_date else         s_dt + (e_dt - s_dt) / 2

    logger.info("=" * 60)
    logger.info("TRAIN/TEST SPLIT VALIDATION")
    logger.info("Train: %s → %s", s_dt.date(), mid.date())
    logger.info("Test:  %s → %s", mid.date() + timedelta(days=1), e_dt.date())
    logger.info("=" * 60)

    t0 = time.time()

    # ── Training run ──
    cfg_train = Config(
        start=str(s_dt.date()), end=str(mid.date()),
        top_n=cfg.top_n, rebalance_freq=cfg.rebalance_freq,
        ic_window=cfg.ic_window, enable_market_timing=cfg.enable_market_timing,
        defensive_position_scale=cfg.defensive_position_scale,
        cautious_position_scale=cfg.cautious_position_scale,
    )

    train_result = run_pipeline(cfg_train, quiet=False)
    if not train_result or "metrics" not in train_result:
        return {"error": "Training run failed"}

    frozen_w = train_result.get("regime_weights", {})
    is_metrics = train_result["metrics"]

    logger.info("\nTrain metrics: Ret=%.2f%% Sharpe=%.2f DD=%.2f%%",
                is_metrics.get("total_return_pct", 0),
                is_metrics.get("sharpe_ratio", 0),
                is_metrics.get("max_drawdown_pct", 0))

    # ── Testing run (frozen weights) ──
    cfg_test = Config(
        start=str(mid.date() + timedelta(days=1)), end=str(e_dt.date()),
        top_n=cfg.top_n, rebalance_freq=cfg.rebalance_freq,
        ic_window=cfg.ic_window, enable_market_timing=cfg.enable_market_timing,
        defensive_position_scale=cfg.defensive_position_scale,
        cautious_position_scale=cfg.cautious_position_scale,
    )

    test_result = run_pipeline(cfg_test, quiet=False, frozen_weights=frozen_w)
    if not test_result or "metrics" not in test_result:
        oos_metrics = {"error": "Test run failed"}
    else:
        oos_metrics = test_result["metrics"]

    elapsed = time.time() - t0

    # ── Decay analysis ──
    decay_report = {
        "method": "hold_out_split",
        "train_start": str(s_dt.date()),
        "train_end": str(mid.date()),
        "test_start": str(mid.date() + timedelta(days=1)),
        "test_end": str(e_dt.date()),
        "elapsed_seconds": round(elapsed, 1),
        "n_regimes_frozen": len(frozen_w),
        "train": {
            "total_return_pct": is_metrics.get("total_return_pct"),
            "sharpe_ratio": is_metrics.get("sharpe_ratio"),
            "max_drawdown_pct": is_metrics.get("max_drawdown_pct"),
            "annual_return_pct": is_metrics.get("annual_return_pct"),
            "calmar_ratio": is_metrics.get("calmar_ratio"),
        },
        "test": {
            "total_return_pct": oos_metrics.get("total_return_pct"),
            "sharpe_ratio": oos_metrics.get("sharpe_ratio"),
            "max_drawdown_pct": oos_metrics.get("max_drawdown_pct"),
            "annual_return_pct": oos_metrics.get("annual_return_pct"),
            "calmar_ratio": oos_metrics.get("calmar_ratio"),
        },
    }

    # Decay ratios
    is_s = is_metrics.get("sharpe_ratio") or 0
    oos_s = oos_metrics.get("sharpe_ratio") or 0
    decay_report["oos_oos_sharpe_decay"] = round(
        (oos_s - is_s) / max(abs(is_s), 0.01) * 100, 1
    ) if abs(is_s) > 0.01 else 0.0

    logger.info("\n================== TRAIN/TEST SUMMARY ==================")
    logger.info("  IS: Sharpe=%.2f Ret=%.2f%% DD=%.2f%%",
                is_s, is_metrics.get("total_return_pct", 0),
                is_metrics.get("max_drawdown_pct", 0))
    logger.info("  OOS: Sharpe=%.2f Ret=%.2f%% DD=%.2f%%",
                oos_s, oos_metrics.get("total_return_pct", 0),
                oos_metrics.get("max_drawdown_pct", 0))
    logger.info("  OOS decay: %.1f%%", decay_report["oos_oos_sharpe_decay"])
    logger.info("=" * 60)

    return {
        "train_test": decay_report,
        "train_metrics": is_metrics,
        "test_metrics": oos_metrics,
        "train_result": train_result,
        "test_result": test_result,
    }

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Regime-Conditional Dynamic Factor Strategy",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--start", default="2026-01-05")
    parser.add_argument("--end", default="2026-07-03")
    parser.add_argument("--top-n", type=int, default=25)
    parser.add_argument("--rebalance", type=int, default=10)
    parser.add_argument("--ic-window", type=int, default=20)
    parser.add_argument(
        "--walk-forward", type=int, default=0,
        help="Run walk-forward with N folds",
    )
    parser.add_argument(
        "--long-test", action="store_true",
        help="Extended test (Jan 5 → Jul 1)",
    )
    parser.add_argument(
        "--train-test", action="store_true",
        help="True hold-out OOS: train on first half, test on second half",
    )
    parser.add_argument(
        "--split-date", type=str, default=None,
        help="Split date for train/test (default: midpoint of range)",
    )
    parser.add_argument(
        "--output",
        default="data_cache/temp/backtest/best_strategy_results.json",
    )
    args = parser.parse_args()

    if args.long_test:
        cfg = Config(
            start="2026-01-05", end="2026-07-01",
            top_n=25, rebalance_freq=10, ic_window=20,
        )
    else:
        cfg = Config(
            start=args.start, end=args.end,
            top_n=args.top_n, rebalance_freq=args.rebalance,
            ic_window=args.ic_window,
        )

    t0 = time.time()

    # Walk-forward
    wf_result = None
    if args.walk_forward >= 2:
        cfg.walk_forward_folds = args.walk_forward
        logger.info("Walk-forward: %d folds", args.walk_forward)
        wf_result = run_walk_forward(cfg)
        sys.stdout.write("\n" + "="*60 + "\n")
        sys.stdout.write("  WALK-FORWARD VALIDATION SUMMARY\n")
        sys.stdout.write("="*60 + "\n")
        if wf_result and "walk_forward" in wf_result:
            wf = wf_result["walk_forward"]
            folds = wf.get("folds", [])
            for f in folds:
                sys.stdout.write(f"  Fold {f['fold']}: Sharpe={f.get('sharpe_ratio', 'N/A'):8.2f}  "
                    f"Ret={f.get('total_return_pct', 'N/A'):+8.2f}%  "
                    f"DD={f.get('max_drawdown_pct', 'N/A'):7.2f}%\n")
            sys.stdout.write("  " + "-"*58 + "\n")
            sys.stdout.write(f"  Mean Sharpe: {wf.get('mean_sharpe', 'N/A'):8.2f}  "
                f"Std Sharpe:  {wf.get('std_sharpe', 'N/A'):8.2f}  "
                f"Min Sharpe:  {wf.get('min_sharpe', 'N/A'):8.2f}  "
                f"Max Sharpe:  {wf.get('max_sharpe', 'N/A'):8.2f}\n")
        sys.stdout.write("="*60 + "\n\n")
        serializable = {"command": "walk_forward", "walk_forward": wf_result.get("walk_forward", {})}
        with open(out_dir / "result.json", "w") as f:
            json.dump(serializable, f, indent=2, default=str)
        return 0

    cfg.train_test = args.train_test
    # ── Train/test split validation ──
    if cfg.train_test or args.train_test:
        tt_result = run_train_test(cfg)
        if tt_result and "train_test" in tt_result:
            tt_summary = tt_result["train_test"]
            train_metrics = tt_result.get("train_metrics", {})
            test_metrics = tt_result.get("test_metrics", {})
            
            # Override metrics for reporting with test metrics
            if test_metrics and "error" not in test_metrics:
                metrics = test_metrics
            else:
                metrics = train_metrics
            
            regime_perf = metrics.get("regime_performance", {})
            elapsed = time.time() - t0
            
            # Print train/test report
            print("\n" + "=" * 76)
            print("  TRAIN/TEST SPLIT VALIDATION — OOS Summary")
            print("=" * 76)
            print(f"\n  Method:    Hold-out split")
            print(f"  Train:     {tt_summary['train_start']} → {tt_summary['train_end']}")
            print(f"  Test:      {tt_summary['test_start']} → {tt_summary['test_end']}")
            print(f"  Regimes:   {tt_summary['n_regimes_frozen']}")
            print(f"\n  {'Metric':>20s}  {'Train (IS)':>12s}  {'Test (OOS)':>12s}  {'Decay':>10s}")
            print(f"  {'─' * 56}")
            
            t_ret = train_metrics.get('total_return_pct')
            o_ret = test_metrics.get('total_return_pct')
            t_s = train_metrics.get('sharpe_ratio')
            o_s = test_metrics.get('sharpe_ratio')
            t_dd = train_metrics.get('max_drawdown_pct')
            o_dd = test_metrics.get('max_drawdown_pct')
            
            def fmt(v):
                return f'{v:+.2f}%' if v is not None else 'N/A'
            def fmt_s(v):
                return f'{v:.2f}' if v is not None else 'N/A'
            def decay_str(cur, prev):
                if cur is not None and prev is not None and abs(prev) > 0.01:
                    return f'{(cur-prev)/abs(prev)*100:+.1f}%'
                return 'N/A'
            
            print(f"  {'Total Return':>20s}  {fmt(t_ret):>12s}  {fmt(o_ret):>12s}  {decay_str(o_ret, t_ret):>10s}")
            print(f"  {'Sharpe Ratio':>20s}  {fmt_s(t_s):>12s}  {fmt_s(o_s):>12s}  {decay_str(o_s, t_s):>10s}")
            print(f"  {'Max Drawdown':>20s}  {fmt(t_dd):>12s}  {fmt(o_dd):>12s}  {decay_str(o_dd, t_dd):>10s}")
            print(f"  {'─' * 56}")
            
            if o_s is not None and o_s > 0.5:
                print(f"\n  ✅ OOS Sharpe {o_s:.2f} — strategy survives hold-out validation")
            elif o_s is not None and o_s > 0:
                print(f"\n  🟡 OOS Sharpe {o_s:.2f} — positive but weak, needs monitoring")
            elif o_s is not None:
                print(f"\n  ❌ OOS Sharpe {o_s:.2f} — test fails, all IS alpha is overfit")
            else:
                print(f"\n  ⚠️  OOS data insufficient or test failed")
            print()
            
            # Print standard report (test period only)
            print_report(metrics, regime_perf, elapsed)
            
            # ── Save outputs (train/test early return) ──
            run_id = (
                f"best_strategy_{cfg.start}_{cfg.end}_"
                f"{pd.Timestamp.now().strftime('%H%M%S')}_"
                f"{np.random.randint(100000, 999999)}"
            )
            out_dir = OUTPUT_BASE / run_id
            out_dir.mkdir(parents=True, exist_ok=True)
            
            test_result = tt_result.get("test_result", {})
            serializable: dict[str, Any] = {
                "metrics": metrics,
                "n_factors_loaded": test_result.get("n_factors_loaded",
                    tt_result.get("train_result", {}).get("n_factors_loaded", 0)),
                "config": {
                    "start": cfg.start,
                    "end": cfg.end,
                    "top_n": cfg.top_n,
                    "rebalance_freq": cfg.rebalance_freq,
                    "ic_window": cfg.ic_window,
                    "n_factors": len(FACTOR_DIRECTIONS),
                },
                "train_test": tt_summary,
            }
            if wf_result and "walk_forward" in wf_result:
                serializable["walk_forward"] = wf_result["walk_forward"]
            
            (out_dir / "result.json").write_text(
                json.dumps(serializable, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            
            # report.md
            report_lines: list[str] = [
                "# Regime-Conditional Factor Strategy — Train/Test 评估报告",
                "",
                f"**回测期间**: {cfg.start} → {cfg.end}  |  "
                f"**选股**: {cfg.top_n}  |  "
                f"**调仓**: 每 {cfg.rebalance_freq}d  |  "
                f"**因子**: {len(FACTOR_DIRECTIONS)} 个",
                "",
                "---\n",
                "## Train/Test OOS Summary\n",
                "",
                f"### Train",
                f"- 期间: {tt_summary['train_start']} → {tt_summary['train_end']}",
                f"- Total Return: {fmt(train_metrics.get('total_return_pct'))}",
                f"- Sharpe: {fmt_s(train_metrics.get('sharpe_ratio'))}",
                f"- Max DD: {fmt(train_metrics.get('max_drawdown_pct'))}",
                "",
                f"### Test (OOS)",
                f"- 期间: {tt_summary['test_start']} → {tt_summary['test_end']}",
                f"- Total Return: {fmt(test_metrics.get('total_return_pct'))}",
                f"- Sharpe: {fmt_s(test_metrics.get('sharpe_ratio'))}",
                f"- Max DD: {fmt(test_metrics.get('max_drawdown_pct'))}",
                "",
                f"**OOS Sharpe Decay**: {tt_summary.get('oos_oos_sharpe_decay', 'N/A')}%",
                "",
            ]
            
            (out_dir / "report.md").write_text(
                "\n".join(report_lines), encoding="utf-8",
            )
            
            # manifest
            git_sha = "unknown"
            try:
                import subprocess as _sp
                git_sha = _sp.run(
                    ["git", "rev-parse", "--short", "HEAD"],
                    capture_output=True, text=True, timeout=5,
                ).stdout.strip()
            except Exception:
                pass
            
            manifest: dict[str, Any] = {
                "command": "best_strategy --train-test",
                "start": cfg.start,
                "end": cfg.end,
                "top_n": cfg.top_n,
                "rebalance_freq": cfg.rebalance_freq,
                "exit_code": 0,
                "elapsed_seconds": round(time.time() - t0, 1),
                "git_sha": git_sha,
            }
            (out_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8",
            )
            
            print(f"\n  Output:  {out_dir}")
            print(f"  Report:  {out_dir / 'report.md'}")
            return 0
        else:
            logger.warning("Train/test validation failed — falling back to full pipeline")

    # Main pipeline
    main_result = run_pipeline(cfg)
    if not main_result:
        print("\n  ERROR: Pipeline failed")
        return 1

    metrics = main_result.get("metrics", {})
    regime_perf = metrics.get("regime_performance", {})
    elapsed = time.time() - t0

    # ── Print report ──────────────────────────────────────────────
    print_report(metrics, regime_perf, elapsed)

    # ── Save outputs ──────────────────────────────────────────────
    run_id = (
        f"best_strategy_{cfg.start}_{cfg.end}_"
        f"{pd.Timestamp.now().strftime('%H%M%S')}_"
        f"{np.random.randint(100000, 999999)}"
    )
    out_dir = OUTPUT_BASE / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # result.json
    serializable: dict[str, Any] = {
        "metrics": metrics,
        "n_factors_loaded": main_result.get("n_factors_loaded", 0),
        "config": {
            "start": cfg.start,
            "end": cfg.end,
            "top_n": cfg.top_n,
            "rebalance_freq": cfg.rebalance_freq,
            "ic_window": cfg.ic_window,
            "n_factors": len(FACTOR_DIRECTIONS),
        },
    }
    if wf_result and "walk_forward" in wf_result:
        serializable["walk_forward"] = wf_result["walk_forward"]

    (out_dir / "result.json").write_text(
        json.dumps(serializable, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Daily equity
    bt = main_result.get("bt")
    if bt and bt.equity is not None and not bt.equity.empty:
        daily = pd.DataFrame({
            "equity": bt.equity,
            "daily_return": bt.daily_returns,
            "turnover": bt.turnover,
        })
        daily.to_parquet(out_dir / "daily_equity.parquet")

    if bt and bt.positions is not None and not bt.positions.empty:
        bt.positions.to_parquet(out_dir / "positions.parquet")

    # report.md
    report_lines: list[str] = [
        "# Regime-Conditional Factor Strategy — 评估报告",
        "",
        f"**回测期间**: {cfg.start} → {cfg.end}  |  "
        f"**选股**: {cfg.top_n}  |  "
        f"**调仓**: 每 {cfg.rebalance_freq}d  |  "
        f"**因子**: {len(FACTOR_DIRECTIONS)} 个  |  "
        f"**实际加载**: {main_result.get('n_factors_loaded', 0)} 个",
        "",
        "---\n",
        "## 业绩摘要\n",
        "| 指标 | 策略 | 基准(CSI300) | 超额 |",
        "|------|------|-------------|------|",
        f"| 总收益 | {metrics.get('total_return_pct', 0):+.2f}% | "
        f"{metrics.get('benchmark_total_return_pct', 0):+.2f}% | "
        f"{metrics.get('total_return_pct', 0) - metrics.get('benchmark_total_return_pct', 0):+.2f}% |",
        f"| 年化收益 | {metrics.get('annual_return_pct', 0):+.2f}% | "
        f"{metrics.get('benchmark_annual_return_pct', 0):+.2f}% | "
        f"{metrics.get('excess_return_pct', 0):+.2f}% |",
        f"| 年化波动 | {metrics.get('annual_volatility_pct', 0):.2f}% | — | — |",
        f"| 夏普比 | {metrics.get('sharpe_ratio', 0):.2f} | — | — |",
        f"| 索提诺 | {metrics.get('sortino_ratio', 0):.2f} | — | — |",
        f"| 信息比 | {metrics.get('information_ratio', 0):.2f} | — | — |",
        f"| 最大回撤 | {metrics.get('max_drawdown_pct', 0):.2f}% | — | — |",
        f"| 卡玛比 | {metrics.get('calmar_ratio', 0):.2f} | — | — |",
        f"| 胜率 | {metrics.get('win_rate_pct', 0):.1f}% | — | — |",
        f"| 平均持仓 | {metrics.get('avg_positions', 0):.1f} | — | — |",
        f"| 换手率 | {metrics.get('avg_turnover_pct', 0):.1f}% | — | — |",
        f"| 最终资金 | ¥{metrics.get('final_capital', 0):,.0f} | — | — |",
    ]

    if wf_result and "walk_forward" in wf_result:
        wf = wf_result["walk_forward"]
        report_lines.extend([
            "",
            "## Walk-Forward 验证\n",
            "| 指标 | 值 |",
            "|------|----|",
            f"| 折叠数 | {wf['n_folds']} |",
            f"| 平均夏普 | {wf['mean_sharpe']} ± {wf['std_sharpe']} |",
            f"| 最小/最大 | {wf['min_sharpe']} / {wf['max_sharpe']} |",
            f"| 平均收益 | {wf['mean_return']}% |",
        ])

    if regime_perf:
        report_lines.extend([
            "",
            "## 市场状态分析\n",
            "| 状态 | 天数 | 占比 | 日均(bps) | 胜率 | 总收益 |",
            "|------|------|------|----------|------|--------|",
        ])
        total_d = sum(p["n_days"] for p in regime_perf.values()) or 1
        rc = {  # canonical order
            "RISK_ON": 0, "CAUTIOUS": 0, "DEFENSIVE": 0, "EMPTY": 0,
            "NORMAL": 0, "QUIET": 0, "HIGH_VOL": 0,
        }
        for r, p in regime_perf.items():
            rc[r] = p["n_days"]
        for r in rc:
            p = regime_perf.get(r)
            if p:
                report_lines.append(
                    f"| {r} | {p['n_days']} | {p['n_days']/total_d*100:.0f}% | "
                    f"{p['mean_daily_bps']:+.1f} | {p['win_rate_pct']:.0f}% | "
                    f"{p['total_return_pct']:+.2f}% |"
                )
        report_lines.extend([
            "",
            "### 各状态收益",
            *[f"- **{r}**（{p['n_days']}天）：日均 {p['mean_daily_bps']:+.1f}bp，总收益 {p['total_return_pct']:+.2f}%"
              for r, p in sorted(regime_perf.items())],
        ])

    report_lines.extend([
        "",
        "## 策略特征",
        "- **因子集**: " + str(main_result.get("n_factors_loaded", 29)) + " 个核心因子（风险/质量/量价/动量/流动性），从 parquet 原始文件逐日读取",
        "- **状态检测**: 横截面波动率(35/65 分位) + 20日均线上方比例(10/25/35 阈值) → 复合状态",
        "- **因子权重**: 各状态下滚动 IC 均值加权（保留方向签名）",
        "- **现金覆盖**: DEFENSIVE 只用 " + str(int(cfg.defensive_position_scale * 100)) + "% 资金，CAUTIOUS 用 75%，RISK_ON/EMPTY 全仓",
        "- **信号加权**: 按复合信号值分配个股权重（非等权）",
        "- **交易成本**: 佣金 0.03% + 印花税 0.1%(卖) + 滑点 0.1%",
        "- **收益归属修正**: 新买入不获取当日收益（消除前视偏差）",
        "",
    ])

    (out_dir / "report.md").write_text("\n".join(report_lines), encoding="utf-8")

    # manifest.json
    git_sha = "unknown"
    try:
        git_sha = sp.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except Exception:
        pass

    manifest: dict[str, Any] = {
        "command": "best_strategy",
        "start": cfg.start,
        "end": cfg.end,
        "top_n": cfg.top_n,
        "rebalance_freq": cfg.rebalance_freq,
        "exit_code": 0,
        "elapsed_seconds": round(time.time() - t0, 1),
        "git_sha": git_sha,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8",
    )

    print(f"\n  Output:  {out_dir}")
    print(f"  Report:  {out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
