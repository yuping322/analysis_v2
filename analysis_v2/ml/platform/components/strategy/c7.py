"""C7 — Regime Adaptive Multi-Family Alpha (RAMA) Strategy Engine.

Implements the highest-priority direction from Analysis V2:
regime state-dependent factor selection with AlphaForge dynamic weights.

=== Architecture ===

Three-layer design:
  Layer 1 (daily):   Regime detection from CSI800 index data
  Layer 2 (rebalance): Factor weight adjustment via regime + trailing IC
  Layer 3 (rebalance): Composite score → Top-K stock selection

=== Regime Detection ===

Two-dimensional classification:
  - Volatility: CSI800 60d realized vol vs 5-yr percentile (HIGH_VOL / QUIET)
  - Trend: efficiency_ratio_20d (UP / DOWN / NORMAL)

Derived 4-state:
  - QUIET_UP:      low vol + trending up
  - QUIET_NORMAL:  low/normal vol + choppy/neutral trend
  - HIGH_VOL:      high volatility (any trend)
  - BEAR:          normal vol + trending down

=== Five Verified Alpha Families ===

  1. Low-Vol/Stability:    corr_c10_amt20 (price-volume stability)
  2. Quality:              dim_quality (quality composite)
  3. Value:                val_pb_amt_corr (value + volume stability)
  4. Momentum:             xa_qvix500_mom10_amt_corr (cross-asset momentum)
  5. Reversal/Sentiment:   baker_wurgler_sentiment (sentiment reversal)

Each family has 30+ years of academic history + cross-market validation.
Notes on factor files:
  - dim_quality is in factors_strategy_a.parquet
  - corr_c10_amt20, val_pb_amt_corr, xa_qvix500_mom10_amt_corr, llr_low_corr_amt are in factors_strategy_a_novel.parquet
  - c7_reversal is computed on-the-fly from close prices (not stored)

=== AlphaForge Dynamic Weighting ===

At each rebalance:
  1. Estimate trailing 60-day IC for each factor
  2. Blend 70% trailing IC + 30% regime prior → dynamic weights
  3. Apply softmax normalization

Research shows dynamic weights nearly double IC (2.43% → 4.40%).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.ml.platform.primitives.cross_sectional import build_composite, safe_rank

logger = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════════════
#  Alpha Family Definitions
# ═════════════════════════════════════════════════════════════════════════

# ── C7 v3 (original) ──────────────────────────────────────────────────

ALPHA_FAMILIES = {
    "low_vol": {
        "factor": "corr_c10_amt20",
        "description": "Low-vol/price-volume stability",
        "direction": 1,
    },
    "quality": {
        "factor": "dim_quality",
        "description": "Quality composite",
        "direction": 1,
    },
    "value": {
        "factor": "val_pb_amt_corr",
        "description": "Value + volume stability",
        "direction": 1,
    },
    "momentum": {
        "factor": "xa_qvix500_mom10_amt_corr",
        "description": "Cross-asset risk-adjusted momentum",
        "direction": 1,
    },
    "reversal": {
        "factor": "c7_reversal",
        "description": "Short-term reversal from close prices: -1 x 5d past return",
        "direction": -1,
    },
}

ALPHA_FAMILY_NAMES = list(ALPHA_FAMILIES.keys())
ALPHA_FACTORS = [v["factor"] for v in ALPHA_FAMILIES.values()]

# ── C7 v4 (redeemed): de-correlated + defensive factors ───────────────
# Fixes based on long-run validation (2018-2026):
#   Problem: 4/5 factors had ρ > 0.90 (corr_c10 / val_pb / mom10 / llr_low)
#   Fix: replace redundant cluster with orthogonal signals
#   Add: gs_rolling_volatility (pure low-vol), dividend_yield_ratio (defensive)

ALPHA_FAMILIES_V4 = {
    "momentum": {
        "factor": "xa_qvix500_mom10_amt_corr",
        "description": "Cross-asset risk-adjusted momentum",
        "direction": 1,
    },
    "quality": {
        "factor": "dim_quality",
        "description": "Quality composite (IC +2.78%, orthogonal to others)",
        "direction": 1,
    },
    "low_vol": {
        "factor": "gs_rolling_volatility",
        "description": "Pure low volatility (5,167 stocks, full coverage)",
        "direction": -1,
    },
    "defensive_value": {
        "factor": "dividend_yield_ratio",
        "description": "Dividend yield defensive value (3,821 stocks)",
        "direction": 1,
    },
    "reversal": {
        "factor": "c7_reversal",
        "description": "Short-term reversal from close prices: -1 x 5d past return",
        "direction": -1,
    },
}

ALPHA_FAMILY_NAMES_V4 = list(ALPHA_FAMILIES_V4.keys())
ALPHA_FACTORS_V4 = [v["factor"] for v in ALPHA_FAMILIES_V4.values()]

# ═════════════════════════════════════════════════════════════════════════
#  Per-Regime Weight Priors
# ═════════════════════════════════════════════════════════════════════════

# Based on Analysis V2: regime-conditioned factor pricing research.
REGIME_WEIGHT_PRIORS = {
    "QUIET_UP": {
        "momentum": 0.30,
        "value": 0.25,
        "low_vol": 0.20,
        "quality": 0.15,
        "reversal": 0.10,
    },
    "QUIET_NORMAL": {
        "low_vol": 0.20,
        "quality": 0.20,
        "value": 0.20,
        "momentum": 0.20,
        "reversal": 0.20,
    },
    "HIGH_VOL": {
        "quality": 0.30,
        "low_vol": 0.30,
        "value": 0.20,
        "reversal": 0.10,
        "momentum": 0.10,
    },
    "BEAR": {
        "quality": 0.35,
        "low_vol": 0.35,
        "reversal": 0.15,
        "value": 0.10,
        "momentum": 0.05,
    },
}

# ═════════════════════════════════════════════════════════════════════════
#  C7 v4 — 5-State + 5-Factor Weight Priors
# ═════════════════════════════════════════════════════════════════════════

# 5 states (HIGH_VOL split by direction):
#   QUIET_UP / QUIET_NORMAL / HIGH_VOL_BULL / HIGH_VOL_BEAR / BEAR

REGIME_WEIGHT_PRIORS_V4 = {
    "QUIET_UP": {
        "momentum": 0.35,
        "quality": 0.20,
        "low_vol": 0.10,
        "defensive_value": 0.15,
        "reversal": 0.20,
    },
    "QUIET_NORMAL": {
        "momentum": 0.20,
        "quality": 0.20,
        "low_vol": 0.20,
        "defensive_value": 0.20,
        "reversal": 0.20,
    },
    "HIGH_VOL_BULL": {
        "momentum": 0.25,
        "quality": 0.25,
        "low_vol": 0.20,
        "defensive_value": 0.15,
        "reversal": 0.15,
    },
    "HIGH_VOL_BEAR": {
        "momentum": 0.10,
        "quality": 0.25,
        "low_vol": 0.30,
        "defensive_value": 0.20,
        "reversal": 0.15,
    },
    "BEAR": {
        "momentum": 0.05,
        "quality": 0.25,
        "low_vol": 0.35,
        "defensive_value": 0.25,
        "reversal": 0.10,
    },
}


# ═════════════════════════════════════════════════════════════════════════
#  Regime Detection Engine
# ═════════════════════════════════════════════════════════════════════════


def compute_efficiency_ratio(close: pd.Series, window: int = 20) -> pd.Series:
    """Efficiency ratio = direction / path = |close - close.shift(n)| / sum(|ret|)."""
    direction = (close - close.shift(window)).abs()
    path = close.diff().abs().rolling(window).sum()
    return direction / path.replace(0, np.nan)


def detect_regime(
    index_close: pd.Series,
    vol_lookback: int = 60,
    vol_percentile_years: int = 5,
    er_window: int = 20,
    er_threshold: float = 0.5,
    high_vol_pct: float = 80.0,
) -> tuple[str, dict[str, Any]]:
    """Detect current market regime from benchmark index close prices.

    Two-dimensional classification:
      - Volatility axis: HIGH_VOL if 60d realized vol > 80th percentile of 5yr history
      - Trend axis: UP/NORMAL/DOWN based on efficiency ratio

    Args:
        index_close: Series of CSI800/CSI300 daily close prices.
        vol_lookback: Rolling window for volatility estimation.
        vol_percentile_years: Years of history for percentile calibration.
        er_window: Efficiency ratio calculation window.
        er_threshold: ER above this = trending, below = choppy.
        high_vol_pct: Percentile threshold for HIGH_VOL classification.

    Returns:
        (regime_label, regime_detail_dict)
    """
    if len(index_close) < max(vol_lookback, 60):
        logger.warning("Insufficient index history for regime detection")
        return "QUIET_NORMAL", {"state": "QUIET_NORMAL", "reason": "insufficient_data"}

    # Volatility axis
    log_ret = np.log(index_close / index_close.shift(1))
    rolling_vol = log_ret.rolling(vol_lookback).std()

    vol_ref = rolling_vol.iloc[-min(len(rolling_vol), vol_percentile_years * 252):]
    current_vol = rolling_vol.iloc[-1]
    vol_pct = (vol_ref < current_vol).mean() * 100 if len(vol_ref) > 0 else 50.0

    is_high_vol = vol_pct > high_vol_pct
    vol_label = "HIGH_VOL" if is_high_vol else "QUIET"

    # Trend axis
    er = compute_efficiency_ratio(index_close, er_window)
    current_er = er.iloc[-1] if not er.empty else 0.0

    if current_er > er_threshold:
        recent_ret = (index_close.iloc[-1] / index_close.iloc[-min(er_window, len(index_close))] - 1)
        trend_label = "UP" if recent_ret > 0 else "DOWN"
    else:
        trend_label = "NORMAL"
        recent_ret = 0.0

    # Composite regime
    if is_high_vol:
        regime = "HIGH_VOL"
    elif trend_label == "DOWN":
        regime = "BEAR"
    elif trend_label == "UP":
        regime = "QUIET_UP"
    else:
        regime = "QUIET_NORMAL"

    detail = {
        "state": regime,
        "vol_pct": float(vol_pct),
        "current_er": float(current_er),
        "recent_ret_20d": float(recent_ret),
        "description": _regime_description(regime),
    }
    return regime, detail


def detect_regime_v2(
    index_close: pd.Series,
    min_history: int = 60,
) -> tuple[str, dict[str, Any]]:
    """Fixed regime detection — addresses 3 critical flaws in v1:

    Flaw 1: BEAR recall ~3% (ER threshold 0.5 too high for slow declines).
      Fix: Add MA60 slope < -0.5%/20d → BEAR; lower ER threshold to 0.3.

    Flaw 2: HIGH_VOL doesn't distinguish direction (triggers defense in bull runs).
      Fix: Split into HIGH_VOL_BULL (trending up) vs HIGH_VOL_BEAR (trending down).

    Flaw 3: 20d ER is noisy for trend detection.
      Fix: Use MA60 slope as primary trend, ER as secondary confirmation.

    Args:
        index_close: CSI800/CSI300 daily close prices.
        min_history: Minimum data points needed.

    Returns:
        (regime_label, regime_detail_dict)
    """
    if len(index_close) < min_history:
        return "QUIET_NORMAL", {"state": "QUIET_NORMAL", "reason": "insufficient_data"}

    # ── Volatility axis ──────────────────────────────────────
    log_ret = np.log(index_close / index_close.shift(1))
    rolling_vol = log_ret.rolling(60).std()
    vol_ref = rolling_vol.dropna()
    if len(vol_ref) < 2:
        return "QUIET_NORMAL", {"state": "QUIET_NORMAL", "reason": "too_few_vol"}
    current_vol = vol_ref.iloc[-1]
    vol_pct = (vol_ref < current_vol).mean() * 100
    is_high_vol = vol_pct > 80.0

    # ── Trend axis (MA60 slope as primary) ───────────────────
    ma60 = index_close.rolling(60).mean()
    ma60_slope_20d = (ma60.iloc[-1] / ma60.iloc[-min(21, len(ma60))] - 1) * 100
    ma60_slope_60d = (ma60.iloc[-1] / ma60.iloc[-min(61, len(ma60))] - 1) * 100

    # ER as secondary confirmation (lowered threshold to 0.3)
    er = compute_efficiency_ratio(index_close, 20)
    current_er = float(er.iloc[-1]) if not er.empty else 0.0
    recent_ret_20d = float(index_close.iloc[-1] / index_close.iloc[-min(21, len(index_close))] - 1)

    # ── Composite logic ──────────────────────────────────
    # BEAR conditions (OR logic for higher recall):
    is_ma60_decline = ma60_slope_20d < -0.5      # MA60 falling > 0.5%/20d
    is_ma60_trend_decline = ma60_slope_60d < -3.0  # MA60 falling > 3%/60d
    is_er_bear = current_er > 0.3 and recent_ret_20d < 0  # ER trending + negative
    is_sustained_bear = is_ma60_decline and recent_ret_20d < 0

    # BULL conditions:
    is_ma60_rise = ma60_slope_20d > 0.5
    is_er_bull = current_er > 0.3 and recent_ret_20d > 0

    is_bear = is_sustained_bear or is_er_bear or is_ma60_trend_decline
    is_bull = (is_er_bull or is_ma60_rise) and not is_bear

    # Final state — HIGH_VOL splits by direction
    if is_high_vol:
        if is_bull:
            regime = "HIGH_VOL_BULL"
        elif is_bear:
            regime = "HIGH_VOL_BEAR"
        else:
            regime = "HIGH_VOL_BULL"  # default to bull when direction unclear
    elif is_bear:
        regime = "BEAR"
    elif is_bull:
        regime = "QUIET_UP"
    else:
        regime = "QUIET_NORMAL"

    detail = {
        "state": regime,
        "vol_pct": float(vol_pct),
        "current_er": float(current_er),
        "recent_ret_20d": float(recent_ret),
        "ma60_slope_20d": float(ma60_slope_20d),
        "ma60_slope_60d": float(ma60_slope_60d),
        "description": _regime_description(regime),
    }
    return regime, detail


def _regime_description(regime: str) -> str:
    descriptions = {
        "QUIET_UP": "Low vol + uptrend → overweight momentum/value",
        "QUIET_NORMAL": "Quiet/choppy → equal-weight diversification",
        "HIGH_VOL": "High volatility → defense first, reduce momentum",
        "HIGH_VOL_BULL": "High vol + uptrend → mild defense, keep momentum",
        "HIGH_VOL_BEAR": "High vol + downtrend → strong defense, cut momentum",
        "BEAR": "Downtrend → pure defense, max quality + low-vol",
    }
    return descriptions.get(regime, "Unknown")


# ═════════════════════════════════════════════════════════════════════════
#  AlphaForge Dynamic Weight Calculator
# ═════════════════════════════════════════════════════════════════════════


def estimate_trailing_ic(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    trailing_days: int = 60,
    direction: int = 1,
) -> float:
    """Estimate trailing cross-sectional IC for a single factor.

    Spearman rank correlation between factor scores and forward 5-day returns.

    Args:
        factor_panel: Wide panel (date x symbol) of factor values.
        returns_panel: Wide panel (date x symbol) of daily returns.
        trailing_days: Number of trading days to look back.
        direction: 1 = factor is positive, -1 = factor is negative (invert).

    Returns:
        Mean IC over the trailing window (directional).
    """
    if factor_panel.empty or returns_panel.empty:
        return 0.0

    common_symbols = sorted(set(factor_panel.columns) & set(returns_panel.columns))
    if len(common_symbols) < 20:
        return 0.0

    common_dates = sorted(set(factor_panel.index) & set(returns_panel.index))
    if len(common_dates) < 10:
        return 0.0

    f = factor_panel.loc[common_dates[-trailing_days:], common_symbols]
    r = returns_panel.loc[common_dates[-trailing_days:], common_symbols]

    # 5-day forward return
    r_fwd = r.rolling(5).sum().shift(-4)

    valid = min(len(f), len(r_fwd))
    f = f.iloc[:valid]
    r_fwd = r_fwd.iloc[:valid]

    # Lazy import scipy once
    if not hasattr(estimate_trailing_ic, '_spearmanr'):
        from scipy.stats import spearmanr
        estimate_trailing_ic._spearmanr = spearmanr
    _spearmanr = estimate_trailing_ic._spearmanr

    ic_values = []
    for dt in f.index:
        f_row = f.loc[dt]
        if isinstance(f_row, pd.DataFrame):
            f_row = f_row.iloc[0]
        f_row = f_row.dropna()
        r_row = r_fwd.loc[dt]
        if isinstance(r_row, pd.DataFrame):
            r_row = r_row.iloc[0]
        common = f_row.index.intersection(r_row.dropna().index)
        if len(common) < 20:
            continue
        ic, _ = _spearmanr(f_row[common], r_row[common])
        if not np.isnan(ic):
            ic_values.append(ic)

    if not ic_values:
        return 0.0

    return float(np.mean(ic_values)) * direction



# ═════════════════════════════════════════════════════════════════════════
#  Reversal Factor Computation
# ═════════════════════════════════════════════════════════════════════════


def compute_reversal_from_close(
    close: pd.DataFrame,
    window: int = 5,
    direction: int = -1,
) -> pd.DataFrame:
    """Compute short-term reversal factor from close prices.

    Reversal signal = direction * past_return, where
    past_return = (close / close.shift(window) - 1).shift(1)

    Default (direction=-1): negative past return -> high score = past loser.
    shift(1) prevents look-ahead (uses return ending at T-1 for date T).

    Args:
        close: Wide panel (date x symbol) of close prices.
        window: Past return window in trading days.
        direction: 1 = momentum, -1 = reversal.
    Returns:
        Reversal factor wide panel, same shape as close.
    """
    past_ret = close.pct_change(window).shift(1)
    return past_ret * direction

def compute_alphaforge_weights(
    regime: str,
    factor_panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame | None = None,
    trailing_days: int = 60,
    ic_blend_ratio: float = 0.70,
    min_weight: float = 0.05,
) -> dict[str, float]:
    """Compute AlphaForge dynamic weights by blending regime priors with trailing IC.

    Args:
        regime: Current regime label.
        factor_panels: Factor name to wide panel dict for all 5 alpha families.
        returns_panel: Daily returns for IC estimation (optional; if None, pure prior).
        trailing_days: Trailing window for IC estimation.
        ic_blend_ratio: Weight on trailing IC (0.70 = 70% IC, 30% prior).
        min_weight: Minimum weight per factor to prevent total exclusion.

    Returns:
        {family_name: weight} with sum approx 1.0
    """
    priors = REGIME_WEIGHT_PRIORS.get(regime, REGIME_WEIGHT_PRIORS["QUIET_NORMAL"])

    if returns_panel is None or returns_panel.empty:
        return dict(priors)

    # Estimate trailing IC for each factor
    ic_estimates: dict[str, float] = {}
    for family_name, family_info in ALPHA_FAMILIES.items():
        factor_name = family_info["factor"]
        fp = factor_panels.get(factor_name)
        if fp is None or fp.empty:
            ic_estimates[family_name] = 0.0
            continue
        # Panels arriving here are already orientation-adjusted (c7_reversal
        # gets its -1 flip inside compute_reversal_from_close), so the IC must
        # not be flipped again via the family direction.
        ic_val = estimate_trailing_ic(fp, returns_panel, trailing_days, direction=1)
        ic_estimates[family_name] = ic_val

    # Convert IC to soft weights
    ic_values = np.array([ic_estimates[f] for f in ALPHA_FAMILY_NAMES])
    ic_values = np.nan_to_num(ic_values, nan=0.0)

    # Standardize ICs across families before softmax: raw daily ICs live in a
    # ±0.05 band where exp() barely separates them, collapsing the "dynamic"
    # weights to near-uniform. Z-scoring makes the spread scale-invariant.
    ic_spread = ic_values.std()
    if ic_spread > 1e-12:
        ic_z = (ic_values - ic_values.mean()) / ic_spread
        ic_soft_exp = np.exp(ic_z)
        ic_weights = ic_soft_exp / ic_soft_exp.sum()
    else:
        ic_weights = np.ones_like(ic_values) / len(ic_values)

    # Blend: 70% trailing IC + 30% regime prior
    prior_values = np.array([priors[f] for f in ALPHA_FAMILY_NAMES])
    blended = ic_blend_ratio * ic_weights + (1.0 - ic_blend_ratio) * prior_values
    blended = blended / blended.sum() if blended.sum() > 0 else prior_values

    # Apply minimum weight floor
    for i in range(len(blended)):
        if blended[i] < min_weight:
            blended[i] = min_weight
    blended = blended / blended.sum()

    return {fam: float(w) for fam, w in zip(ALPHA_FAMILY_NAMES, blended)}


# ═════════════════════════════════════════════════════════════════════════
#  C7 Strategy — Full Pipeline
# ═════════════════════════════════════════════════════════════════════════


class C7_RegimeAdaptiveAlpha:
    """Regime Adaptive Multi-Family Alpha strategy.

    Combines regime detection, 5 verified alpha families, and
    AlphaForge dynamic weights into a single composite score.
    """

    def __init__(
        self,
        top_k: int = 30,
        rebalance: str = "5d",
        cost_bp: float = 0.8,
        regime: str | None = None,
        dynamic_weights: bool = True,
        ic_blend_ratio: float = 0.70,
    ):
        self.top_k = top_k
        self.rebalance = rebalance
        self.cost_bp = cost_bp
        self.override_regime = regime
        self.dynamic_weights = dynamic_weights
        self.ic_blend_ratio = ic_blend_ratio
        self._current_regime: str | None = None
        self._current_weights: dict[str, float] | None = None

    @property
    def alpha_factors(self) -> list[str]:
        return ALPHA_FACTORS

    @property
    def current_regime(self) -> str | None:
        return self._current_regime

    def detect_regime(self, index_close: pd.Series | None = None) -> tuple[str, dict[str, Any]]:
        if self.override_regime is not None:
            self._current_regime = self.override_regime
            return self.override_regime, {"state": self.override_regime, "override": True}
        if index_close is None or index_close.empty:
            self._current_regime = "QUIET_NORMAL"
            return "QUIET_NORMAL", {"state": "QUIET_NORMAL", "reason": "no_index_data"}
        regime, detail = detect_regime(index_close)
        self._current_regime = regime
        return regime, detail

    def compute_composite(
        self,
        factor_panels: dict[str, pd.DataFrame],
        weights: dict[str, float] | None = None,
        close_panel: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        if weights is None:
            weights = self._current_weights or REGIME_WEIGHT_PRIORS["QUIET_NORMAL"]
        factor_weights = {}
        for family_name, w in weights.items():
            if family_name in ALPHA_FAMILIES:
                factor_weights[ALPHA_FAMILIES[family_name]["factor"]] = w
        return build_composite(factor_panels, factor_weights, close_panel)

    def run(
        self,
        index_close: pd.Series | None = None,
        factor_panels: dict[str, pd.DataFrame] | None = None,
        close_panel: pd.DataFrame | None = None,
        returns_panel: pd.DataFrame | None = None,
        reversal_panel: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        # 1. Detect regime
        regime, regime_detail = self.detect_regime(index_close)
        logger.info("C7 regime: %s — %s", regime, regime_detail.get("description", ""))

        # 2. Assemble factor panels — inject the reversal factor before weight
        #    estimation so its trailing IC participates like the other families
        panels = dict(factor_panels or {})
        rev_name = ALPHA_FAMILIES["reversal"]["factor"]
        if reversal_panel is not None and not reversal_panel.empty:
            panels[rev_name] = reversal_panel
        elif close_panel is not None and not close_panel.empty:
            panels[rev_name] = compute_reversal_from_close(close_panel)

        # 3. Compute AlphaForge dynamic weights
        if self.dynamic_weights:
            weights = compute_alphaforge_weights(
                regime=regime,
                factor_panels=panels,
                returns_panel=returns_panel,
                ic_blend_ratio=self.ic_blend_ratio,
            )
        else:
            weights = dict(REGIME_WEIGHT_PRIORS.get(regime, REGIME_WEIGHT_PRIORS["QUIET_NORMAL"]))
        self._current_weights = weights

        composite = self.compute_composite(
            factor_panels=panels,
            weights=weights,
            close_panel=close_panel,
        )

        return {
            "regime": regime,
            "regime_detail": regime_detail,
            "weights": weights,
            "composite": composite,
        }


# Predefined configs for different backtest scenarios
C7_CONFIGS = {
    "5d_ic70": {"rebalance": "5d", "dynamic_weights": True, "ic_blend_ratio": 0.70},
    "5d_prior": {"rebalance": "5d", "dynamic_weights": False, "ic_blend_ratio": 0.0},
    "10d_ic70": {"rebalance": "10d", "dynamic_weights": True, "ic_blend_ratio": 0.70},
    "20d_ic70": {"rebalance": "20d", "dynamic_weights": True, "ic_blend_ratio": 0.70},
}




def compute_regime_series(
    index_close: pd.Series,
    dates: pd.Index,
    min_history: int = 60,
) -> pd.Series:
    """Compute per-date regime labels with no lookahead bias.
    
    For each date, uses only index_close data available up to (but not including)
    that date, ensuring the regime is purely historical for backtesting.
    """
    regimes: dict[pd.Timestamp, str] = {}
    for dt in sorted(dates):
        hist = index_close[index_close.index < dt].dropna()
        if len(hist) >= min_history:
            r, _ = detect_regime(hist)
            regimes[dt] = r
        else:
            regimes[dt] = "QUIET_NORMAL"
    return pd.Series(regimes, name="regime")


def compute_regime_series_v2(
    index_close: pd.Series,
    dates: pd.Index,
    min_history: int = 60,
) -> pd.Series:
    """Compute per-date regime labels using detect_regime_v2 (fixed version).
    
    No lookahead bias: uses only data before each date.
    """
    regimes: dict[pd.Timestamp, str] = {}
    for dt in sorted(dates):
        hist = index_close[index_close.index < dt].dropna()
        if len(hist) >= min_history:
            r, _ = detect_regime_v2(hist)
            regimes[dt] = r
        else:
            regimes[dt] = "QUIET_NORMAL"
    return pd.Series(regimes, name="regime")


def build_adaptive_composite(
    regime_series: pd.Series,
    factor_panels: dict[str, pd.DataFrame],
    reversal_panel: pd.DataFrame,
    close_panel: pd.DataFrame,
    weights_templates: dict[str, dict[str, float]] | None = None,
) -> pd.DataFrame:
    """Build composite with per-date regime-adaptive weights for backtesting.
    
    Adapts weights per date based on regime_series, grouping dates by regime
    for vectorized composite building.
    """
    if weights_templates is None:
        weights_templates = REGIME_WEIGHT_PRIORS

    panels = dict(factor_panels)
    rev_name = ALPHA_FAMILIES["reversal"]["factor"]
    panels[rev_name] = reversal_panel

    ranked: dict[str, pd.DataFrame] = {}
    for fname, fp in panels.items():
        ranked[fname] = safe_rank(fp)

    # Group dates by regime
    dates_by_regime: dict[str, list[pd.Timestamp]] = {}
    for dt, regime in regime_series.items():
        dates_by_regime.setdefault(regime, []).append(dt)

    composite = pd.DataFrame(0.5, index=close_panel.index, columns=close_panel.columns)

    for regime, regime_dates in dates_by_regime.items():
        regime_dates_idx = composite.index.intersection(pd.DatetimeIndex(sorted(regime_dates)))
        if len(regime_dates_idx) == 0:
            continue

        family_weights = weights_templates.get(regime, weights_templates["QUIET_NORMAL"])
        factor_weights: dict[str, float] = {}
        for fam, w in family_weights.items():
            if fam in ALPHA_FAMILIES:
                factor_weights[ALPHA_FAMILIES[fam]["factor"]] = w

        rc = pd.DataFrame(0.5, index=regime_dates_idx, columns=composite.columns)
        for fname, fw in factor_weights.items():
            if fname not in ranked:
                continue
            rk = ranked[fname].reindex(index=regime_dates_idx, columns=composite.columns)
            rc += (rk.fillna(0.5) - 0.5) * fw

        composite.loc[regime_dates_idx] = rc.values

    return composite.sort_index()



def build_adaptive_composite_from_panels(
    regime_series: pd.Series,
    factor_panels: dict[str, pd.DataFrame],
    close_panel: pd.DataFrame,
    weights_templates: dict[str, dict[str, float]] | None = None,
) -> pd.DataFrame:
    """Build adaptive composite directly from raw factor panels (no pre-computed reversal).
    
    Convenience wrapper: computes reversal from close_panel internally.
    See build_adaptive_composite() for details.
    """
    reversal = compute_reversal_from_close(close_panel)
    return build_adaptive_composite(
        regime_series=regime_series,
        factor_panels=factor_panels,
        reversal_panel=reversal,
        close_panel=close_panel,
        weights_templates=weights_templates,
    )


def build_adaptive_composite_v4(
    regime_series: pd.Series,
    factor_panels: dict[str, pd.DataFrame],
    close_panel: pd.DataFrame,
    weights_templates: dict[str, dict[str, float]] | None = None,
) -> pd.DataFrame:
    """C7 v4 adaptive composite: uses V4 factor families + handles 5-state regime.

    Uses ALPHA_FAMILIES_V4 for family→factor name mapping.
    Handles HIGH_VOL_BULL / HIGH_VOL_BEAR as valid states (maps to
    HIGH_VOL weight template if not found).

    See build_adaptive_composite() for core logic.
    """
    if weights_templates is None:
        weights_templates = REGIME_WEIGHT_PRIORS_V4

    panels = dict(factor_panels)
    rev_name = ALPHA_FAMILIES_V4["reversal"]["factor"]
    reversal = compute_reversal_from_close(close_panel)
    panels[rev_name] = reversal

    ranked: dict[str, pd.DataFrame] = {}
    for fname, fp in panels.items():
        ranked[fname] = safe_rank(fp)

    # Group dates by regime (collapse HIGH_VOL_* → HIGH_VOL for lookup)
    dates_by_regime: dict[str, list[pd.Timestamp]] = {}
    for dt, regime in regime_series.items():
        lookup_key = "HIGH_VOL" if regime.startswith("HIGH_VOL") else regime
        dates_by_regime.setdefault(lookup_key, []).append(dt)

    composite = pd.DataFrame(0.5, index=close_panel.index, columns=close_panel.columns)

    for regime, regime_dates in dates_by_regime.items():
        regime_dates_idx = composite.index.intersection(pd.DatetimeIndex(sorted(regime_dates)))
        if len(regime_dates_idx) == 0:
            continue

        family_weights = weights_templates.get(regime, weights_templates["QUIET_NORMAL"])
        factor_weights: dict[str, float] = {}
        for fam, w in family_weights.items():
            if fam in ALPHA_FAMILIES_V4:
                factor_weights[ALPHA_FAMILIES_V4[fam]["factor"]] = w

        rc = pd.DataFrame(0.5, index=regime_dates_idx, columns=composite.columns)
        for fname, fw in factor_weights.items():
            if fname not in ranked:
                continue
            rk = ranked[fname].reindex(index=regime_dates_idx, columns=composite.columns)
            rc += (rk.fillna(0.5) - 0.5) * fw

        composite.loc[regime_dates_idx] = rc.values

    return composite.sort_index()


def build_adaptive_composite_alphaforge(
    regime_series: pd.Series,
    factor_panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    close_panel: pd.DataFrame,
    ic_blend_ratio: float = 0.70,
    weights_templates: dict[str, dict[str, float]] | None = None,
    trailing_days: int = 60,
) -> pd.DataFrame:
    """Build composite with per-regime-cluster AlphaForge IC dynamic weights.

    For each consecutive regime cluster (e.g., 20 days of QUIET_UP), computes
    trailing IC for each factor at the start of the cluster using data prior
    to that date. Blends IC with regime priors to produce dynamic weights.
    These weights are held constant throughout the regime cluster.

    This is the proper implementation of Analysis V2's AlphaForge direction
    (research_gap_analysis B: dynamic weights nearly double IC 2.43% -> 4.40%).
    """
    if weights_templates is None:
        weights_templates = REGIME_WEIGHT_PRIORS

    panels = dict(factor_panels)
    rev_name = ALPHA_FAMILIES["reversal"]["factor"]
    reversal = compute_reversal_from_close(close_panel)
    panels[rev_name] = reversal

    ranked: dict[str, pd.DataFrame] = {}
    for fname, fp in panels.items():
        ranked[fname] = safe_rank(fp)

    # Detect consecutive regime clusters (transitions matter, not just labels)
    sorted_series = regime_series.sort_index()
    clusters: list[tuple[str, list[pd.Timestamp]]] = []
    current_regime: str | None = None
    current_dates: list[pd.Timestamp] = []

    for dt, regime in sorted_series.items():
        if regime != current_regime:
            if current_dates:
                clusters.append((current_regime, current_dates))
            current_regime = regime
            current_dates = [dt]
        else:
            current_dates.append(dt)
    if current_dates:
        clusters.append((current_regime, current_dates))

    # Build composite per cluster with IC-blended weights
    composite = pd.DataFrame(0.5, index=close_panel.index, columns=close_panel.columns)

    for regime, regime_dates in clusters:
        regime_dates_idx = composite.index.intersection(pd.DatetimeIndex(sorted(regime_dates)))
        if len(regime_dates_idx) == 0:
            continue

        first_dt = regime_dates_idx[0]

        # Prepare trailing data for IC estimation (before this regime started)
        trailing_factors: dict[str, pd.DataFrame] = {}
        for fam in ALPHA_FAMILY_NAMES:
            fn = ALPHA_FAMILIES[fam]["factor"]
            # panels (not factor_panels) so the computed reversal factor also
            # contributes trailing IC instead of always falling back to 0
            fp = panels.get(fn)
            if fp is not None and not fp.empty:
                hist = fp[fp.index < first_dt]
                if len(hist) >= 20:
                    trailing_factors[fn] = hist

        trailing_returns = None
        if returns_panel is not None and not returns_panel.empty:
            tr = returns_panel[returns_panel.index < first_dt]
            if len(tr) >= 20:
                trailing_returns = tr

        if trailing_returns is not None and len(trailing_factors) >= 3:
            weights = compute_alphaforge_weights(
                regime=regime,
                factor_panels=trailing_factors,
                returns_panel=trailing_returns,
                ic_blend_ratio=ic_blend_ratio,
            )
        else:
            weights = dict(weights_templates.get(regime, weights_templates["QUIET_NORMAL"]))

        # Map family weights -> factor weights for composite building
        factor_weights: dict[str, float] = {}
        for fam, w in weights.items():
            if fam in ALPHA_FAMILIES:
                factor_weights[ALPHA_FAMILIES[fam]["factor"]] = w

        rc = pd.DataFrame(0.5, index=regime_dates_idx, columns=composite.columns)
        for fname, fw in factor_weights.items():
            if fname not in ranked:
                continue
            rk = ranked[fname].reindex(index=regime_dates_idx, columns=composite.columns)
            rc += (rk.fillna(0.5) - 0.5) * fw

        composite.loc[regime_dates_idx] = rc.values

    return composite.sort_index()



def compute_index_regime_series(
    index_close: pd.Series,
    end: str | pd.Timestamp | None = None,
    min_history: int = 60,
) -> pd.DataFrame:
    """Compute regime series for every trading day in index_close.
    
    Returns DataFrame with columns: [regime, vol_pct, current_er, recent_ret_20d]
    Useful for visualization and diagnostics.
    """
    if start is not None:
        start = pd.Timestamp(start)
        idx = index_close[index_close.index >= start]
    else:
        idx = index_close
    if end is not None:
        end = pd.Timestamp(end)
        idx = idx[idx.index <= end]
    
    records = []
    for dt in sorted(idx.index):
        hist = index_close[index_close.index < dt].dropna()
        if len(hist) >= min_history:
            r, detail = detect_regime(hist)
            records.append({"date": dt, "regime": r, **{k: v for k, v in detail.items() if not isinstance(v, str)}})
        else:
            records.append({"date": dt, "regime": "QUIET_NORMAL", "vol_pct": 50.0, "current_er": 0.0, "recent_ret_20d": 0.0})
    return pd.DataFrame(records).set_index("date")


def detect_regime_transitions(
    index_close: pd.Series,
    dates: pd.Index | None = None,
    min_history: int = 60,
    sample: int = 5,
) -> list[dict]:
    """Detect regime transition periods for diagnostics.
    
    Returns transitions as {date, prev_regime, new_regime}.
    """
    if dates is None:
        dates = index_close.index[::sample]
    regime_series = compute_regime_series(index_close, dates, min_history)
    transitions = []
    prev = None
    for dt, regime in sorted(regime_series.items()):
        if prev is not None and regime != prev:
            transitions.append({"date": str(dt.date()), "prev_regime": prev, "new_regime": regime})
        prev = regime
    return transitions


__all__ = [
    'ALPHA_FAMILIES',
    'ALPHA_FAMILY_NAMES',
    'ALPHA_FACTORS',
    'ALPHA_FAMILIES_V4',
    'ALPHA_FAMILY_NAMES_V4',
    'ALPHA_FACTORS_V4',
    'C7_RegimeAdaptiveAlpha',
    'C7_CONFIGS',
    'REGIME_WEIGHT_PRIORS',
    'REGIME_WEIGHT_PRIORS_V4',
    'build_adaptive_composite',
    'build_adaptive_composite_alphaforge',
    'build_adaptive_composite_from_panels',
    'build_adaptive_composite_v4',
    'compute_alphaforge_weights',
    'compute_efficiency_ratio',
    'compute_index_regime_series',
    'compute_regime_series',
    'compute_regime_series_v2',
    'compute_reversal_from_close',
    'detect_regime',
    'detect_regime_v2',
    'detect_regime_transitions',
    'estimate_trailing_ic',
]
