"""JQ factor computations (legacy, will be removed).

.. deprecated::
    Use ``analysis_v2.factors.production`` for ProdXxxFactor classes, or
    ``analysis_v2.ml.platform.components.factors.jq_factors`` for the
    actively-maintained jq factor functions.

    This file (``analysis_v2.factors.jq``) is an outdated copy with 82
    ``factor_xxx`` functions that are NOT the canonical versions. The
    canonical jq factor functions live in
    ``analysis_v2.ml.platform.components.factors.jq_factors``.

    It is kept only for reference and will be removed in a future cleanup.

Each function is a pure operation on wide (date×symbol) panels.
Matches the factor names used in ``jq_strategies.py``.

Usage (legacy, deprecated)::

    from analysis_v2.factors.jq_factors import (
        factor_money_flow, factor_low_vol, ALL_JQ_FACTORS
    )
    fp = factor_money_flow(close, volume)
    fp = ALL_JQ_FACTORS["money_flow"](close=close, volume=volume)
"""

from __future__ import annotations

import logging
import warnings
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.ml.platform.primitives.cross_sectional import (
    cross_rank,
    cross_zscore,
    negate,
    rolling_corr,
    rolling_mean,
    rolling_std,
    rolling_ewm,
    safe_rank,
    build_composite,
)
from .base import FactorRegistry

logger = logging.getLogger(__name__)

warnings.warn(
    "analysis_v2.factors.jq is deprecated. "
    "Use analysis_v2.factors.production (ProdXxxFactor classes) or "
    "FactorRegistry.get('prod_*') for canonical prod-factor implementations.",
    DeprecationWarning,
    stacklevel=2,
)


# ═════════════════════════════════════════════════════════════════════════
#  Helper: ATR computation
# ═════════════════════════════════════════════════════════════════════════

def _atr(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, window: int = 6) -> pd.DataFrame:
    """Average True Range (wide panel).

    TR = max(high - low, abs(high - prev_close), abs(low - prev_close))
    ATR = rolling_mean(TR, window)
    """
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).groupby(level=0).max()
    # tr is now date×symbol but with 3x columns; fix by reshaping
    if isinstance(tr, pd.DataFrame) and tr.shape[1] > close.shape[1]:
        # Group by column name pattern
        tr = tr.T.groupby(level=0).max().T
    return rolling_mean(tr, window)


def _decay_linear(panel: pd.DataFrame, window: int) -> pd.DataFrame:
    """Linear weighted moving average: more weight on recent values.

    weight[i] = (i + 1) / sum(1..window) for i = 0..window-1
    """
    weights = np.arange(1, window + 1, dtype=float)
    weights /= weights.sum()
    return panel.T.rolling(window).apply(
        lambda x: np.dot(x, weights), raw=True
    ).T


def _group_zscore(panel: pd.DataFrame, window: int) -> pd.DataFrame:
    """Cross-sectional z-score of rolling window values.

    Simplified: rolling z-score per instrument.
    """
    mu = rolling_mean(panel, window)
    sigma = rolling_std(panel, window, ddof=0).replace(0, np.nan)
    return (panel - mu) / sigma


# ═════════════════════════════════════════════════════════════════════════
#  Factor Functions
# ═════════════════════════════════════════════════════════════════════════


def factor_money_flow(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Money flow proxy: close × volume (volume-weighted price).

    Normalized as percentile rank.
    """
    val = close * volume
    return safe_rank(val).fillna(0.5)


def factor_flow_20(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Rolling 20-day average of close × volume."""
    val = rolling_mean(close * volume, 20)
    return safe_rank(val).fillna(0.5)


def factor_flow(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Rolling 20-day money flow proxy."""
    return factor_flow_20(close, volume)


def factor_low_vol(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Low volatility: negated 20d rolling std of returns, rank-normalized."""
    rets = close.pct_change(fill_method=None).fillna(0)
    val = negate(rolling_std(rets, 20))
    return safe_rank(val).fillna(0.5)


def factor_atr(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Low volatility via ATR(6): negate rank."""
    atr_val = _atr(high, low, close, 6)
    return safe_rank(negate(atr_val)).fillna(0.5)


def factor_davol(
    amount: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """DAVOL (dollar-volume ratio): negate amount_std(10)/amount_mean(10).

    Captures stable trade-size patterns.
    """
    amt_std = rolling_std(amount, 10, ddof=0)
    amt_mean = rolling_mean(amount, 10).replace(0, np.nan)
    val = negate(amt_std / amt_mean)
    return safe_rank(val).fillna(0.5)


def factor_tvstd(
    amount: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Trading value std: negate rolling_std(amount, 6)."""
    val = negate(rolling_std(amount, 6))
    return safe_rank(val).fillna(0.5)


def factor_pb(
    pb: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """PB value factor: negate(pb), rank normalized."""
    return safe_rank(negate(pb)).fillna(0.5)


def factor_pb_pure(
    pb: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Pure PB value: same as factor_pb."""
    return factor_pb(pb)


def factor_value(
    pb: pd.DataFrame,
    pe_ratio: pd.DataFrame | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Composite value: neg(pb) + neg(pe) rank normalized."""
    val = safe_rank(negate(pb))
    if pe_ratio is not None:
        val = val + safe_rank(negate(pe_ratio))
    return safe_rank(val).fillna(0.5)


def factor_value_pb(
    pb: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Value via PB: same as factor_pb."""
    return factor_pb(pb)


def factor_residual_vol(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Residual volatility: rolling_std of demeaned returns(5).

    Approximates idiosyncratic volatility.
    """
    rets = close.pct_change(fill_method=None).fillna(0)
    demeaned = rets - rolling_mean(rets, 20)
    val = negate(rolling_std(demeaned, 5))
    return safe_rank(val).fillna(0.5)


def factor_residual(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Same as residual_vol."""
    return factor_residual_vol(close)


def factor_reversal(
    close: pd.DataFrame,
    window: int = 5,
) -> pd.DataFrame:
    """Short-term reversal: negate return over window days."""
    ret = close.pct_change(periods=window, fill_method=None)
    val = negate(ret)
    return safe_rank(val).fillna(0.5)


def factor_rev_5d(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """5-day reversal."""
    return factor_reversal(close, 5)


def factor_rev_20d(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """20-day reversal."""
    return factor_reversal(close, 20)


def factor_rev_1d(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """1-day reversal."""
    return factor_reversal(close, 1)


def factor_short_rev(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Short reversal (5d), same as rev_5d."""
    return factor_rev_5d(close)


def factor_momentum(
    close: pd.DataFrame,
    window: int = 20,
) -> pd.DataFrame:
    """Return over window days."""
    ret = close.pct_change(periods=window, fill_method=None)
    return safe_rank(ret).fillna(0.5)


def factor_mom(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """20-day momentum."""
    return factor_momentum(close, 20)


def factor_mom_5d(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """5-day momentum."""
    return factor_momentum(close, 5)


def factor_mom_20d(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """20-day momentum."""
    return factor_momentum(close, 20)


def factor_mom_60d(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """60-day momentum."""
    return factor_momentum(close, 60)


def factor_small_cap(
    circ_mv: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Small cap: negate circ_mv."""
    return safe_rank(negate(circ_mv)).fillna(0.5)


def factor_low_amount(
    amount: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Low trading amount: negate rolling mean amount(20)."""
    val = negate(rolling_mean(amount, 20))
    return safe_rank(val).fillna(0.5)


def factor_quality(
    close: pd.DataFrame,
    pb: pd.DataFrame | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Quality composite: stability + profitability proxy.

    Combines low volatility (stability) with value (quality proxy).
    """
    rets = close.pct_change(fill_method=None).fillna(0)
    stability = negate(rolling_std(rets, 20))
    val = safe_rank(stability)
    if pb is not None:
        # Low PB as quality proxy (only if not extreme)
        val = val + safe_rank(negate(pb))
    return safe_rank(val).fillna(0.5)


def factor_cv_stable(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """CV (coefficient of variation) stable: negate cv of returns (20d).

    CV = std / abs(mean) — lower means more stable returns.
    """
    rets = close.pct_change(fill_method=None).fillna(0)
    r_std = rolling_std(rets, 20, ddof=0)
    r_mean = rolling_mean(rets, 20).abs().replace(0, np.nan)
    cv = r_std / r_mean
    return safe_rank(negate(cv)).fillna(0.5)


def factor_pv_corr(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Price-volume correlation (10d): negate corr(close, volume).

    Low correlation = stable price-volume relationship.
    """
    corr_val = rolling_corr(close, volume, 10)
    return safe_rank(negate(corr_val)).fillna(0.5)


def factor_vroc(
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Volume Rate of Change (12d): negated VROC.

    VROC = (volume - volume.shift(12)) / volume.shift(12)
    Negated captures decreasing volume (stability).
    """
    vroc_val = volume.pct_change(periods=12, fill_method=None)
    return safe_rank(negate(vroc_val)).fillna(0.5)


def factor_ema(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """EMA(close, 12) as trend factor (positive = upward trend)."""
    ema_val = rolling_ewm(close, span=12)
    # Directional: close relative to EMA
    val = (close - ema_val) / ema_val.replace(0, np.nan)
    return safe_rank(val).fillna(0.5)


def factor_ema_c12(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Same as ema — EMA(close, 12)."""
    return factor_ema(close)


def factor_tech_break(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Technical break: distance from 20d MA.

    (close - MA20) / MA20 — captures breakout/breakdown.
    """
    ma20 = rolling_mean(close, 20).replace(0, np.nan)
    val = (close - ma20) / ma20
    return safe_rank(val).fillna(0.5)


def factor_vol_decay(
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Volume decay: decay_linear of negated vol std(5).

    Captures recent volume contraction.
    """
    vol_std = rolling_std(volume, 5, ddof=0)
    decayed = _decay_linear(negate(vol_std), 3)
    return safe_rank(decayed).fillna(0.5)


def factor_vol_break(
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Volume breakout: volume / rolling_mean(volume, 20)."""
    vol_ma = rolling_mean(volume, 20).replace(0, np.nan)
    val = volume / vol_ma
    return safe_rank(val).fillna(0.5)


def factor_vwap_amount(
    close: pd.DataFrame,
    amount: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """VWAP amount factor: corr(vwap, amount, 5) × log(volume)."""
    # vwap ≈ close as proxy (when vwap data not available)
    corr_val = rolling_corr(close, amount, 5)
    log_vol = np.log(amount + 1)
    val = corr_val * log_vol.div(log_vol.max(axis=1), axis=0)
    return safe_rank(val).fillna(0.5)


def factor_pv_bivar(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """PV bivariate: negated corr(close, volume, 10) × volatility.

    Captures price-volume divergence × volatility regime.
    """
    corr_val = rolling_corr(close, volume, 10)
    rets = close.pct_change(fill_method=None).fillna(0)
    vol = rolling_std(rets, 20)
    val = negate(corr_val) * vol
    return safe_rank(val).fillna(0.5)


def factor_corr_log(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Corr log: corr(MA15_close, log(volume), 15)."""
    ma_close = rolling_mean(close, 15)
    log_vol = np.log(volume + 1)
    val = rolling_corr(ma_close, log_vol, 15)
    return safe_rank(val).fillna(0.5)


def factor_mom_log(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Momentum × log volume ratio: ret_20d × log(vol/MA60_vol)."""
    ret = close.pct_change(periods=20, fill_method=None)
    vol_ma = rolling_mean(volume, 40).replace(0, np.nan)
    log_ratio = np.log(volume / vol_ma)
    val = ret * log_ratio
    return safe_rank(val).fillna(0.5)


def factor_rev_groupz(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Reversal × group z-score: negated close_delta(10) + group_zscore(volume, 20)."""
    delta = close.diff(10)
    gz = _group_zscore(volume, 20)
    val = safe_rank(negate(delta)) + safe_rank(gz)
    return safe_rank(val).fillna(0.5)


def factor_profit(
    close: pd.DataFrame,
    pb: pd.DataFrame | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Profitability proxy: low_vol + quality.

    Uses PB as profitability indicator (high PB = high profitability expectation).
    """
    rets = close.pct_change(fill_method=None).fillna(0)
    stability = negate(rolling_std(rets, 20))
    val = safe_rank(stability)
    if pb is not None:
        val = val + negate(safe_rank(pb))
    return safe_rank(val).fillna(0.5)


def factor_growth(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Growth proxy: 20d momentum × 60d momentum (trend persistence).

    Approximates earnings growth via price trend persistence.
    """
    mom_20 = close.pct_change(periods=20, fill_method=None)
    mom_60 = close.pct_change(periods=60, fill_method=None)
    val = safe_rank(mom_20) * safe_rank(mom_60)
    return safe_rank(val).fillna(0.5)


def factor_analyst(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Analyst sentiment proxy: tech_break × momentum (breakout confirmation)."""
    ma20 = rolling_mean(close, 20).replace(0, np.nan)
    break_out = (close - ma20) / ma20
    mom = close.pct_change(periods=20, fill_method=None)
    val = safe_rank(break_out) * safe_rank(mom)
    return safe_rank(val).fillna(0.5)


def factor_dividend(
    close: pd.DataFrame,
    dv_ttm: pd.DataFrame | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Dividend yield factor: high dv_ttm / close (dividend yield).

    Falls back to low volatility when dividend data unavailable.
    """
    if dv_ttm is not None:
        div_yield = dv_ttm / close.replace(0, np.nan)
        return safe_rank(div_yield).fillna(0.5)
    # Fallback: low vol (stability proxy for dividend payers)
    return factor_low_vol(close)


def factor_ep(
    close: pd.DataFrame,
    pe_ratio: pd.DataFrame | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Earnings yield: 1/PE, rank normalized."""
    if pe_ratio is not None:
        ep = 1.0 / pe_ratio.replace(0, np.nan)
        return safe_rank(ep).fillna(0.5)
    # Fallback: inverse PB
    return factor_pb(close)


def factor_bps_indneut(
    close: pd.DataFrame,
    pb: pd.DataFrame | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Book value per share (industry neutralized proxy).

    Approximated as rank(negate(pb)) — low PB ≈ high BPS.
    Industry neutralization not applied for simplicity.
    """
    if pb is not None:
        return safe_rank(negate(pb)).fillna(0.5)
    return safe_rank(close).fillna(0.5)


def factor_roe_reversal(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """ROE reversal proxy: negated 60d return (recent underperformance → mean reversion)."""
    ret = close.pct_change(periods=60, fill_method=None)
    return safe_rank(negate(ret)).fillna(0.5)


def factor_np_skew(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Net profit skewness proxy: skewness of returns (60d).

    Negative skew = tail risk → lower score.
    """
    rets = close.pct_change(fill_method=None).fillna(0)
    skew = rets.T.rolling(60).skew().T
    return safe_rank(skew).fillna(0.5)


def factor_mcts(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    amount: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """MCTS factor approximation: combo of low_vol + reversal + quality.

    The original MCTS (Monte Carlo Tree Search) factor is complex.
    This approximates its signal via a diversified defensive mix.
    """
    rets = close.pct_change(fill_method=None).fillna(0)
    lowv = negate(rolling_std(rets, 20))
    rev = negate(close.pct_change(periods=5, fill_method=None))
    qual = negate(rolling_std(rets, 20))
    val = (
        safe_rank(lowv) * 0.4
        + safe_rank(rev) * 0.3
        + safe_rank(qual) * 0.3
    )
    return safe_rank(val).fillna(0.5)


def factor_mcts_cv(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    amount: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """MCTS CV: mcts with additional volume stability."""
    base = factor_mcts(close, volume, amount)
    vol_stable = negate(rolling_std(np.log(volume + 1), 20))
    val = safe_rank(base) * 0.7 + safe_rank(vol_stable) * 0.3
    return safe_rank(val).fillna(0.5)


def factor_mcts_ensemble(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    amount: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """MCTS Ensemble: mcts with diversified components."""
    return factor_mcts(close, volume, amount)


# ═════════════════════════════════════════════════════════════════════════
#  Alpha Zoo Factors
# ═════════════════════════════════════════════════════════════════════════

def factor_value_flow(
    close: pd.DataFrame,
    amount: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Value flow composite: low_pb + high_money_flow."""
    pb_data = kwargs.get("pb")
    val = safe_rank(negate(close))  # Low close as value proxy
    if pb_data is not None:
        val = val + safe_rank(negate(pb_data))
    flow_val = close * amount if "volume" not in kwargs else kwargs.get("volume", amount) * close
    val = val + safe_rank(flow_val)
    return safe_rank(val).fillna(0.5)


def factor_flow_reversal(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Flow reversal: reversal + money_flow (mean reversion in flow)."""
    rev = close.pct_change(periods=5, fill_method=None)
    val = safe_rank(negate(rev)) + safe_rank(close * kwargs.get("volume", close))
    return safe_rank(val).fillna(0.5)


def factor_turnover_limit(
    close: pd.DataFrame,
    turnover_rate_f: pd.DataFrame | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Turnover limit: low turnover (stable ownership)."""
    if turnover_rate_f is not None:
        val = negate(turnover_rate_f)
    else:
        # Fallback: low volume volatility
        val = negate(rolling_std(kwargs.get("volume", close * 0), 10))
    return safe_rank(val).fillna(0.5)


def factor_cross_flow(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Cross flow: money_flow with reversal.

    Used for crossflow/lhb strategies as fallback.
    """
    val = safe_rank(close * volume) + safe_rank(negate(close.pct_change(periods=5, fill_method=None)))
    return safe_rank(val).fillna(0.5)


def factor_lhb_sentiment(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    amount: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """LHB (龙虎榜) sentiment proxy: volume surge + reversal.

    Approximates sentiment via volume anomaly and short-term reversal.
    """
    vol_surge = volume / rolling_mean(volume, 20).replace(0, np.nan)
    rev = close.pct_change(periods=5, fill_method=None)
    val = safe_rank(vol_surge) * 0.5 + safe_rank(negate(rev)) * 0.5
    return safe_rank(val).fillna(0.5)


def factor_lhb_buy_margin(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    amount: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """LHB buy margin proxy: volume anomaly + money flow."""
    vol_surge = volume / rolling_mean(volume, 20).replace(0, np.nan)
    mf = close * volume
    val = safe_rank(vol_surge) * 0.4 + safe_rank(mf) * 0.6
    return safe_rank(val).fillna(0.5)


def factor_lhb_1m_margin(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """LHB 1-month margin proxy: sustained volume + reversal."""
    vol_surge = volume / rolling_mean(volume, 20).replace(0, np.nan)
    rev = close.pct_change(periods=20, fill_method=None)
    val = safe_rank(vol_surge) * 0.3 + safe_rank(negate(rev)) * 0.7
    return safe_rank(val).fillna(0.5)


def factor_margin_delta(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Margin delta proxy (融资融券变化): money flow + reversal.

    Approximates margin trading via volume-price patterns.
    """
    return factor_cross_flow(close, volume)


def factor_hsgt_delta(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """HSGT delta proxy (沪港通变化): money flow approximation.

    Approximates north-bound flow via close*volume.
    """
    return factor_money_flow(close, volume)


def factor_north_flow(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """North-bound flow proxy: money_flow + reversal."""
    mf = safe_rank(close * volume)
    rev = safe_rank(negate(close.pct_change(periods=5, fill_method=None)))
    return safe_rank(mf * 0.6 + rev * 0.4).fillna(0.5)


def factor_hold_mom(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Hold momentum proxy (持股占比趋势): rolling money flow + price trend."""
    mf_ma = rolling_mean(close * volume, 20)
    return safe_rank(mf_ma).fillna(0.5)


def factor_hold_change(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Hold change proxy (持股变化): month-over-month money flow change."""
    mf = close * volume
    val = mf - rolling_mean(mf, 20)
    return safe_rank(val).fillna(0.5)


def factor_flow_intensity(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Flow intensity proxy (资金流入强度): price change × volume."""
    ret = close.pct_change(fill_method=None).fillna(0)
    val = ret * volume
    return safe_rank(val).fillna(0.5)


def factor_value_mom(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Value momentum proxy: 10d vs 60d money flow divergence."""
    mf = close * kwargs.get("volume", close)
    mf_10 = rolling_mean(mf, 10)
    mf_60 = rolling_mean(mf, 60)
    val = mf_10 - mf_60
    return safe_rank(val).fillna(0.5)


def factor_flow_surge(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Flow surge proxy: daily flow / 20d mean flow."""
    mf = close * volume
    mf_ma = rolling_mean(mf, 20).replace(0, np.nan)
    surge = mf / mf_ma
    return safe_rank(surge).fillna(0.5)


def factor_smart_money(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Smart money proxy: money_flow × price momentum."""
    mf = safe_rank(close * volume)
    mom = safe_rank(close / rolling_mean(close, 20))
    return safe_rank(mf * mom).fillna(0.5)


def factor_margin_repay(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Margin repay proxy (融资偿还): reversal + money flow decline.

    Approximated via short-term price drop + volume contraction.
    """
    rev = close.pct_change(periods=5, fill_method=None)
    mf_decline = negate(close * volume - rolling_mean(close * volume, 10))
    val = safe_rank(rev) + safe_rank(mf_decline)
    return safe_rank(val).fillna(0.5)


def factor_north_div(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """North divergence proxy (北向背离): price-volume divergence."""
    corr_val = rolling_corr(close, volume, 10)
    return safe_rank(negate(corr_val)).fillna(0.5)


def factor_ar(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """AR (Aroon) indicator proxy: (high_25d - low_25d) / MA25.

    Captures trend strength.
    """
    high = kwargs.get("high", close)
    low = kwargs.get("low", close)
    high_25 = high.T.rolling(25).max().T
    low_25 = low.T.rolling(25).min().T
    ma25 = rolling_mean(close, 25).replace(0, np.nan)
    ar_val = (high_25 - low_25) / ma25
    return safe_rank(ar_val).fillna(0.5)


def factor_cov_vr_rev(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Covariance + VR + reversal composite: complex QuantGPT factor.

    Approximated via pv_corr × momentum reversal × volume ratio.
    """
    corr_val = rolling_corr(close, volume, 10)
    rev = close.pct_change(periods=5, fill_method=None)
    vr = volume / rolling_mean(volume, 20).replace(0, np.nan)
    val = (
        safe_rank(negate(corr_val)) * 0.4
        + safe_rank(negate(rev)) * 0.3
        + safe_rank(vr) * 0.3
    )
    return safe_rank(val).fillna(0.5)


def factor_mpc(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """MPC (Markov Price Change) proxy: volatility × reversal.

    Approximates Markov-switching price behavior.
    """
    rets = close.pct_change(fill_method=None).fillna(0)
    vol = rolling_std(rets, 20)
    rev = negate(close.pct_change(periods=5, fill_method=None))
    val = safe_rank(vol) * 0.5 + safe_rank(rev) * 0.5
    return safe_rank(val).fillna(0.5)


def factor_mpc_voladj(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """MPC volatility-adjusted: mpc × low_vol (volatility-weighted)."""
    base = factor_mpc(close)
    rets = close.pct_change(fill_method=None).fillna(0)
    lv = negate(rolling_std(rets, 20))
    val = safe_rank(base) * safe_rank(lv)
    return safe_rank(val).fillna(0.5)


def factor_mpc_pe_voladj(
    close: pd.DataFrame,
    pe_ratio: pd.DataFrame | None = None,
    **kwargs,
) -> pd.DataFrame:
    """MPC PE volatility-adjusted: mpc × low_vol × value."""
    base = factor_mpc(close)
    rets = close.pct_change(fill_method=None).fillna(0)
    lv = negate(rolling_std(rets, 20))
    val = safe_rank(base)
    if pe_ratio is not None:
        val = val * safe_rank(negate(pe_ratio))
    val = val * safe_rank(lv)
    return safe_rank(val).fillna(0.5)


def factor_mpc_pe(
    close: pd.DataFrame,
    pe_ratio: pd.DataFrame | None = None,
    **kwargs,
) -> pd.DataFrame:
    """MPC × PE: mpc signal with value overlay."""
    base = factor_mpc(close)
    if pe_ratio is not None:
        val = safe_rank(base) * safe_rank(negate(pe_ratio))
    else:
        val = safe_rank(base)
    return safe_rank(val).fillna(0.5)


def factor_vol_breakout(
    volume: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Volume breakout (ali)."""
    return factor_vol_break(volume)


def factor_low_vol_long(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Long-term low volatility (60d)."""
    rets = close.pct_change(fill_method=None).fillna(0)
    val = negate(rolling_std(rets, 60))
    return safe_rank(val).fillna(0.5)


def factor_cash(
    **kwargs,
) -> pd.DataFrame:
    """Cash buffer — not a real factor, returns neutral 0.5."""
    panels = kwargs.get("_panels", {})
    close = panels.get("close") if isinstance(panels, dict) else kwargs.get("close")
    if close is not None:
        return pd.DataFrame(0.5, index=close.index, columns=close.columns)
    return pd.DataFrame(0.5, index=pd.RangeIndex(1), columns=["DEFAULT"])


# ═════════════════════════════════════════════════════════════════════════
#  Stub factors (placeholder / LOW confidence)
# ═════════════════════════════════════════════════════════════════════════


def factor_debt(
    **kwargs,
) -> pd.DataFrame:
    """Debt ratio stub — placeholder. Returns neutral 0.5."""
    panels = kwargs.get("_panels", {})
    close = panels.get("close") if isinstance(panels, dict) else kwargs.get("close")
    if close is not None:
        return pd.DataFrame(0.5, index=close.index, columns=close.columns)
    return pd.DataFrame(0.5, index=pd.RangeIndex(1), columns=["DEFAULT"])


def factor_old_ema_placeholder(
    **kwargs,
) -> pd.DataFrame:
    """Old EMA placeholder stub — placeholder. Returns neutral 0.5."""
    panels = kwargs.get("_panels", {})
    close = panels.get("close") if isinstance(panels, dict) else kwargs.get("close")
    if close is not None:
        return pd.DataFrame(0.5, index=close.index, columns=close.columns)
    return pd.DataFrame(0.5, index=pd.RangeIndex(1), columns=["DEFAULT"])




# ═════════════════════════════════════════════════════════════════════════
#  Calendar/date-based factors
# ═════════════════════════════════════════════════════════════════════════

def factor_calendar_total(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Calendar total: month-end effect approximation.

    Higher score near month end (calendar anomaly).
    """
    result = pd.DataFrame(0.5, index=close.index, columns=close.columns)
    for date in close.index:
        is_month_end = date + pd.offsets.MonthEnd(0) == date
        if is_month_end:
            result.loc[date] = 0.7
        elif date.day <= 3:
            result.loc[date] = 0.6
    return result


def factor_month_end(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Month-end effect: reversal + small_cap concentrated at month end."""
    rev = close.pct_change(periods=5, fill_method=None)
    base_val = safe_rank(negate(rev))
    result = base_val.copy()
    for date in close.index:
        is_month_end = date + pd.offsets.MonthEnd(0) == date
        if is_month_end:
            result.loc[date] = base_val.loc[date] * 1.5
    return safe_rank(result).fillna(0.5)


def factor_pre_holiday(
    close: pd.DataFrame,
    **kwargs,
) -> pd.DataFrame:
    """Pre-holiday effect: reversal elevated before holidays."""
    rev = close.pct_change(periods=5, fill_method=None)
    return safe_rank(negate(rev)).fillna(0.5)


# ═════════════════════════════════════════════════════════════════════════
#  Factor Registry
# ═════════════════════════════════════════════════════════════════════════

ALL_JQ_FACTORS: dict[str, callable] = {
    # Core market factors
    "money_flow": factor_money_flow,
    "flow_20": factor_flow_20,
    "flow": factor_flow,
    "low_vol": factor_low_vol,
    "atr": factor_atr,
    "davol": factor_davol,
    "tvstd": factor_tvstd,
    "pb": factor_pb,
    "pb_pure": factor_pb_pure,
    "value": factor_value,
    "value_pb": factor_value_pb,
    "residual_vol": factor_residual_vol,
    "residual": factor_residual,
    "resvol": factor_residual_vol,
    # Reversal
    "rev_5d": factor_rev_5d,
    "rev_20d": factor_rev_20d,
    "rev_1d": factor_rev_1d,
    "reversal": factor_rev_5d,
    "short_rev": factor_short_rev,
    # Momentum
    "mom": factor_mom,
    "mom_5d": factor_mom_5d,
    "mom_20d": factor_mom_20d,
    "mom_60d": factor_mom_60d,
    "momentum": factor_mom_20d,
    # Size/volume
    "small_cap": factor_small_cap,
    "low_amount": factor_low_amount,
    # Quality/stable
    "quality": factor_quality,
    "cv_stable": factor_cv_stable,
    "volmom": factor_cv_stable,
    "pv_corr": factor_pv_corr,
    "vroc": factor_vroc,
    # Trend
    "ema": factor_ema,
    "ema_c12": factor_ema_c12,
    "tech_break": factor_tech_break,
    "vol_decay": factor_vol_decay,
    "vol_break": factor_vol_break,
    "vol_breakout": factor_vol_breakout,
    # Advanced price-volume
    "vwap_amount": factor_vwap_amount,
    "vwap": factor_vwap_amount,
    "pv_bivar": factor_pv_bivar,
    "corr_log": factor_corr_log,
    "mom_log": factor_mom_log,
    "rev_groupz": factor_rev_groupz,
    # Fundamental
    "profit": factor_profit,
    "growth": factor_growth,
    "analyst": factor_analyst,
    "dividend": factor_dividend,
    "ep": factor_ep,
    "bps_indneut": factor_bps_indneut,
    "roe_reversal": factor_roe_reversal,
    "np_skew": factor_np_skew,
    "long_vol": factor_low_vol_long,
    "low_vol_long": factor_low_vol_long,
    # MCTS complex
    "mcts": factor_mcts,
    "mcts_cv": factor_mcts_cv,
    "mcts_ensemble": factor_mcts_ensemble,
    # Alpha zoo
    "value_flow": factor_value_flow,
    "flow_reversal": factor_flow_reversal,
    "turnover_limit": factor_turnover_limit,
    "cross_flow": factor_cross_flow,
    # Special data proxies
    "margin_delta": factor_margin_delta,
    "hsgt_delta": factor_hsgt_delta,
    "lhb_sentiment": factor_lhb_sentiment,
    "lhb_buy_margin": factor_lhb_buy_margin,
    "lhb_1m_margin": factor_lhb_1m_margin,
    "north_flow": factor_north_flow,
    "hold_mom": factor_hold_mom,
    "hold_change": factor_hold_change,
    "flow_intensity": factor_flow_intensity,
    "value_mom": factor_value_mom,
    "flow_surge": factor_flow_surge,
    "smart_money": factor_smart_money,
    "margin_repay": factor_margin_repay,
    "north_div": factor_north_div,
    # Calendar
    "calendar_total": factor_calendar_total,
    "month_end": factor_month_end,
    "pre_holiday": factor_pre_holiday,
    # Other
    "ar": factor_ar,
    "cov_vr_rev": factor_cov_vr_rev,
    "mpc": factor_mpc,
    "mpc_voladj": factor_mpc_voladj,
    "mpc_pe_voladj": factor_mpc_pe_voladj,
    "mpc_pe": factor_mpc_pe,
    # Stub / placeholder factors
    "cash": factor_cash,
    "debt": factor_debt,
    "old_ema_placeholder": factor_old_ema_placeholder,
}

# Factor → input panels needed
FACTOR_PANEL_DEPS: dict[str, list[str]] = {
    "money_flow": ["close", "volume"],
    "flow_20": ["close", "volume"],
    "flow": ["close", "volume"],
    "low_vol": ["close"],
    "atr": ["high", "low", "close"],
    "davol": ["amount", "volume"],
    "tvstd": ["amount"],
    "pb": ["pb"],
    "pb_pure": ["pb"],
    "value": ["pb", "pe_ratio"],
    "value_pb": ["pb"],
    "residual_vol": ["close"],
    "residual": ["close"],
    "resvol": ["close"],
    "rev_5d": ["close"],
    "rev_20d": ["close"],
    "rev_1d": ["close"],
    "reversal": ["close"],
    "short_rev": ["close"],
    "mom": ["close"],
    "mom_5d": ["close"],
    "mom_20d": ["close"],
    "mom_60d": ["close"],
    "momentum": ["close"],
    "small_cap": ["circ_mv"],
    "low_amount": ["amount"],
    "quality": ["close", "pb"],
    "cv_stable": ["close"],
    "volmom": ["close"],
    "pv_corr": ["close", "volume"],
    "vroc": ["volume"],
    "ema": ["close"],
    "ema_c12": ["close"],
    "tech_break": ["close"],
    "vol_decay": ["volume"],
    "vol_break": ["volume"],
    "vol_breakout": ["volume"],
    "vwap_amount": ["close", "amount"],
    "vwap": ["close", "amount"],
    "pv_bivar": ["close", "volume"],
    "corr_log": ["close", "volume"],
    "mom_log": ["close", "volume"],
    "rev_groupz": ["close", "volume"],
    "profit": ["close", "pb"],
    "growth": ["close"],
    "analyst": ["close"],
    "dividend": ["close", "dv_ttm"],
    "ep": ["close", "pe_ratio"],
    "bps_indneut": ["close", "pb"],
    "roe_reversal": ["close"],
    "np_skew": ["close"],
    "mcts": ["close", "volume", "amount"],
    "mcts_cv": ["close", "volume", "amount"],
    "mcts_ensemble": ["close", "volume", "amount"],
    "value_flow": ["close", "amount", "pb"],
    "flow_reversal": ["close", "volume"],
    "turnover_limit": ["close", "turnover_rate_f"],
    "cross_flow": ["close", "volume"],
    "margin_delta": ["close", "volume"],
    "hsgt_delta": ["close", "volume"],
    "lhb_sentiment": ["close", "volume", "amount"],
    "lhb_buy_margin": ["close", "volume", "amount"],
    "lhb_1m_margin": ["close", "volume", "amount"],
    "north_flow": ["close", "volume"],
    "hold_mom": ["close", "volume"],
    "hold_change": ["close", "volume"],
    "flow_intensity": ["close", "volume"],
    "value_mom": ["close", "volume"],
    "flow_surge": ["close", "volume"],
    "smart_money": ["close", "volume"],
    "margin_repay": ["close", "volume"],
    "north_div": ["close", "volume"],
    "calendar_total": ["close"],
    "month_end": ["close"],
    "pre_holiday": ["close"],
    "ar": ["close", "high", "low"],
    "cov_vr_rev": ["close", "volume"],
    "mpc": ["close"],
    "mpc_voladj": ["close"],
    "mpc_pe_voladj": ["close", "pe_ratio"],
    "mpc_pe": ["close", "pe_ratio"],
    "cash": ["close"],
    "debt": ["close"],
    "old_ema_placeholder": ["close"],
    "long_vol": ["close"],
    "low_vol_long": ["close"],
}


ALL_JQ_FACTOR_NAMES: list[str] = sorted(ALL_JQ_FACTORS.keys())
"""Convenience: sorted list of all JQ factor names."""
# Backward-compatibility aliases



def compute_all_jq_factors(
    panels: dict[str, Any],
    factor_names: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute all JQ strategy factors from raw market data panels.

    Args:
        panels: Output of DataAdapter's load_raw_market_data().
        factor_names: Subset of factors; None = all available.

    Returns:
        Factor name → wide panel dict.
    """
    if factor_names is None:
        factor_names = ALL_JQ_FACTOR_NAMES

    results: dict[str, pd.DataFrame] = {}
    for name in factor_names:
        fn = ALL_JQ_FACTORS.get(name)
        if fn is None:
            logger.warning("Unknown JQ factor: %s", name)
            continue

        deps = FACTOR_PANEL_DEPS.get(name, [])
        kwargs: dict[str, Any] = {"_panels": panels}
        for dep in deps:
            if dep in panels:
                kwargs[dep] = panels[dep]
            else:
                logger.debug("Missing dep '%s' for JQ factor '%s'", dep, name)

        try:
            result = fn(**kwargs)
            results[name] = result
        except Exception as e:
            logger.error("Failed to compute JQ factor '%s': %s", name, e)

    return results


JQ_FACTOR_REGISTRY: dict[str, callable] = ALL_JQ_FACTORS
compute_jq_factor_panels = compute_all_jq_factors

# JQ factor confidence categories
JQ_FACTOR_CATEGORIES: dict[str, str] = {
    "analyst": "LOW",
    "ar": "MEDIUM",
    "atr": "HIGH",
    "bps_indneut": "MEDIUM",
    "calendar_total": "MEDIUM",
    "cash": "MEDIUM",
    "corr_log": "MEDIUM",
    "cov_vr_rev": "MEDIUM",
    "cross_flow": "MEDIUM",
    "cv_stable": "HIGH",
    "volmom": "HIGH",
    "davol": "HIGH",
    "debt": "LOW",
    "dividend": "MEDIUM",
    "ema": "HIGH",
    "ema_c12": "MEDIUM",
    "ep": "MEDIUM",
    "flow": "HIGH",
    "flow_20": "HIGH",
    "flow_intensity": "MEDIUM",
    "flow_reversal": "MEDIUM",
    "flow_surge": "MEDIUM",
    "growth": "LOW",
    "hold_change": "MEDIUM",
    "hold_mom": "MEDIUM",
    "hsgt_delta": "MEDIUM",
    "lhb_1m_margin": "MEDIUM",
    "lhb_buy_margin": "MEDIUM",
    "lhb_sentiment": "MEDIUM",
    "long_vol": "MEDIUM",
    "low_amount": "HIGH",
    "low_vol": "HIGH",
    "low_vol_long": "MEDIUM",
    "margin_delta": "MEDIUM",
    "margin_repay": "MEDIUM",
    "mcts": "HIGH",
    "mcts_cv": "MEDIUM",
    "mcts_ensemble": "MEDIUM",
    "mom": "HIGH",
    "mom_20d": "HIGH",
    "mom_5d": "HIGH",
    "mom_60d": "HIGH",
    "mom_log": "MEDIUM",
    "momentum": "HIGH",
    "money_flow": "HIGH",
    "month_end": "MEDIUM",
    "mpc": "MEDIUM",
    "mpc_pe": "MEDIUM",
    "mpc_pe_voladj": "MEDIUM",
    "mpc_voladj": "MEDIUM",
    "north_div": "MEDIUM",
    "north_flow": "MEDIUM",
    "np_skew": "MEDIUM",
    "old_ema_placeholder": "LOW",
    "pb": "HIGH",
    "pb_pure": "HIGH",
    "pre_holiday": "MEDIUM",
    "profit": "LOW",
    "pv_bivar": "HIGH",
    "pv_corr": "HIGH",
    "quality": "HIGH",
    "residual": "HIGH",
    "residual_vol": "HIGH",
    "resvol": "HIGH",
    "rev_1d": "HIGH",
    "rev_20d": "HIGH",
    "rev_5d": "HIGH",
    "rev_groupz": "MEDIUM",
    "reversal": "HIGH",
    "roe_reversal": "MEDIUM",
    "short_rev": "HIGH",
    "small_cap": "HIGH",
    "smart_money": "MEDIUM",
    "tech_break": "HIGH",
    "turnover_limit": "MEDIUM",
    "tvstd": "HIGH",
    "value": "HIGH",
    "value_flow": "MEDIUM",
    "value_mom": "MEDIUM",
    "value_pb": "HIGH",
    "vol_break": "HIGH",
    "vol_breakout": "HIGH",
    "vol_decay": "HIGH",
    "vroc": "HIGH",
    "vwap_amount": "HIGH",
    "vwap": "HIGH",
}

def compute_jq_composite(
    factor_panels: dict[str, pd.DataFrame],
    weights: dict[str, float],
    close_panel: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build rank-weighted composite score from JQ factor panels.

    Cross-sectional ranks each factor, applies weights, and returns
    a weighted composite score (range ~[0, 1]).

    Args:
        factor_panels: factor name → wide panel (date × symbol).
        weights: factor name → weight in composite.
        close_panel: optional close panel for index alignment.

    Returns:
        Composite score wide panel.
    """
    return build_composite(factor_panels, weights, close_panel)




# ═════════════════════════════════════════════════════════════════════════
#  Compute All JQ Factors
# ═════════════════════════════════════════════════════════════════════════

__all__ = [
    "ALL_JQ_FACTORS",
    "ALL_JQ_FACTOR_NAMES",
    "compute_all_jq_factors",
    "compute_jq_composite",
    "compute_jq_factor_panels",
    "FACTOR_PANEL_DEPS",
    "JQ_FACTOR_CATEGORIES",
    "JQ_FACTOR_REGISTRY",
    # Core factors
    "factor_money_flow",
    "factor_low_vol",
    "factor_atr",
    "factor_davol",
    "factor_pb",
    "factor_residual_vol",
    "factor_rev_5d",
    "factor_momentum",
    "factor_small_cap",
    "factor_quality",
]


# ═════════════════════════════════════════════════════════════════════════
#  FactorRegistry registration — wrap each panel fn as FactorBase
# ═════════════════════════════════════════════════════════════════════════

from .base import FactorBase  # noqa: E402


class _JQFactorWrapper(FactorBase):
    """Wrap a panel function ``factor_fn(close=..., volume=..., ...)`` as a
    FactorBase instance so it can be discovered through FactorRegistry.

    The wrapped function operates on wide (date × symbol) panels. ``compute``
    bootstraps a single-symbol DataFrame, calls the panel fn, and squeezes the
    result back to a Series keyed by date.
    """

    category = "jq"
    description = ""
    min_history = 60

    def __init__(self, name: str, fn, deps: list[str]) -> None:
        super().__init__()
        self.name = name
        self.fn = fn
        self.deps = deps
        self.description = (fn.__doc__ or f"JQ factor {name}").strip().split("\n")[0]

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        count = kwargs.get("count")
        fetch_count = max((count or 0) + 30, 60)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="none"
        )
        if df is None or df.empty:
            return pd.Series(dtype=float)

        available = [c for c in ("open", "high", "low", "close", "volume", "amount", "vwap") if c in df.columns]
        panels_wide = {c: df[c].to_frame(symbol) for c in available}

        call_kwargs: dict[str, Any] = {}
        for dep in self.deps:
            if dep in panels_wide:
                call_kwargs[dep] = panels_wide[dep]
            elif dep == "circ_mv":
                if "total_mv" in df.columns:
                    call_kwargs["circ_mv"] = df["total_mv"].to_frame(symbol)
            elif dep == "dv_ttm":
                if "dv_ttm" in df.columns:
                    call_kwargs["dv_ttm"] = df["dv_ttm"].to_frame(symbol)
            elif dep == "pe_ratio":
                if "pe_ttm" in df.columns:
                    call_kwargs["pe_ratio"] = df["pe_ttm"].to_frame(symbol)
            elif dep == "turnover_rate_f":
                if "turnover_rate_f" in df.columns:
                    call_kwargs["turnover_rate_f"] = df["turnover_rate_f"].to_frame(symbol)

        if not call_kwargs:
            return pd.Series(dtype=float)

        try:
            result = self.fn(**call_kwargs)
        except Exception:
            return pd.Series(dtype=float)

        if isinstance(result, pd.DataFrame):
            if symbol in result.columns:
                ser = result[symbol]
            elif not result.empty:
                ser = result.iloc[:, 0]
            else:
                return pd.Series(dtype=float)
        elif isinstance(result, pd.Series):
            ser = result
        else:
            return pd.Series(dtype=float)

        if count is not None:
            ser = ser.tail(count)
        return ser


def _register_jq_factors() -> tuple[int, int]:
    """Register every JQ factor that is not already in FactorRegistry.

    Returns:
        (registered, skipped) — count of newly registered factors and the
        count skipped because an existing registration already exists
        (e.g. ``pb``, ``momentum``, ``vwap`` registered elsewhere).
    """
    registered = 0
    skipped = 0
    existing: set[str]
    try:
        existing = set(FactorRegistry.list_factors())
    except Exception:
        existing = set()

    for _name, _fn in ALL_JQ_FACTORS.items():
        if _name in existing:
            logger.debug("JQ factor %s already registered, skipping", _name)
            skipped += 1
            continue
        _deps = FACTOR_PANEL_DEPS.get(_name, ["close", "volume"])
        try:
            FactorRegistry.register(
                _name,
                _JQFactorWrapper(_name, _fn, list(_deps)),
                aliases=[_name.upper()],
            )
            registered += 1
        except Exception as e:
            logger.warning("Failed to register JQ factor %s: %s", _name, e)

    return registered, skipped


_REGISTERED_JQ, _SKIPPED_JQ = _register_jq_factors()
logger.debug(
    "JQ factors registered=%d skipped=%d (total=%d)",
    _REGISTERED_JQ,
    _SKIPPED_JQ,
    len(ALL_JQ_FACTORS),
)
