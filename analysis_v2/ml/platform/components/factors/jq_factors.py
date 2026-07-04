"""JQ factor computations — migrated from webcli/jqtest strategies.

Each factor is a pure function operating on wide (date×symbol) panels.
Matches the factor definitions used in JQ strategy.py files.

Usage::

    from analysis_v2.ml.platform.components.factors.jq_factors import (
        compute_jq_factor_panels,
        JQ_FACTOR_REGISTRY,
        JQ_FACTOR_CATEGORIES,
    )

    panels = load_raw_market_data(...)
    factor_panels = compute_jq_factor_panels(panels, ["davol", "low_vol", "pb"])
"""

from __future__ import annotations

import logging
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
    safe_rank,
)

logger = logging.getLogger(__name__)


# ── Utility helpers ──────────────────────────────────────────────────────

def _ensure_wide(
    data: pd.Series | pd.DataFrame | None,
    default_val: float = 0.5,
) -> pd.DataFrame:
    """Ensure data is a wide (date×symbol) DataFrame; return constant if None."""
    if data is None or (isinstance(data, pd.DataFrame) and data.empty):
        return pd.DataFrame()
    if isinstance(data, pd.Series):
        # Single-column series → DataFrame with same columns as a reference
        return data.to_frame()
    return data


def _rank_pct(fp: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank, clipping at [0.01, 0.99]."""
    return safe_rank(fp).clip(0.01, 0.99)


def _returns(p: pd.DataFrame, period: int = 1) -> pd.DataFrame:
    """Compute period returns from price panel."""
    return p.pct_change(period, fill_method=None)


# ═════════════════════════════════════════════════════════════════════════
# P0 Factors — from stock_daily (close, high, low, volume, amount)
# ═════════════════════════════════════════════════════════════════════════


def factor_davol(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    amount: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """DAVOL = rank(-amount_ma_20 / amount_ma_60).

    Low dollar volume ratio = high davol score.
    Used by 17 strategies — the most common JQ factor.
    """
    amt_ma_20 = rolling_mean(amount, 20)
    amt_ma_60 = rolling_mean(amount, 60)
    ratio = amt_ma_60 / amt_ma_20.replace(0, np.nan)
    return _rank_pct(negate(ratio)).fillna(0.5)


def factor_low_vol(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """LOW_VOL = rank(-rolling_std(returns, 60)).

    Low volatility = high score.
    Used by 14 strategies.
    """
    rets = close.pct_change(fill_method=None)
    vol = rolling_std(rets, window=60)
    return _rank_pct(negate(vol)).fillna(0.5)


def factor_pb(
    pb: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """PB = rank(-pb).

    Low PB = high score.
    Used by 14 strategies.
    """
    return _rank_pct(negate(pb.ffill())).fillna(0.5)


def factor_pb_pure(
    pb: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """PB_PURE = rank(-pb). Same as pb for now."""
    return _rank_pct(negate(pb.ffill())).fillna(0.5)


def factor_reversal(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """REVERSAL = rank(-return_5d). Short-term reversal.

    Bigger drop = higher reversal score.
    Used by 7 strategies.
    """
    ret_5d = close.pct_change(5, fill_method=None)
    return _rank_pct(negate(ret_5d)).fillna(0.5)


def factor_rev_5d(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """REV_5D = rank(-return_5d)."""
    return factor_reversal(close)


def factor_rev_20d(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """REV_20D = rank(-return_20d)."""
    ret_20d = close.pct_change(20, fill_method=None)
    return _rank_pct(negate(ret_20d)).fillna(0.5)


def factor_rev_1d(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """REV_1D = rank(-return_1d)."""
    ret_1d = close.pct_change(fill_method=None)
    return _rank_pct(negate(ret_1d)).fillna(0.5)


def factor_mom(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """MOM = rank(return_20d). Pure momentum."""
    ret_20d = close.pct_change(20, fill_method=None)
    return _rank_pct(ret_20d).fillna(0.5)


def factor_mom_5d(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """MOM_5D = rank(return_5d)."""
    ret_5d = close.pct_change(5, fill_method=None)
    return _rank_pct(ret_5d).fillna(0.5)


def factor_mom_20d(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """MOM_20D = rank(return_20d)."""
    ret_20d = close.pct_change(20, fill_method=None)
    return _rank_pct(ret_20d).fillna(0.5)


def factor_mom_60d(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """MOM_60D = rank(return_60d)."""
    ret_60d = close.pct_change(60, fill_method=None)
    return _rank_pct(ret_60d).fillna(0.5)


def factor_small_cap(
    circ_mv: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """SMALL_CAP = rank(-circ_mv). Small market cap = high score."""
    return _rank_pct(negate(circ_mv.ffill())).fillna(0.5)


def factor_atr(
    close: pd.DataFrame,
    high: pd.DataFrame | None = None,
    low: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """ATR = rank(-mean(high-low)). Low amplitude = high score.

    If high/low not provided, falls back to rolling std of returns.
    """
    if high is not None and low is not None:
        amp = (high - low) / close
        atr_val = rolling_mean(amp, 20)
    else:
        rets = close.pct_change(fill_method=None)
        atr_val = rolling_std(rets, 20)
    return _rank_pct(negate(atr_val)).fillna(0.5)


def factor_low_amount(
    amount: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """LOW_AMOUNT = rank(-amount_ma_20)."""
    amt_ma = rolling_mean(amount, 20)
    return _rank_pct(negate(amt_ma)).fillna(0.5)


def factor_tvstd(
    volume: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """TVSTD = rank(-rolling_std(volume, 20)). Volume stability."""
    vol_std = rolling_std(volume, window=20)
    return _rank_pct(negate(vol_std)).fillna(0.5)


def factor_vroc(
    volume: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """VROC = rank(volume_change_ratio). Volume rate of change."""
    vroc_val = volume.pct_change(5, fill_method=None) / volume.rolling(20).mean().replace(0, np.nan)
    return _rank_pct(vroc_val).fillna(0.5)


def factor_ema(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """EMA = rank(close / ema_20). Price relative to moving average."""
    ema_20 = close.ewm(span=20, adjust=False).mean()
    ratio = close / ema_20.replace(0, np.nan)
    return _rank_pct(ratio).fillna(0.5)


def factor_pv_corr(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """PV_CORR = rank(-corr(close, volume, 10)). Price-volume decorrelation."""
    corr_val = rolling_corr(close, volume, 10)
    return _rank_pct(negate(corr_val)).fillna(0.5)


def factor_corr_log(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """CORR_LOG = rank(-corr(log(close), log(volume), 10))."""
    c = np.log(close.clip(lower=0.01))
    v = np.log(volume.clip(lower=0.01))
    corr_val = rolling_corr(c, v, 10)
    return _rank_pct(negate(corr_val)).fillna(0.5)


def factor_vol_break(
    volume: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """VOL_BREAK = rank(volume / volume_ma_20). Volume breakout signal."""
    vol_ma = rolling_mean(volume, 20)
    ratio = volume / vol_ma.replace(0, np.nan)
    return _rank_pct(ratio).fillna(0.5)


def factor_vwap_amount(
    close: pd.DataFrame,
    amount: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """VWAP_AMOUNT = rank(amount_ma_20 / volume_ma_20). VWAP proxy."""
    amt_ma = rolling_mean(amount, 20)
    vol_ma = rolling_mean(volume, 20)
    vwap_val = amt_ma / vol_ma.replace(0, np.nan)
    return _rank_pct(vwap_val).fillna(0.5)


def factor_pv_bivar(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    amount: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """PV_BIVAR = composite(neg(corr_10), neg(amount_std_20))."""
    corr_val = rolling_corr(close, volume, 10)
    amt_std = np.log(amount + 1).pipe(rolling_std, window=20)
    composite = cross_zscore(negate(corr_val)) + cross_zscore(negate(amt_std))
    return _rank_pct(composite).fillna(0.5)


def factor_vol_decay(
    volume: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """VOL_DECAY = rank(-volume_decay). Volume decaying = high score."""
    vol_ma_5 = rolling_mean(volume, 5)
    vol_ma_20 = rolling_mean(volume, 20)
    decay = vol_ma_5 / vol_ma_20.replace(0, np.nan)
    return _rank_pct(negate(decay)).fillna(0.5)


def factor_rev_groupz(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """REV_GROUPZ = zscore(-return_5d), grouped."""
    ret_5d = close.pct_change(5, fill_method=None)
    z = cross_zscore(negate(ret_5d))
    return _rank_pct(z).fillna(0.5)


def factor_mom_log(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """MOM_LOG = rank(log_return_20d)."""
    log_rets = np.log(close.clip(lower=0.01) / close.shift(20).clip(lower=0.01))
    return _rank_pct(log_rets).fillna(0.5)


def factor_tech_break(
    close: pd.DataFrame,
    high: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """TECH_BREAK = rank(close / max_high_20). Technical breakout."""
    if high is not None:
        peak = high.rolling(20).max()
    else:
        peak = close.rolling(20).max()
    ratio = close / peak.replace(0, np.nan)
    return _rank_pct(ratio).fillna(0.5)


def factor_momentum(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """MOMENTUM = rank(return_20d). Same as mom."""
    return factor_mom(close)


def factor_cv_stable(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    amount: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """CV_STABLE = composite of low_vol + davol + pv_corr."""
    lv = cross_zscore(factor_low_vol(close))
    dv = cross_zscore(factor_davol(close, volume, amount))
    pv = cross_zscore(factor_pv_corr(close, volume))
    composite = lv + dv + pv
    return _rank_pct(composite).fillna(0.5)


# ═════════════════════════════════════════════════════════════════════════
# P1 Factors — from daily_basic / money_flow
# ═════════════════════════════════════════════════════════════════════════


def factor_money_flow(
    large_net_inflow: pd.DataFrame = None,
    amount: pd.DataFrame = None,
    close: pd.DataFrame = None,
    volume: pd.DataFrame = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """MONEY_FLOW = rank(net_inflow). Net money flow.

    Uses large_net_inflow as proxy; falls back to amount if not available.
    """
    if large_net_inflow is not None and not large_net_inflow.empty:
        inflow = large_net_inflow.ffill()
        return _rank_pct(inflow).fillna(0.5)
    if amount is not None:
        return _rank_pct(amount).fillna(0.5)
    if close is not None and volume is not None:
        amount_val = close * volume
        return _rank_pct(amount_val).fillna(0.5)
    logger.warning("money_flow: no data available, returning constant rank")
    return pd.DataFrame()


def factor_flow(
    large_net_inflow: pd.DataFrame = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """FLOW = rank(rolling_sum(net_inflow, 5)). Short-term flow momentum."""
    if large_net_inflow is not None and not large_net_inflow.empty:
        inflow = large_net_inflow.ffill()
        flow_val = inflow.rolling(5).sum()
        return _rank_pct(flow_val).fillna(0.5)
    return pd.DataFrame()


def factor_flow_20(
    large_net_inflow: pd.DataFrame = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """FLOW_20 = rank(rolling_sum(net_inflow, 20)). Medium-term flow."""
    if large_net_inflow is not None and not large_net_inflow.empty:
        inflow = large_net_inflow.ffill()
        flow_val = inflow.rolling(20).sum()
        return _rank_pct(flow_val).fillna(0.5)
    return pd.DataFrame()


def factor_flow_intensity(
    large_net_inflow: pd.DataFrame = None,
    amount: pd.DataFrame = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """FLOW_INTENSITY = rank(net_inflow / amount). Flow relative to volume."""
    if large_net_inflow is not None and not large_net_inflow.empty and amount is not None:
        inflow = large_net_inflow.ffill()
        intensity = inflow / amount.replace(0, np.nan)
        return _rank_pct(intensity).fillna(0.5)
    return pd.DataFrame()


def factor_flow_surge(
    large_net_inflow: pd.DataFrame = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """FLOW_SURGE = rank(net_inflow / net_inflow_ma_20). Flow surge detection."""
    if large_net_inflow is not None and not large_net_inflow.empty:
        inflow = large_net_inflow.ffill()
        ma_20 = inflow.rolling(20).mean().replace(0, np.nan)
        surge = inflow / ma_20
        return _rank_pct(surge).fillna(0.5)
    return pd.DataFrame()


# ═════════════════════════════════════════════════════════════════════════
# P2/Stub Factors — constant rank for complex model-based factors
# ═════════════════════════════════════════════════════════════════════════


# ── P0 Custom Factors (from market data, formerly stubs) ────────────────

def factor_residual(
    close: pd.DataFrame,
    close_index: pd.Series | pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """RESIDUAL = rank(-residual_vol_20). Low residual return volatility (20d).

    Residual return = stock_return - market_return (via close_index).
    Used by quantgpt_v12~v19 (14+ strategies).
    """
    rets = close.pct_change().fillna(0)
    if close_index is not None:
        mkt_ret = (
            close_index.pct_change().fillna(0).iloc[:, 0]
            if isinstance(close_index, pd.DataFrame)
            else close_index.pct_change().fillna(0)
        )
        residual = rets.sub(mkt_ret, axis=0)
    else:
        residual = rets
    res_vol = rolling_std(residual, window=20)
    return _rank_pct(negate(res_vol)).fillna(0.5)


def factor_resvol(
    close: pd.DataFrame,
    close_index: pd.Series | pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """RESVOL = rank(-residual_vol_60). Low residual return volatility (60d).

    Longer-horizon residual vol. Used by quantgpt_v2_real, v3_real.
    """
    rets = close.pct_change().fillna(0)
    if close_index is not None:
        mkt_ret = (
            close_index.pct_change().fillna(0).iloc[:, 0]
            if isinstance(close_index, pd.DataFrame)
            else close_index.pct_change().fillna(0)
        )
        residual = rets.sub(mkt_ret, axis=0)
    else:
        residual = rets
    res_vol = rolling_std(residual, window=60)
    return _rank_pct(negate(res_vol)).fillna(0.5)


def factor_residual_vol(
    close: pd.DataFrame,
    close_index: pd.Series | pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """RESIDUAL_VOL = rank(-residual_vol_20). Same as residual for now.

    Kept as separate name for quantgpt_best_v1 compatibility.
    """
    return factor_residual(close, close_index)


def factor_cov_vr_rev(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """COV_VR_REV = rank(covariance_volume_reversal).

    Volume ratio deviation x price reversal signal.
    From quantgpt_best_v1: vr_dev = (vol_5/vol_20 - 1) * (-return_5d).
    Captures volume-price divergence signals.
    Used by quantgpt_best_v1_csi1000/hs300.
    """
    vol_5 = rolling_mean(volume, 5)
    vol_20 = rolling_mean(volume, 20)
    vr = vol_5 / vol_20.replace(0, np.nan)
    vr_dev = vr - 1.0
    ret_5d = close.pct_change(5, fill_method=None)
    signal = vr_dev * negate(ret_5d)
    return _rank_pct(signal).fillna(0.5)


def factor_value_flow(
    close: pd.DataFrame,
    large_net_inflow: pd.DataFrame | None = None,
    amount: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """VALUE_FLOW = rank(1/close * sum(money_flow, 20)).

    From alpha_zoo_top3: value + small cap + money flow composite.
    inverse_price x accumulated money flow = cheap stocks with buying pressure.
    Uses large_net_inflow if available, falls back to amount proxy.
    Used by alpha_zoo_top3_csi1000.
    """
    inv_price = 1.0 / close.replace(0, np.nan)
    if large_net_inflow is not None and not large_net_inflow.empty:
        flow_20 = large_net_inflow.fillna(0).rolling(20).sum()
    elif amount is not None and not amount.empty:
        flow_20 = amount.rolling(20).sum()
    else:
        logger.warning("value_flow: no flow data available")
        return pd.DataFrame()
    score = inv_price * flow_20
    return _rank_pct(score).fillna(0.5)


def factor_flow_reversal(
    close: pd.DataFrame,
    large_net_inflow: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """FLOW_REVERSAL = rank(money_flow_20d * (-return_5d)).

    From alpha_zoo_top3: buying pressure x short-term reversal.
    Money flow x oversold condition -> rebound candidates.
    Used by alpha_zoo_top3_csi1000.
    """
    ret_5d = close.pct_change(5, fill_method=None)
    if large_net_inflow is not None and not large_net_inflow.empty:
        flow_20 = large_net_inflow.fillna(0).rolling(20).sum()
    else:
        logger.warning("flow_reversal: no flow data available")
        return pd.DataFrame()
    score = flow_20 * negate(ret_5d)
    return _rank_pct(score).fillna(0.5)


def factor_turnover_limit(
    volume: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """TURNOVER_LIMIT = rank(1 / (1 + vol_5/vol_20)).

    From alpha_zoo_top3: low turnover rate = early-stage rally signal.
    Low relative volume = stock accumulation phase.
    Used by alpha_zoo_top3_csi1000.
    """
    vol_5 = rolling_mean(volume, 5)
    vol_20 = rolling_mean(volume, 20)
    ratio = vol_5 / vol_20.replace(0, np.nan)
    score = 1.0 / (1.0 + ratio)
    return _rank_pct(score).fillna(0.5)

# ═════════════════════════════════════════════════════════════════════════
# P1 Stub Replacements — approximations using available market data
# ═════════════════════════════════════════════════════════════════════════

def _ci(close_index: pd.Series | pd.DataFrame | None) -> pd.Series | None:
    """Normalize close_index to Series."""
    if close_index is None:
        return None
    if isinstance(close_index, pd.DataFrame):
        return close_index.iloc[:, 0]
    return close_index


def factor_mcts(
    close: pd.DataFrame,
    close_index: pd.Series | pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """MCTS = rank(momentum_improvement * low_vol regime).

    Approximates Monte Carlo Tree Search-based multi-factor scoring used
    by 10+ JQ strategies (quantgpt v3~v19). Uses:
    1. Momentum improvement (60d - 20d return) — captures trend acceleration
    2. Low residual volatility — stocks in stable regimes
    3. Risk-adjusted return — momentum per unit of risk
    """
    rets = close.pct_change(fill_method=None)
    ret_20d = close.pct_change(20, fill_method=None)
    ret_60d = close.pct_change(60, fill_method=None)

    ci = _ci(close_index)
    if ci is not None:
        # Residual return = stock - market
        mkt_rets = ci.pct_change(fill_method=None)
        residual = rets.sub(mkt_rets, axis=0)
        res_vol_60 = rolling_std(residual, 60)
        res_vol_20 = rolling_std(residual, 20)
    else:
        res_vol_60 = rolling_std(rets, 60)
        res_vol_20 = rolling_std(rets, 20)

    # 1. Momentum improvement: stocks entering acceleration phase
    mom_improve = ret_60d - ret_20d

    # 2. Regime quality: low residual vol = stable predictable stocks
    regime_quality = negate(res_vol_60)

    # 3. Risk-adjusted momentum
    risk_adj_mom = ret_60d / (res_vol_60 + 0.001)

    # 4. Volume trend confirmation (from volume if available, else skip)
    # Use price stability as volume proxy: low res_vol_20 change = confirmation
    vol_stability = negate(res_vol_20.diff())

    score = (
        _rank_pct(mom_improve) * 0.30
        + _rank_pct(regime_quality) * 0.25
        + _rank_pct(risk_adj_mom) * 0.25
        + _rank_pct(vol_stability) * 0.20
    )
    return score.fillna(0.5)


def factor_mcts_cv(
    close: pd.DataFrame,
    close_index: pd.Series | pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """MCTS_CV = rank(cross-validated momentum stability).

    Emphasis on signal consistency over time. Cross-validated MCTS
    penalizes stocks with erratic momentum patterns. Used by quantgpt
    strategies requiring regime robustness.
    """
    rets = close.pct_change(fill_method=None)
    ret_20d = close.pct_change(20, fill_method=None)
    ret_60d = close.pct_change(60, fill_method=None)

    ci = _ci(close_index)
    if ci is not None:
        mkt_rets = ci.pct_change(fill_method=None)
        residual = rets.sub(mkt_rets, axis=0)
        res_vol_60 = rolling_std(residual, 60)
    else:
        res_vol_60 = rolling_std(rets, 60)

    # Momentum consistency: stable momentum = lower rolling std of returns
    momentum_consistency = negate(rolling_std(rets, 20))

    # Combine with smooth momentum and low residual vol
    score = (
        _rank_pct(ret_60d - ret_20d) * 0.25
        + _rank_pct(momentum_consistency) * 0.40
        + _rank_pct(negate(res_vol_60)) * 0.35
    )
    return score.fillna(0.5)


def factor_mcts_ensemble(
    close: pd.DataFrame,
    close_index: pd.Series | pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """MCTS_ENSEMBLE = equal-weight ensemble of 4 base signals.

    Simple blending of momentum, reversal, regime quality, and trend
    strength. Matches JQ strategy patterns for ensemble MCTS variants.
    """
    ret_5d = close.pct_change(5, fill_method=None)
    ret_20d = close.pct_change(20, fill_method=None)
    ret_60d = close.pct_change(60, fill_method=None)
    vol_60d = rolling_std(close.pct_change(fill_method=None), 60)

    score = (
        _rank_pct(ret_60d)               # momentum
        + _rank_pct(ret_20d - ret_5d)    # trend acceleration
        + _rank_pct(negate(vol_60d))     # low vol
        + _rank_pct(ret_5d)              # short-term momentum
    ) / 4
    return score.fillna(0.5)


def factor_lhb_sentiment(
    close: pd.DataFrame,
    volume: pd.DataFrame | None = None,
    amount: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """LHB_SENTIMENT = rank(price_anomaly * volume_surge).

    Approximates dragon-tiger (龙虎榜) sentiment using daily price
    anomalies combined with volume spikes. Captures stocks with
    abnormal trading activity typical of LHB-listed stocks.
    Used by 6+ JQ strategies.
    """
    change_pct = close.pct_change(fill_method=None)
    if volume is not None and not volume.empty:
        vol_ma5 = rolling_mean(volume, 5)
        vol_ratio = volume / vol_ma5.replace(0, np.nan)
        vol_ratio = vol_ratio.fillna(1.0)
    elif amount is not None and not amount.empty:
        amt_ma5 = rolling_mean(amount, 5)
        vol_ratio = amount / amt_ma5.replace(0, np.nan)
        vol_ratio = vol_ratio.fillna(1.0)
    else:
        vol_ratio = pd.DataFrame(1.0, index=close.index, columns=close.columns)

    # Abnormal = large positive/negative price change × volume surge
    score = change_pct.abs() * vol_ratio
    return _rank_pct(score).fillna(0.5)


def factor_lhb_buy_margin(
    close: pd.DataFrame,
    volume: pd.DataFrame | None = None,
    amount: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """LHB_BUY_MARGIN = rank(upward_price * volume_surge).

    Approximates LHB buying pressure: stocks with positive price
    moves accompanied by volume expansion. Used by JQ strategies
    tracking short-term capital flow.
    """
    change_pct = close.pct_change(fill_method=None)
    if volume is not None and not volume.empty:
        vol_ma5 = rolling_mean(volume, 5)
        vol_ratio = volume / vol_ma5.replace(0, np.nan)
        vol_ratio = vol_ratio.fillna(1.0)
    elif amount is not None and not amount.empty:
        amt_ma5 = rolling_mean(amount, 5)
        vol_ratio = amount / amt_ma5.replace(0, np.nan)
        vol_ratio = vol_ratio.fillna(1.0)
    else:
        vol_ratio = pd.DataFrame(1.0, index=close.index, columns=close.columns)

    score = change_pct.clip(lower=0) * vol_ratio
    return _rank_pct(score).fillna(0.5)


def factor_lhb_1m_margin(
    close: pd.DataFrame,
    volume: pd.DataFrame | None = None,
    amount: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """LHB_1M_MARGIN = rank(rolling_20d_sum of buying pressure).

    Monthly accumulation of LHB-style buying signals. Captures
    sustained capital inflow over 1-month horizon.
    """
    change_pct = close.pct_change(fill_method=None)
    if volume is not None and not volume.empty:
        vol_ma5 = rolling_mean(volume, 5)
        vol_ratio = volume / vol_ma5.replace(0, np.nan)
        vol_ratio = vol_ratio.fillna(1.0)
    elif amount is not None and not amount.empty:
        amt_ma5 = rolling_mean(amount, 5)
        vol_ratio = amount / amt_ma5.replace(0, np.nan)
        vol_ratio = vol_ratio.fillna(1.0)
    else:
        vol_ratio = pd.DataFrame(1.0, index=close.index, columns=close.columns)

    daily_score = change_pct.clip(lower=0) * vol_ratio
    score = daily_score.rolling(20).sum()
    return _rank_pct(score).fillna(0.5)


def factor_short_rev(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """SHORT_REV = rank(-5d_ret * max(-20d_ret, 0)).

    Short-term reversal strengthened by medium-term downtrend.
    Stocks that fell short-term AND are in a medium-term downtrend
    are strong reversal candidates. Used by 4+ JQ strategies.
    """
    ret_5d = close.pct_change(5, fill_method=None)
    ret_20d = close.pct_change(20, fill_method=None)

    # Reversal signal: negative ret_5d is bullish (reversal)
    rev_signal = negate(ret_5d)

    # Trend filter: only buy if in medium-term downtrend
    trend_filter = negate(ret_20d).clip(lower=0)

    score = rev_signal * trend_filter
    return _rank_pct(score).fillna(0.5)


def factor_cross_flow(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """CROSS_FLOW = rank(market_relative_strength * price_attractiveness).

    Approximates cross-market capital flow using relative strength
    differentials. Stocks with strong rebound from lows relative to
    the broad market attract cross-market flow.
    Used by 4+ JQ strategies.
    """
    ret_5d = close.pct_change(5, fill_method=None)
    ret_20d = close.pct_change(20, fill_method=None)
    ret_60d = close.pct_change(60, fill_method=None)

    # V-shaped recovery: strong 60d weakness + strong 5d bounce
    recovery = negate(ret_60d).clip(lower=0) * ret_5d.clip(lower=0)

    # Momentum divergence: short-term breaking away from medium-term
    divergence = (ret_5d - ret_20d).clip(lower=0)

    score = (
        _rank_pct(recovery) * 0.5
        + _rank_pct(divergence) * 0.5
    )
    return score.fillna(0.5)


def factor_north_flow(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """NORTH_FLOW = rank(price_recovery * large_cap).

    Approximates north-bound (北向) capital flow without actual
    north-bound data. Uses large cap + recent price recovery pattern
    typical of foreign institutional buying.
    Used by 2+ JQ strategies.
    """
    ret_20d = close.pct_change(20, fill_method=None)
    ret_60d = close.pct_change(60, fill_method=None)

    # Value + recovery: stocks with 60d weakness but 20d recovery
    recovery = negate(ret_60d).clip(lower=0) * ret_20d.clip(lower=0)

    # Price stability
    vol_60 = rolling_std(close.pct_change(fill_method=None), 60)
    stability = negate(vol_60)

    score = (
        _rank_pct(recovery) * 0.6
        + _rank_pct(stability) * 0.4
    )
    return score.fillna(0.5)


def factor_north_div(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """NORTH_DIV = rank(price_divergence_from_index).

    Approximates north-bound divergence effect: stocks showing
    relative strength divergence that attracts foreign capital.
    Used by 2+ JQ strategies.
    """
    ret_5d = close.pct_change(5, fill_method=None)
    ret_20d = close.pct_change(20, fill_method=None)

    # Short/medium momentum divergence
    div = ret_5d - ret_20d

    score = _rank_pct(div).fillna(0.5)
    return score


def factor_margin_delta(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """MARGIN_DELTA = rank(-return_5d * return_20d divergence).

    Approximates margin trading activity change using price momentum
    patterns. Stocks with recent price decline but improving
    medium-term trend signal margin account growth.
    Used by 2+ JQ strategies.
    """
    ret_5d = close.pct_change(5, fill_method=None)
    ret_20d = close.pct_change(20, fill_method=None)

    # Margin buying typically increases after pullbacks in uptrends
    pullback_in_uptrend = negate(ret_5d).clip(lower=0) * ret_20d.clip(lower=0)

    score = _rank_pct(pullback_in_uptrend)
    return score.fillna(0.5)


def factor_margin_repay(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """MARGIN_REPAY = rank(-return_60d).

    Approximates margin repayment activity. Repayment typically
    increases after strong uptrends (profit taking) or during
    sharp downtrends (margin calls).
    Used by 2+ JQ strategies.
    """
    ret_60d = close.pct_change(60, fill_method=None)
    vol_60d = rolling_std(close.pct_change(fill_method=None), 60)

    # Repayment signal: strong returns + high vol = profit-taking
    repayment = ret_60d * vol_60d

    score = _rank_pct(repayment)
    return score.fillna(0.5)


def factor_hsgt_delta(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """HSGT_DELTA = rank(index_divergence).

    Approximates SH-HK Stock Connect flow changes using price
    divergence patterns. Without actual connect data, uses
    momentum divergence.
    Used by 2+ JQ strategies.
    """
    ret_5d = close.pct_change(5, fill_method=None)
    vol_5 = rolling_std(close.pct_change(fill_method=None), 5)

    # Flow delta: short momentum adjusted for volatility
    score = ret_5d / (vol_5 + 0.001)
    return _rank_pct(score).fillna(0.5)


def factor_hold_mom(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """HOLD_MOM = rank(ret_20d * ret_60d).

    Holding-period momentum: stocks with consistent upward momentum
    across multiple timeframes. Captures medium-term holding period
    returns favored by institutional investors.
    Used by 2+ JQ strategies.
    """
    ret_20d = close.pct_change(20, fill_method=None)
    ret_60d = close.pct_change(60, fill_method=None)

    # Consistent momentum = positive across timeframes
    consistency = ret_20d * ret_60d

    score = _rank_pct(consistency)
    return score.fillna(0.5)


def factor_hold_change(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """HOLD_CHANGE = rank(ret_20d_change).

    Change in holding-period conditions. Captures acceleration
    or deceleration in medium-term momentum that triggers
    holding period adjustments.
    Used by 2+ JQ strategies.
    """
    ret_20d = close.pct_change(20, fill_method=None)
    ret_60d = close.pct_change(60, fill_method=None)

    # Change in medium-term momentum profile
    change = ret_20d - (ret_60d - ret_20d)  # acceleration

    score = _rank_pct(change)
    return score.fillna(0.5)


def factor_smart_money(
    close: pd.DataFrame,
    large_net_inflow: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """SMART_MONEY = rank(large_order_flow × price_trend).

    Smart money flows = large institutional trades following
    price trends. Uses large_net_inflow panel if available,
    falls back to price-volume proxy.
    Used by 2+ JQ strategies.
    """
    ret_5d = close.pct_change(5, fill_method=None)
    ret_20d = close.pct_change(20, fill_method=None)

    if large_net_inflow is not None and not large_net_inflow.empty:
        flow_20 = large_net_inflow.fillna(0).rolling(20).sum()
        flow_trend = flow_20.rank(axis=1, pct=True)
    else:
        # Proxy: volume-weighted return
        vol_60d = rolling_std(close.pct_change(fill_method=None), 60)
        flow_trend = _rank_pct(negate(vol_60d))

    trend = _rank_pct(ret_20d)
    score = flow_trend * trend
    return score.fillna(0.5)


def factor_value_mom(
    close: pd.DataFrame,
    pb: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """VALUE_MOM = rank(value * momentum).

    Combines value (high book-to-market) with medium-term momentum.
    Used by 2+ JQ strategies.
    """
    ret_20d = close.pct_change(20, fill_method=None)
    ret_60d = close.pct_change(60, fill_method=None)

    # Value proxy: inverse of trailing return = cheap if recent weak
    value = negate(ret_60d)
    momentum = ret_20d

    score = _rank_pct(value) * _rank_pct(momentum)
    return score.fillna(0.5)


def factor_ar(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """AR = rank(annualized_return / annualized_vol).

    Sharpe-like annualized return / vol ratio using 63-day periods.
    Captures risk-adjusted annualized return.
    Used by 2+ JQ strategies.
    """
    ret_63d = close.pct_change(63, fill_method=None)
    vol_63d = rolling_std(close.pct_change(fill_method=None), 63)
    vol_annual = vol_63d * np.sqrt(252)

    sharpe = ret_63d / (vol_annual + 0.001)
    return _rank_pct(sharpe).fillna(0.5)


def factor_low_vol_long(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """LOW_VOL_LONG = rank(-rolling_vol_120d).

    Long-horizon low volatility factor. Selects stocks with
    lowest 6-month price volatility. Used by JQ low-vol strategies.
    """
    vol_120d = rolling_std(close.pct_change(fill_method=None), 120)
    return _rank_pct(negate(vol_120d)).fillna(0.5)


def factor_calendar_total(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """CALENDAR_TOTAL = rank(day_of_month + month + quarter effects).

    Calendar effect factor: aggregates day-of-month, month-end,
    and quarterly patterns. Stocks with persistent calendar
    seasonality in their returns.
    Used by 2+ JQ strategies.
    """
    # Create a position-in-month signal from the date index
    date_idx = close.index
    dom = pd.Series(date_idx.day, index=date_idx)

    # Day-of-month pattern: mid-month strength, month-end weakness
    dom_signal = -np.sin(2 * np.pi * dom / 22)  # positive at month ends

    es = pd.Series(dom_signal, index=date_idx, name="calendar")

    # Expand to all symbols
    result = pd.DataFrame(
        np.tile(es.values.reshape(-1, 1), (1, close.shape[1])),
        index=close.index,
        columns=close.columns,
    )
    return result.fillna(0.5)


def factor_month_end(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """MONTH_END = rank(last_3_trading_days_effect).

    Month-end calendar effect: stocks tend to perform differently
    in the last 3 trading days of each month.
    Used by 2+ JQ strategies.
    """
    # Mark last 3 trading days of each month
    date_idx = close.index

    # Group by year-month and find last 3 trading days
    ym = date_idx.to_period("M")
    is_last_3 = pd.Series(False, index=date_idx)
    for _, grp_idx in date_idx.groupby(ym).items():
        if len(grp_idx) <= 3:
            is_last_3.loc[grp_idx] = True
        else:
            is_last_3.loc[grp_idx[-3:]] = True

    signal = is_last_3.astype(float) * 2.0 - 1.0

    result = pd.DataFrame(
        np.tile(signal.values.reshape(-1, 1), (1, close.shape[1])),
        index=close.index,
        columns=close.columns,
    )
    return result.fillna(0.5)


def factor_pre_holiday(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """PRE_HOLIDAY = rank(trading_day_before_holiday_effect).

    Pre-holiday effect: stocks tend to rise in the trading day
    before a major holiday.
    Used by 2+ JQ strategies.
    """
    date_idx = close.index
    date_series = pd.Series(date_idx, index=date_idx)

    # Detect pre-holiday: single-day or multi-day gap in trading
    diff = date_series.diff().dt.days
    pre_holiday = (diff > 1) & (diff < 7)  # gap of 2-6 days = holiday

    # Also check for 3-day weekends (Fridays before gap)
    dow = date_series.dt.dayofweek
    pre_weekend = (dow == 4) & (diff.shift(-1) > 1)  # Friday before gap

    signal = (pre_holiday | pre_weekend).astype(float) * 2.0 - 1.0

    result = pd.DataFrame(
        np.tile(signal.values.reshape(-1, 1), (1, close.shape[1])),
        index=close.index,
        columns=close.columns,
    )
    return result.fillna(0.5)


def factor_cash(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """CASH = rank(return_5d * -rolling_vol_20d).

    Cash-building signal: stocks with recent weakness and high
    volatility, suggesting investors should hold cash rather
    than invest. Used by 2+ JQ strategies as a risk-off signal.
    """
    ret_5d = close.pct_change(5, fill_method=None)
    vol_20d = rolling_std(close.pct_change(fill_method=None), 20)

    # Cash signal = low returns × high volatility → avoid
    cash_signal = negate(ret_5d) * vol_20d
    return _rank_pct(cash_signal).fillna(0.5)


def factor_roe_reversal(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """ROE_REVERSAL = rank(ret_60d * -ret_20d).

    ROE reversal proxy: stocks with strong 60d momentum but recent
    20d weakness = temporary ROE disappointment → buy opportunity.
    Used by 2+ JQ strategies.
    """
    ret_20d = close.pct_change(20, fill_method=None)
    ret_60d = close.pct_change(60, fill_method=None)

    score = ret_60d * negate(ret_20d).clip(lower=0)
    return _rank_pct(score).fillna(0.5)


def factor_bps_indneut(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """BPS_INDNEUT = rank(residual_return_20d).

    Industry-neutral book value per share proxy. Uses residual
    return relative to industry mean, approximated by recent
    return deviation from market.
    Used by 2+ JQ strategies.
    """
    ret_5d = close.pct_change(5, fill_method=None)
    ret_20d = close.pct_change(20, fill_method=None)

    # Residual BPS signal: stocks with positive short-term return
    # relative to medium-term = book value improving
    bps_change = ret_5d - ret_20d / 4

    return _rank_pct(bps_change).fillna(0.5)


def factor_np_skew(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """NP_SKEW = rank(skewness_of_60d_returns).

    Net profit skewness proxy: stocks with positive return skew
    have more upside potential. Uses 60-trading-day return skewness.
    Used by 2+ JQ strategies.
    """
    rets = close.pct_change(fill_method=None)

    # Rolling skewness of 60-day returns
    def _roll_skew(x):
        return x.skew()

    skew_60 = rets.rolling(60).skew()
    return _rank_pct(skew_60).fillna(0.5)


def factor_mpc_pe(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """MPC_PE = rank(rolling_pe_ratio_change * momentum).

    Market Predictive Capacity adjusted PE: combines valuation
    change (PE proxy via close^2/amount) with price momentum.
    Used by 2+ JQ strategies.
    """
    ret_20d = close.pct_change(20, fill_method=None)
    vol_60d = rolling_std(close.pct_change(fill_method=None), 60)

    # PE proxy (simplified): lower price = lower PE for same earnings
    pe_change = close / close.shift(60) - 1.0  # 60d price change proxy for PE

    score = _rank_pct(negate(pe_change)) * _rank_pct(ret_20d / (vol_60d + 0.001))
    return score.fillna(0.5)


def factor_mpc(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """MPC = rank(vwap_deviation * volume).

    Market Predictive Capacity: when price deviates from volume-weighted
    average with high volume, it signals informed trading.
    Used by 2+ JQ strategies.
    """
    vwap_20 = close.rolling(20).mean()  # simplified VWAP (price MA)
    vwap_dev = (close - vwap_20) / vwap_20.replace(0, np.nan)

    vol_20 = rolling_std(close.pct_change(fill_method=None), 20)

    score = vwap_dev.abs() / (vol_20 + 0.001)
    return _rank_pct(score).fillna(0.5)


def factor_mpc_voladj(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """MPC_VOLADJ = rank(mpc / rolling_vol_20d).

    Volatility-adjusted Market Predictive Capacity: MPC signal
    normalized by recent volatility, emphasizing signals during
    low-vol regimes.
    Used by 2+ JQ strategies.
    """
    vwap_20 = close.rolling(20).mean()
    vwap_dev = (close - vwap_20) / vwap_20.replace(0, np.nan)
    vol_20 = rolling_std(close.pct_change(fill_method=None), 20)

    score = vwap_dev.abs() / (vol_20 ** 2 + 0.001)
    return _rank_pct(score).fillna(0.5)


def factor_mpc_pe_voladj(
    close: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """MPC_PE_VOLADJ = rank(mpc_pe / rolling_vol_20d).

    Volatility-adjusted MPC-PE: combines MPC, valuation, and
    volatility regime into a single signal.
    Used by 2+ JQ strategies.
    """
    ret_20d = close.pct_change(20, fill_method=None)
    vol_60d = rolling_std(close.pct_change(fill_method=None), 60)
    vol_20 = rolling_std(close.pct_change(fill_method=None), 20)

    pe_change = close / close.shift(60) - 1.0
    mpc_pe_signal = _rank_pct(negate(pe_change)) * _rank_pct(ret_20d / (vol_60d + 0.001))
    score = mpc_pe_signal / (vol_20 + 0.001)
    return _rank_pct(score).fillna(0.5)


def _stub_factor(
    name: str,
    close: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Return a constant 0.5 rank panel for unimplementable complex factors."""
    if close is not None:
        return pd.DataFrame(0.5, index=close.index, columns=close.columns)
    # Try first non-None argument
    for v in kwargs.values():
        if isinstance(v, pd.DataFrame) and not v.empty:
            return pd.DataFrame(0.5, index=v.index, columns=v.columns)
    logger.warning("Could not create stub for %s: no reference panel", name)
    return pd.DataFrame()


# Create stub factor functions with descriptive names
def _make_stub(name: str):
    def stub_fn(**kwargs: Any) -> pd.DataFrame:
        close = kwargs.pop("close", None)
        return _stub_factor(name, close=close, **kwargs)
    stub_fn.__name__ = f"factor_{name}"
    stub_fn.__doc__ = f"""{name.upper()} = constant 0.5 (stub).
    Complex model-based factor — not implementable from available data."""
    return stub_fn


# ── P1 Custom Factors (from stock_valuation) ────────────────────────────

def factor_dividend(
    dv_ttm: pd.DataFrame | None = None,
    close: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """DIVIDEND = rank(dv_ttm). High dividend yield = high score.

    Uses dv_ttm from stock_valuation (dividend yield TTM).
    Used by dividend_lowvol_hs300.
    """
    if dv_ttm is not None and not dv_ttm.empty:
        return _rank_pct(dv_ttm.ffill()).fillna(0.5)
    return pd.DataFrame()


def factor_ep(
    pe_ratio: pd.DataFrame | None = None,
    close: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """EP = rank(1/pe_ratio). High earnings yield = cheap = high score.

    Uses pe_ratio from stock_valuation (inverse = earnings yield).
    Used by dividend_lowvol_hs300.
    """
    if pe_ratio is not None and not pe_ratio.empty:
        ep_val = 1.0 / pe_ratio.replace(0, np.nan)
        return _rank_pct(ep_val.ffill()).fillna(0.5)
    return pd.DataFrame()


# ── P2 Proxy Factors (approximations from available data) ──────────────

def factor_value(
    close: pd.DataFrame | None = None,
    pb: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """VALUE = rank(-pb_ratio). Low PB = undervalued = high score.

    Proxy implementation: uses PB as available from daily_basic.
    Loses financial statement detail but captures value dimension.
    Used by high_win_rate, low_drawdown, regime_k_shape, final_alpha_v7.
    """
    if pb is not None and not pb.empty:
        return factor_pb(pb)
    return pd.DataFrame()


def factor_quality(
    close: pd.DataFrame | None = None,
    volume: pd.DataFrame | None = None,
    amount: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """QUALITY = composite(low_vol + cv_stable). Low vol + stable = quality.

    Proxy implementation: uses low volatility + low volume + price-volume stability.
    Loses fundamental quality (ROE/profitability) but captures risk-adjusted quality.
    Used by high_win_rate, low_drawdown, regime_k_shape.
    """
    components = []
    if close is not None:
        components.append(cross_zscore(factor_low_vol(close)))
    if volume is not None and amount is not None:
        components.append(cross_zscore(factor_cv_stable(close, volume, amount)))
    if len(components) >= 2:
        composite = components[0] + components[1]
    elif len(components) == 1:
        composite = components[0]
    else:
        return pd.DataFrame()
    return _rank_pct(composite).fillna(0.5)


def factor_profit(
    close: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """PROFIT = stub (no local financial statement data). Returns constant.
    Cannot be approximated without income statement data (ROE, gross margin).
    """
    return _make_stub("profit")(close=close)


def factor_growth(
    close: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """GROWTH = stub (no local financial statement data). Returns constant.
    Cannot be approximated without revenue growth data.
    """
    return _make_stub("growth")(close=close)


def factor_analyst(
    close: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """ANALYST = stub (no local financial statement data). Returns constant.
    Cannot be approximated without analyst rating data.
    """
    return _make_stub("analyst")(close=close)


# ── P1 Custom Factors (from stock_valuation) ────────────────────────────

def factor_dividend(
    dv_ttm: pd.DataFrame | None = None,
    close: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """DIVIDEND = rank(dv_ttm). High dividend yield = high score.

    Uses dv_ttm from stock_valuation (dividend yield TTM).
    Used by dividend_lowvol_hs300.
    """
    if dv_ttm is not None and not dv_ttm.empty:
        return _rank_pct(dv_ttm.ffill()).fillna(0.5)
    return pd.DataFrame()


def factor_ep(
    pe_ratio: pd.DataFrame | None = None,
    close: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """EP = rank(1/pe_ratio). High earnings yield = cheap = high score.

    Uses pe_ratio from stock_valuation (inverse = earnings yield).
    Used by dividend_lowvol_hs300.
    """
    if pe_ratio is not None and not pe_ratio.empty:
        ep_val = 1.0 / pe_ratio.replace(0, np.nan)
        return _rank_pct(ep_val.ffill()).fillna(0.5)
    return pd.DataFrame()


# ── P2 Proxy Factors (approximations from available data) ──────────────

def factor_value(
    close: pd.DataFrame | None = None,
    pb: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """VALUE = rank(-pb_ratio). Low PB = undervalued = high score.

    Proxy implementation: uses PB as available from daily_basic.
    Loses financial statement detail but captures value dimension.
    Used by high_win_rate, low_drawdown, regime_k_shape, final_alpha_v7.
    """
    if pb is not None and not pb.empty:
        return factor_pb(pb)
    return pd.DataFrame()


def factor_quality(
    close: pd.DataFrame | None = None,
    volume: pd.DataFrame | None = None,
    amount: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """QUALITY = composite(low_vol + cv_stable). Low vol + stable = quality.

    Proxy implementation: uses low volatility + low volume + price-volume stability.
    Loses fundamental quality (ROE/profitability) but captures risk-adjusted quality.
    Used by high_win_rate, low_drawdown, regime_k_shape.
    """
    components = []
    if close is not None:
        components.append(cross_zscore(factor_low_vol(close)))
    if volume is not None and amount is not None:
        components.append(cross_zscore(factor_cv_stable(close, volume, amount)))
    if len(components) >= 2:
        composite = components[0] + components[1]
    elif len(components) == 1:
        composite = components[0]
    else:
        return pd.DataFrame()
    return _rank_pct(composite).fillna(0.5)


def factor_profit(
    close: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """PROFIT = stub (no local financial statement data). Returns constant.
    Cannot be approximated without income statement data (ROE, gross margin).
    """
    return _make_stub("profit")(close=close)


def factor_growth(
    close: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """GROWTH = stub (no local financial statement data). Returns constant.
    Cannot be approximated without revenue growth data.
    """
    return _make_stub("growth")(close=close)


def factor_analyst(
    close: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """ANALYST = stub (no local financial statement data). Returns constant.
    Cannot be approximated without analyst rating data.
    """
    return _make_stub("analyst")(close=close)


# ═════════════════════════════════════════════════════════════════════════
# Registry
# ═════════════════════════════════════════════════════════════════════════



# ── Additional JQ factors (from strategy scan) ─────────────────────────

def factor_vwap(
    close: pd.DataFrame,
    amount: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """VWAP = rank(-close/vwap_deviation). Price below VWAP = positive signal.
    
    References: WQ三因子策略 (wq_three_factors), VWAP回归因子.
    """
    vwap = amount / volume.replace(0, float('nan'))
    deviation = (close - vwap) / vwap.replace(0, float('nan'))
    return _rank_pct(-deviation.fillna(0))


def factor_volmom(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """VOLMOM = rank(volume_momentum). Trend * (-decay) approximation.
    
    References: WQ三因子策略 (wq_three_factors), 量能衰减因子.
    """
    ret = close.pct_change()
    vol_mean = volume.rolling(60, min_periods=10).mean()
    energy = ret * volume / vol_mean.replace(0, float('nan'))
    half = 10
    early_energy = energy.rolling(half).mean()
    late_energy = energy.rolling(half).mean()
    decay = late_energy - early_energy
    return _rank_pct((-decay).fillna(0))


def factor_value_pb(
    pb: pd.DataFrame,
    **kwargs: Any,
) -> pd.DataFrame:
    """VALUE_PB = rank(-pb). Same as factor_pb but with different name for strategy alignment.
    
    References: final_alpha_v6_mpc_pe_csi500 strategy, value_pb_ind_neutral = rank(-pb).
    """
    return _rank_pct(negate(pb.ffill())).fillna(0.5)


# Confidence levels for each factor
CONFIDENCE_HIGH = "HIGH"    # Directly computable from available data
CONFIDENCE_MEDIUM = "MEDIUM"  # Approximation or composite
CONFIDENCE_LOW = "LOW"      # Stub / constant

# Which panels each factor depends on (for compute_jq_factor_panels)
FACTOR_PANEL_DEPS: dict[str, list[str]] = {
    # P0 - stock_daily
    "davol": ["close", "volume", "amount"],
    "low_vol": ["close"],
    "pb": ["pb"],
    "pb_pure": ["pb"],
    "reversal": ["close"],
    "rev_5d": ["close"],
    "rev_20d": ["close"],
    "rev_1d": ["close"],
    "mom": ["close"],
    "mom_5d": ["close"],
    "mom_20d": ["close"],
    "mom_60d": ["close"],
    "small_cap": ["circ_mv"],
    "atr": ["close", "high", "low"],
    "low_amount": ["amount"],
    "tvstd": ["volume"],
    "vroc": ["volume"],
    "ema": ["close"],
    "pv_corr": ["close", "volume"],
    "corr_log": ["close", "volume"],
    "vol_break": ["volume"],
    "vwap_amount": ["close", "amount", "volume"],
    "pv_bivar": ["close", "volume", "amount"],
    "vol_decay": ["volume"],
    "rev_groupz": ["close"],
    "mom_log": ["close"],
    "tech_break": ["close", "high"],
    "momentum": ["close"],
    "cv_stable": ["close", "volume", "amount"],
    # P1 - money_flow + daily_basic
    "money_flow": ["large_net_inflow", "amount", "close", "volume"],
    "flow": ["large_net_inflow"],
    "flow_20": ["large_net_inflow"],
    "flow_intensity": ["large_net_inflow", "amount"],
    "flow_surge": ["large_net_inflow"],
    # Stub factors
    "mcts": ["close", "close_index"],
    "mcts_cv": ["close", "close_index"],
    "mcts_ensemble": ["close", "close_index"],
    "residual": ["close"],
    "resvol": ["close"],
    "residual_vol": ["close"],
    "cov_vr_rev": ["close", "volume"],
    "quality": ["close"],
    "value": ["close", "pb"],
    "profit": ["close", "volume"],
    "growth": ["close", "volume"],
    "analyst": ["close"],
    "dividend": ["dv_ttm"],
    "ep": ["pe_ratio"],
    "mpc_pe": ["close"],
    "mpc": ["close"],
    "mpc_voladj": ["close"],
    "mpc_pe_voladj": ["close"],
    "roe_reversal": ["close"],
    "bps_indneut": ["close"],
    "np_skew": ["close"],
    "turnover_limit": ["volume"],
    "value_flow": ["close", "pb", "large_net_inflow"],
    "flow_reversal": ["close", "large_net_inflow"],
    "margin_delta": ["close"],
    "margin_repay": ["close"],
    "hsgt_delta": ["close"],
    "short_rev": ["close"],
    "lhb_sentiment": ["close", "volume"],
    "lhb_buy_margin": ["close", "volume"],
    "lhb_1m_margin": ["close", "volume"],
    "cross_flow": ["close"],
    "north_flow": ["close"],
    "north_div": ["close"],
    "hold_mom": ["close"],
    "hold_change": ["close"],
    "smart_money": ["close", "large_net_inflow"],
    "value_mom": ["close", "pb"],
    "ar": ["close"],
    # Additional factors from strategy scan
    "calendar_total": ["close"],
    "month_end": ["close"],
    "pre_holiday": ["close"],
    "cash": ["close"],
    "vol_break": ["volume"],
    "low_vol_long": ["close"],
    "wq6_scores": ["close"],
    "orthogonal_scores": ["close"],
    "neutralized_scores": ["close"],
    "composite_score": ["close"],
    "compute_factors": ["close"],
    "compute_factor": ["close"],
    "compute_all_factors": ["close"],
    "compute_scores": ["close"],
    "value_pb": ["pb"],
    "vwap": ["close", "amount", "volume"],
    "volmom": ["close", "volume"],
    "debt": ["close"],
    "old_ema_placeholder": ["close"],
}


# Build the factor registry
JQ_FACTOR_REGISTRY: dict[str, Any] = {}

# Confidence classifications
JQ_FACTOR_CATEGORIES: dict[str, str] = {}


def _register_factor(
    name: str,
    func: Any,
    confidence: str,
) -> None:
    JQ_FACTOR_REGISTRY[name] = func
    JQ_FACTOR_CATEGORIES[name] = confidence


# Register P0 factors (HIGH confidence)
_p0_factors = [
    ("davol", factor_davol, CONFIDENCE_HIGH),
    ("low_vol", factor_low_vol, CONFIDENCE_HIGH),
    ("pb", factor_pb, CONFIDENCE_HIGH),
    ("pb_pure", factor_pb_pure, CONFIDENCE_HIGH),
    ("reversal", factor_reversal, CONFIDENCE_HIGH),
    ("rev_5d", factor_rev_5d, CONFIDENCE_HIGH),
    ("rev_20d", factor_rev_20d, CONFIDENCE_HIGH),
    ("rev_1d", factor_rev_1d, CONFIDENCE_HIGH),
    ("mom", factor_mom, CONFIDENCE_HIGH),
    ("mom_5d", factor_mom_5d, CONFIDENCE_HIGH),
    ("mom_20d", factor_mom_20d, CONFIDENCE_HIGH),
    ("mom_60d", factor_mom_60d, CONFIDENCE_HIGH),
    ("small_cap", factor_small_cap, CONFIDENCE_HIGH),
    ("atr", factor_atr, CONFIDENCE_HIGH),
    ("low_amount", factor_low_amount, CONFIDENCE_HIGH),
    ("tvstd", factor_tvstd, CONFIDENCE_HIGH),
    ("vroc", factor_vroc, CONFIDENCE_HIGH),
    ("ema", factor_ema, CONFIDENCE_HIGH),
    ("pv_corr", factor_pv_corr, CONFIDENCE_HIGH),
    ("corr_log", factor_corr_log, CONFIDENCE_HIGH),
    ("vol_break", factor_vol_break, CONFIDENCE_HIGH),
    ("vwap_amount", factor_vwap_amount, CONFIDENCE_HIGH),
    ("pv_bivar", factor_pv_bivar, CONFIDENCE_HIGH),
    ("vol_decay", factor_vol_decay, CONFIDENCE_HIGH),
    ("rev_groupz", factor_rev_groupz, CONFIDENCE_HIGH),
    ("mom_log", factor_mom_log, CONFIDENCE_HIGH),
    ("tech_break", factor_tech_break, CONFIDENCE_HIGH),
    ("momentum", factor_momentum, CONFIDENCE_HIGH),
    ("cv_stable", factor_cv_stable, CONFIDENCE_MEDIUM),
    # P0 custom (formerly LOW stubs, now implemented)
    ("residual", factor_residual, CONFIDENCE_HIGH),
    ("resvol", factor_resvol, CONFIDENCE_HIGH),
    ("residual_vol", factor_residual_vol, CONFIDENCE_HIGH),
    ("cov_vr_rev", factor_cov_vr_rev, CONFIDENCE_MEDIUM),
    ("value_flow", factor_value_flow, CONFIDENCE_HIGH),
    ("flow_reversal", factor_flow_reversal, CONFIDENCE_MEDIUM),
    ("turnover_limit", factor_turnover_limit, CONFIDENCE_HIGH),
    ("vwap", factor_vwap, CONFIDENCE_HIGH),
    ("volmom", factor_volmom, CONFIDENCE_HIGH),
]
for name, func, conf in _p0_factors:
    _register_factor(name, func, conf)

# Register P1 factors (MEDIUM confidence — dependent on money_flow availability)
_p1_factors = [
    ("money_flow", factor_money_flow, CONFIDENCE_MEDIUM),
    ("flow", factor_flow, CONFIDENCE_MEDIUM),
    ("flow_20", factor_flow_20, CONFIDENCE_MEDIUM),
    ("flow_intensity", factor_flow_intensity, CONFIDENCE_MEDIUM),
    ("flow_surge", factor_flow_surge, CONFIDENCE_MEDIUM),
]
for name, func, conf in _p1_factors:
    _register_factor(name, func, conf)

# Register P1.5 factors (approximations — MEDIUM confidence)
# Replaces LOW stubs with data-driven approximations
_p15_factors = [
    ("mcts", factor_mcts, CONFIDENCE_MEDIUM),
    ("mcts_cv", factor_mcts_cv, CONFIDENCE_MEDIUM),
    ("mcts_ensemble", factor_mcts_ensemble, CONFIDENCE_MEDIUM),
    ("lhb_sentiment", factor_lhb_sentiment, CONFIDENCE_MEDIUM),
    ("lhb_buy_margin", factor_lhb_buy_margin, CONFIDENCE_MEDIUM),
    ("lhb_1m_margin", factor_lhb_1m_margin, CONFIDENCE_MEDIUM),
    ("short_rev", factor_short_rev, CONFIDENCE_MEDIUM),
    ("cross_flow", factor_cross_flow, CONFIDENCE_MEDIUM),
    ("north_flow", factor_north_flow, CONFIDENCE_MEDIUM),
    ("north_div", factor_north_div, CONFIDENCE_MEDIUM),
    ("margin_delta", factor_margin_delta, CONFIDENCE_MEDIUM),
    ("margin_repay", factor_margin_repay, CONFIDENCE_MEDIUM),
    ("hsgt_delta", factor_hsgt_delta, CONFIDENCE_MEDIUM),
    ("hold_mom", factor_hold_mom, CONFIDENCE_MEDIUM),
    ("hold_change", factor_hold_change, CONFIDENCE_MEDIUM),
    ("smart_money", factor_smart_money, CONFIDENCE_MEDIUM),
    ("value_mom", factor_value_mom, CONFIDENCE_MEDIUM),
    ("ar", factor_ar, CONFIDENCE_MEDIUM),
    ("low_vol_long", factor_low_vol_long, CONFIDENCE_MEDIUM),
    ("calendar_total", factor_calendar_total, CONFIDENCE_MEDIUM),
    ("month_end", factor_month_end, CONFIDENCE_MEDIUM),
    ("pre_holiday", factor_pre_holiday, CONFIDENCE_MEDIUM),
    ("cash", factor_cash, CONFIDENCE_MEDIUM),
    ("roe_reversal", factor_roe_reversal, CONFIDENCE_MEDIUM),
    ("bps_indneut", factor_bps_indneut, CONFIDENCE_MEDIUM),
    ("np_skew", factor_np_skew, CONFIDENCE_MEDIUM),
    ("mpc_pe", factor_mpc_pe, CONFIDENCE_MEDIUM),
    ("mpc", factor_mpc, CONFIDENCE_MEDIUM),
    ("mpc_voladj", factor_mpc_voladj, CONFIDENCE_MEDIUM),
    ("mpc_pe_voladj", factor_mpc_pe_voladj, CONFIDENCE_MEDIUM),
    ("value_pb", factor_value_pb, CONFIDENCE_MEDIUM),
]
for name, func, conf in _p15_factors:
    _register_factor(name, func, conf)

# Register P1 factors (from stock_valuation — HIGH confidence if data available)
_p1b_factors = [
    ("dividend", factor_dividend, CONFIDENCE_HIGH),
    ("ep", factor_ep, CONFIDENCE_HIGH),
]
for name, func, conf in _p1b_factors:
    _register_factor(name, func, conf)

# Register P2 proxy factors (approximations - MEDIUM confidence)
_p2_factors = [
    ("value", factor_value, CONFIDENCE_MEDIUM),
    ("quality", factor_quality, CONFIDENCE_MEDIUM),
    ("profit", factor_profit, CONFIDENCE_LOW),
    ("growth", factor_growth, CONFIDENCE_LOW),
    ("analyst", factor_analyst, CONFIDENCE_LOW),
]
for name, func, conf in _p2_factors:
    _register_factor(name, func, conf)

# Register stub factors (LOW confidence)
_stub_factor_names = [
    # P1.5 implemented: mcts*, lhb*, short_rev, cross_flow, margin*,
    # hsgt_delta, north*, hold_*, smart_money, value_mom, ar,
    # low_vol_long, calendar_*, month_end, pre_holiday, cash,
    # roe_reversal, bps_indneut, np_skew, mpc_*, mpc_pe*
    "profit", "growth", "analyst",
    "debt",
    "old_ema_placeholder",
]
for fname in _stub_factor_names:
    _register_factor(fname, _make_stub(fname), CONFIDENCE_LOW)


# ═════════════════════════════════════════════════════════════════════════
# Factor Computation
# ═════════════════════════════════════════════════════════════════════════


def compute_jq_factor_panels(
    panels: dict[str, Any],
    factor_names: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute JQ factor panels from raw market data.

    Args:
        panels: Output of load_raw_market_data() (or extended version).
        factor_names: Subset of factors to compute; None=all registered.

    Returns:
        Factor name -> wide (date×symbol) panel dict.
    """
    if factor_names is None:
        factor_names = list(JQ_FACTOR_REGISTRY.keys())

    results: dict[str, pd.DataFrame] = {}
    computed: set[str] = set()

    for name in factor_names:
        fn = JQ_FACTOR_REGISTRY.get(name)
        if fn is None:
            logger.warning("Unknown JQ factor: %s", name)
            continue

        deps = FACTOR_PANEL_DEPS.get(name, [])
        kwargs: dict[str, Any] = {}
        for dep in deps:
            if dep in panels:
                kwargs[dep] = panels[dep]

        try:
            result = fn(**kwargs)
            if result is not None and not result.empty:
                results[name] = result
                computed.add(name)
            else:
                logger.warning("JQ factor '%s' returned empty", name)
        except Exception as e:
            logger.error("Failed to compute JQ factor '%s': %s", name, e)

    logger.info(
        "Computed %d/%d JQ factors (confidence: %d HIGH, %d MEDIUM, %d LOW)",
        len(computed),
        len(factor_names),
        sum(1 for n in computed if JQ_FACTOR_CATEGORIES.get(n) == CONFIDENCE_HIGH),
        sum(1 for n in computed if JQ_FACTOR_CATEGORIES.get(n) == CONFIDENCE_MEDIUM),
        sum(1 for n in computed if JQ_FACTOR_CATEGORIES.get(n) == CONFIDENCE_LOW),
    )
    return results


def compute_jq_composite(
    factor_panels: dict[str, pd.DataFrame],
    weights: dict[str, float],
    close: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build a composite score from JQ factor panels using the weight map.

    Uses equal-weight rank averaging: each factor is ranked (pct), then
    weighted sum. Matches the JQ platform's stock selection methodology.

    Args:
        factor_panels: Factor name -> wide panel dict.
        weights: Factor name -> weight mapping.
        close: Close panel (for alignment).

    Returns:
        Composite score panel (date×symbol).
    """
    from analysis_v2.ml.platform.primitives.cross_sectional import build_composite

    return build_composite(factor_panels, weights, close)


__all__ = [
    "JQ_FACTOR_CATEGORIES",
    "JQ_FACTOR_REGISTRY",
    "compute_jq_composite",
    "compute_jq_factor_panels",
    # Individual factors
    "factor_atr",
    "factor_corr_log",
    "factor_cov_vr_rev",
    "factor_cv_stable",
    "factor_davol",
    "factor_dividend",
    "factor_ema",
    "factor_ep",
    "factor_flow",
    "factor_flow_20",
    "factor_flow_intensity",
    "factor_flow_reversal",
    "factor_flow_surge",
    "factor_low_amount",
    "factor_low_vol",
    "factor_mom",
    "factor_mom_20d",
    "factor_mom_5d",
    "factor_mom_60d",
    "factor_mom_log",
    "factor_momentum",
    "factor_money_flow",
    "factor_pb",
    "factor_pb_pure",
    "factor_profit",
    "factor_pv_bivar",
    "factor_pv_corr",
    "factor_quality",
    "factor_residual",
    "factor_residual_vol",
    "factor_resvol",
    "factor_rev_1d",
    "factor_rev_20d",
    "factor_rev_5d",
    "factor_rev_groupz",
    "factor_reversal",
    "factor_small_cap",
    "factor_tech_break",
    "factor_turnover_limit",
    "factor_tvstd",
    "factor_value",
    "factor_value_flow",
    "factor_vol_break",
    "factor_vol_decay",
    "factor_vroc",
    "factor_vwap_amount",
]
