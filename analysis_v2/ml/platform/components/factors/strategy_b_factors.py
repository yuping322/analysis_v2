"""Strategy B factor computations — migrated to platform components.

Each factor is a pure function operating on wide (date×symbol) panels.
These match the computations in scripts/strategy_b/compute_factors.py exactly.

Usage::

    from analysis_v2.ml.platform.components.factors.strategy_b_factors import (
        factor_corr_c10_amt20, factor_v34a_simple, STRATEGY_B_FACTORS
    )

    fp = factor_corr_c10_amt20(close, volume, amount)
    # or via registry:
    fp = STRATEGY_B_FACTORS["corr_c10_amt20"](close=close, volume=volume, amount=amount)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.factors.cross_section_ops import (
    cross_rank,
    cross_zscore,
    negate,
    rolling_corr,
    rolling_mean,
)


def _ind_neutralize(factor: pd.DataFrame, industry_df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional industry neutralization via OLS (no re-ranking).

    Matches scripts/strategy_b/compute_factors.py::_ind_neutralize exactly.
    Uses raw factor values (assumes already ranked) — does NOT re-rank.
    """
    ind_map = dict(zip(industry_df["symbol"].str.lower(), industry_df["industry_code"], strict=False))
    result = factor.copy() * np.nan

    for date, row in factor.iterrows():
        valid = row.dropna()
        if len(valid) < 50:
            result.loc[date] = row
            continue

        symbols = valid.index
        ind_codes = [str(ind_map.get(s, "OTHER")) for s in symbols]

        unique_inds = sorted(set(ind_codes))
        if len(unique_inds) <= 1:
            result.loc[date, symbols] = valid.values
            continue

        Y = valid.values
        dummies = pd.get_dummies(ind_codes).drop(
            columns=[unique_inds[0]], errors="ignore"
        )
        X = dummies.values.astype(float)

        try:
            beta = np.linalg.lstsq(X, Y, rcond=None)[0]
            resid = Y - X @ beta
            result.loc[date, symbols] = resid
        except np.linalg.LinAlgError:
            result.loc[date, symbols] = valid.values

    return result


def _rolling_std(p: pd.DataFrame, window: int, ddof: int = 1) -> pd.DataFrame:
    """Rolling std per instrument (wide panel), matching pandas default ddof=1."""
    return p.T.rolling(window).std(ddof=ddof).T


# ── 8 Factor Functions ─────────────────────────────────────────────────────


def factor_corr_c10_amt20(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    amount: pd.DataFrame,
) -> pd.DataFrame:
    """Corr close×volume(10) + log-amount std(20)."""
    ts_corr = rolling_corr(close, volume, 10)
    ts_amt_std = np.log(amount + 1).pipe(_rolling_std, 20)
    val = cross_zscore(negate(ts_corr)) + cross_zscore(negate(ts_amt_std))
    return cross_rank(val).fillna(0.5)


def factor_val_pb_amt_corr(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    amount: pd.DataFrame,
    pb: pd.DataFrame,
) -> pd.DataFrame:
    """Neg PB + neg log-amount std(20) + neg corr close×volume(10)."""
    ts_corr = rolling_corr(close, volume, 10)
    ts_amt_std = np.log(amount + 1).pipe(_rolling_std, 20)
    val = (
        cross_zscore(negate(pb))
        + cross_zscore(negate(ts_amt_std))
        + cross_zscore(negate(ts_corr))
    )
    return cross_rank(val).fillna(0.5)


def factor_xa_qvix500_mom10_amt_corr(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    amount: pd.DataFrame,
    close_index: pd.Series | pd.DataFrame,
) -> pd.DataFrame:
    """Cross-asset risk modulation: CSI500 RV20 × 10d momentum + amount std + corr."""
    ret = close_index.pct_change().fillna(0)
    rv20 = ret.rolling(20).std(ddof=0) * np.sqrt(252)
    rv20 = rv20.reindex(close.index).ffill()
    ts_mom = close - close.shift(10)
    qvix_term = ts_mom.mul(-rv20, axis=0)

    ts_corr = rolling_corr(close, volume, 10)
    ts_amt_std = np.log(amount + 1).pipe(_rolling_std, 20)
    val = (
        cross_zscore(qvix_term)
        + cross_zscore(negate(ts_amt_std))
        + cross_zscore(negate(ts_corr))
    )
    return cross_rank(val).fillna(0.5)


def factor_val_pb_corr_only(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    pb: pd.DataFrame,
) -> pd.DataFrame:
    """Neg PB + neg corr close×volume(10)."""
    ts_corr = rolling_corr(close, volume, 10)
    val = cross_zscore(negate(pb)) + cross_zscore(negate(ts_corr))
    return cross_rank(val).fillna(0.5)


def factor_corr_c10_only(
    close: pd.DataFrame,
    volume: pd.DataFrame,
) -> pd.DataFrame:
    """Neg corr close×volume(10)."""
    ts_corr = rolling_corr(close, volume, 10)
    val = cross_zscore(negate(ts_corr))
    return cross_rank(val).fillna(0.5)


def factor_corr_c10_vol60(
    close: pd.DataFrame,
    volume: pd.DataFrame,
) -> pd.DataFrame:
    """Neg corr close×volume(10) + neg volume std(60)."""
    ts_corr = rolling_corr(close, volume, 10)
    ts_vol_std = np.log(volume + 1).pipe(_rolling_std, 60)
    val = cross_zscore(negate(ts_corr)) + cross_zscore(negate(ts_vol_std))
    return cross_rank(val).fillna(0.5)


def factor_llr_low_corr_amt(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    amount: pd.DataFrame,
) -> pd.DataFrame:
    """Low-level recovery: zscore(close,60) + neg corr + neg amount std(20)."""
    ts_mean = rolling_mean(close, 60)
    ts_std = _rolling_std(close, 60, ddof=0)
    ts_z = (close - ts_mean) / ts_std.replace(0, np.nan)
    ts_corr = rolling_corr(close, volume, 10)
    ts_amt_std = np.log(amount + 1).pipe(_rolling_std, 20)
    val = (
        cross_zscore(negate(ts_z))
        + cross_zscore(negate(ts_corr))
        + cross_zscore(negate(ts_amt_std))
    )
    return cross_rank(val).fillna(0.5)


def factor_v34a_simple(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    amount: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    circ_mv: pd.DataFrame,
    turnover_rate_f: pd.DataFrame,
    large_net_inflow: pd.DataFrame,
    industry_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """V34a champion: corr*0.40 + narrow*0.30 + llr*0.30 + cir_mv + turnover + outflow.

    Optionally industry-neutralized (matching v34a_ind_neutral_champion formula).
    """
    ts_corr = rolling_corr(close, volume, 10)
    narrow = ((high - low) / close).pipe(rolling_mean, 20)
    ts_mean = rolling_mean(close, 60)
    ts_std = _rolling_std(close, 60, ddof=0)
    llr = (close - ts_mean) / ts_std.replace(0, np.nan)

    comp_a = (
        cross_zscore(negate(ts_corr)) * 0.40
        + cross_zscore(negate(narrow)) * 0.30
        + cross_zscore(negate(llr)) * 0.30
    )
    val = (
        cross_zscore(comp_a) * 0.55
        + cross_zscore(negate(circ_mv)) * 0.15
        + cross_zscore(negate(turnover_rate_f)) * 0.15
        + cross_zscore(negate(large_net_inflow)) * 0.15
    )
    raw = cross_rank(val).fillna(0.5)

    if industry_df is not None and not industry_df.empty:
        raw = _ind_neutralize(raw, industry_df)
        raw = raw.fillna(0.5)
    return raw


# ── FactorCache Migrated Versions ────────────────────────────────────────────

_cache = FactorCache()


def factor_corr_c10_amt20_cached(start: str, end: str) -> pd.DataFrame:
    return _cache.get("corr_c10_amt20", start, end)


def factor_val_pb_amt_corr_cached(start: str, end: str) -> pd.DataFrame:
    return _cache.get("val_pb_amt_corr", start, end)


def factor_xa_qvix500_mom10_amt_corr_cached(start: str, end: str) -> pd.DataFrame:
    return _cache.get("xa_qvix500_mom10_amt_corr", start, end)


def factor_val_pb_corr_only_cached(start: str, end: str) -> pd.DataFrame:
    return _cache.get("val_pb_corr_only", start, end)


def factor_corr_c10_only_cached(start: str, end: str) -> pd.DataFrame:
    return _cache.get("corr_c10_only", start, end)


def factor_corr_c10_vol60_cached(start: str, end: str) -> pd.DataFrame:
    return _cache.get("corr_c10_vol60", start, end)


def factor_llr_low_corr_amt_cached(start: str, end: str) -> pd.DataFrame:
    return _cache.get("llr_low_corr_amt", start, end)


def factor_v34a_simple_cached(start: str, end: str) -> pd.DataFrame:
    return _cache.get("v34a_simple", start, end)


CACHED_VARIANT_FACTORS: dict[str, callable] = {
    "corr_c10_amt20_cached": factor_corr_c10_amt20_cached,
    "val_pb_amt_corr_cached": factor_val_pb_amt_corr_cached,
    "xa_qvix500_mom10_amt_corr_cached": factor_xa_qvix500_mom10_amt_corr_cached,
    "val_pb_corr_only_cached": factor_val_pb_corr_only_cached,
    "corr_c10_only_cached": factor_corr_c10_only_cached,
    "corr_c10_vol60_cached": factor_corr_c10_vol60_cached,
    "llr_low_corr_amt_cached": factor_llr_low_corr_amt_cached,
    "v34a_simple_cached": factor_v34a_simple_cached,
}


# ── Registry ────────────────────────────────────────────────────────────────

STRATEGY_B_FACTORS: dict[str, callable] = {
    "corr_c10_amt20": factor_corr_c10_amt20,
    "val_pb_amt_corr": factor_val_pb_amt_corr,
    "xa_qvix500_mom10_amt_corr": factor_xa_qvix500_mom10_amt_corr,
    "val_pb_corr_only": factor_val_pb_corr_only,
    "corr_c10_only": factor_corr_c10_only,
    "corr_c10_vol60": factor_corr_c10_vol60,
    "llr_low_corr_amt": factor_llr_low_corr_amt,
    "v34a_simple": factor_v34a_simple,
}

# Required panels per factor (for convenience / auto-resolution)
FACTOR_PANEL_DEPS: dict[str, list[str]] = {
    "corr_c10_amt20": ["close", "volume", "amount"],
    "val_pb_amt_corr": ["close", "volume", "amount", "pb"],
    "xa_qvix500_mom10_amt_corr": ["close", "volume", "amount", "close_index"],
    "val_pb_corr_only": ["close", "volume", "pb"],
    "corr_c10_only": ["close", "volume"],
    "corr_c10_vol60": ["close", "volume"],
    "llr_low_corr_amt": ["close", "volume", "amount"],
    "v34a_simple": [
        "close",
        "volume",
        "amount",
        "high",
        "low",
        "circ_mv",
        "turnover_rate_f",
        "large_net_inflow",
        "industry_df",
    ],
}


STRATEGY_B_FACTOR_NAMES: list[str] = list(STRATEGY_B_FACTORS.keys())
"""Convenience list of all strategy B factor names."""

__all__ = [
    "CACHED_VARIANT_FACTORS",
    "FACTOR_PANEL_DEPS",
    "STRATEGY_B_FACTORS",
    "factor_corr_c10_amt20",
    "factor_corr_c10_amt20_cached",
    "factor_corr_c10_only",
    "factor_corr_c10_only_cached",
    "factor_corr_c10_vol60",
    "factor_corr_c10_vol60_cached",
    "factor_llr_low_corr_amt",
    "factor_llr_low_corr_amt_cached",
    "factor_v34a_simple",
    "factor_v34a_simple_cached",
    "factor_val_pb_amt_corr",
    "factor_val_pb_amt_corr_cached",
    "factor_val_pb_corr_only",
    "factor_val_pb_corr_only_cached",
    "factor_xa_qvix500_mom10_amt_corr",
    "factor_xa_qvix500_mom10_amt_corr_cached",
]
