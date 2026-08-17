"""RSRS gate rules — vendored from v3/rules/rsrs_gate_rules.py.

RSRS (Resistance Support Relative Strength) timing gate.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from analysis_v2.core.component import ComponentBase, ComponentMeta, Lifecycle

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


def compute_rsrs(
    df: pd.DataFrame,
    *,
    lookback: int = 18,
    threshold_buy: float = 0.7,
    threshold_sell: float = -0.7,
) -> pd.DataFrame:
    """Compute RSRS indicators per instrument.

    Returns DataFrame with rsrs_slope / rsrs_r2 / rsrs_zscore / rsrs_signal /
    rsrs_direction (buy/sell/hold) columns.
    """
    out = df[["trade_date", "instrument"]].copy()
    out["rsrs_slope"] = np.nan
    out["rsrs_r2"] = np.nan
    out["rsrs_zscore"] = np.nan
    out["rsrs_signal"] = np.nan
    out["rsrs_direction"] = "hold"

    if not {"high", "low", "instrument"}.issubset(df.columns):
        logger.warning("compute_rsrs: missing high/low/instrument columns")
        return out
    if len(df) < lookback:
        logger.warning("compute_rsrs: insufficient data (%d < %d)", len(df), lookback)
        return out

    out = out.copy()
    for _inst, grp in df.groupby("instrument"):
        high = grp["high"].values.astype(np.float64)
        low = grp["low"].values.astype(np.float64)
        idx = grp.index
        n = len(high)

        slopes = np.full(n, np.nan)
        r2s = np.full(n, np.nan)

        for i in range(lookback - 1, n):
            lo = low[i - lookback + 1 : i + 1]
            hi = high[i - lookback + 1 : i + 1]
            if np.isnan(lo).any() or np.isnan(hi).any():
                continue
            a_mat = np.c_[lo, np.ones(lookback)]
            try:
                beta, *_ = np.linalg.lstsq(a_mat, hi, rcond=None)
            except np.linalg.LinAlgError:
                continue
            slope_i = beta[0]
            hi_pred = a_mat @ beta
            resid = hi - hi_pred
            ss_res = np.sum(resid**2)
            ss_tot = np.sum((hi - np.mean(hi)) ** 2)
            r2_i = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            slopes[i] = slope_i
            r2s[i] = max(r2_i, 0.0)

        slope_series = pd.Series(slopes)
        mean_slope = slope_series.rolling(lookback, min_periods=lookback).mean()
        std_slope = slope_series.rolling(lookback, min_periods=lookback).std()
        zscore = (slopes - mean_slope) / std_slope.replace(0, np.nan)
        signal = zscore * r2s

        if len(idx) > 0:
            out.loc[idx, "rsrs_slope"] = slopes
            out.loc[idx, "rsrs_r2"] = r2s
            out.loc[idx, "rsrs_zscore"] = zscore
            out.loc[idx, "rsrs_signal"] = signal
            dir_mask = np.full(len(grp), "hold", dtype=object)
            dir_mask[signal.values > threshold_buy] = "buy"
            dir_mask[signal.values < threshold_sell] = "sell"
            out.loc[idx, "rsrs_direction"] = dir_mask
    return out


def apply_rsrs_gate(
    df: pd.DataFrame,
    *,
    lookback: int = 18,
    threshold_buy: float = 0.7,
    threshold_sell: float = -0.7,
) -> pd.DataFrame:
    """RSRS gate output in v3/rules schema.

    pass_flag=1 → buy signal active.
    """
    rsrs_df = compute_rsrs(
        df,
        lookback=lookback,
        threshold_buy=threshold_buy,
        threshold_sell=threshold_sell,
    )
    out = df[["trade_date", "instrument"]].copy()
    out["pass_flag"] = 0
    out["reject_reason"] = "rsrs_no_buy_signal"
    out["rule_id"] = "rsrs_gate"
    out["rule_level"] = "L1"
    out["rsrs_direction"] = rsrs_df["rsrs_direction"].values
    out["rsrs_signal"] = rsrs_df["rsrs_signal"].values
    out["rsrs_r2"] = rsrs_df["rsrs_r2"].values

    buy_mask = rsrs_df["rsrs_direction"].values == "buy"
    out.loc[buy_mask, "pass_flag"] = 1
    out.loc[buy_mask, "reject_reason"] = ""

    unknown_mask = rsrs_df["rsrs_direction"].isna()
    out.loc[unknown_mask, "reject_reason"] = "rsrs_insufficient_data"
    return out


class RSRSGateComponent(ComponentBase):
    """RSRS timing gate as a Component.

    Required context panels:
        - ``market_data``: raw panel with high/low/instrument columns.

    Produces panel:
        - ``rsrs_gate_result``: RSRS buy/sell signals.
    """

    meta = ComponentMeta(
        name="rsrs_gate",
        category="timing",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("market_data",),
        description="RSRS timing signal gate",
    )

    def __init__(
        self,
        lookback: int = 18,
        threshold_buy: float = 0.7,
        threshold_sell: float = -0.7,
    ):
        self.lookback = lookback
        self.threshold_buy = threshold_buy
        self.threshold_sell = threshold_sell

    def __call__(self, ctx: Context) -> pd.DataFrame:
        md = ctx.panel("market_data")
        logger.info(
            "RSRSGate: lookback=%d buy=%.2f sell=%.2f",
            self.lookback,
            self.threshold_buy,
            self.threshold_sell,
        )
        return apply_rsrs_gate(
            md,
            lookback=self.lookback,
            threshold_buy=self.threshold_buy,
            threshold_sell=self.threshold_sell,
        )


__all__ = [
    "RSRSGateComponent",
    "apply_rsrs_gate",
    "compute_rsrs",
]
