"""Factor components — migrated factor computations as platform components."""

from __future__ import annotations

from analysis_v2.ml.platform.components.factors.strategy_b_factors import (
    STRATEGY_B_FACTORS,
    factor_corr_c10_amt20,
    factor_corr_c10_only,
    factor_corr_c10_vol60,
    factor_llr_low_corr_amt,
    factor_val_pb_amt_corr,
    factor_val_pb_corr_only,
    factor_v34a_simple,
    factor_xa_qvix500_mom10_amt_corr,
)

__all__ = [
    "STRATEGY_B_FACTORS",
    "factor_corr_c10_amt20",
    "factor_corr_c10_only",
    "factor_corr_c10_vol60",
    "factor_llr_low_corr_amt",
    "factor_val_pb_amt_corr",
    "factor_val_pb_corr_only",
    "factor_v34a_simple",
    "factor_xa_qvix500_mom10_amt_corr",
]
