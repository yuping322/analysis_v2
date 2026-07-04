"""Factor components — migrated factor computations as platform components.

Includes Strategy B factors and JQ factors from webcli/jqtest strategies.
"""

from __future__ import annotations

from analysis_v2.ml.platform.components.factors.jq_factors import (
    JQ_FACTOR_CATEGORIES,
    JQ_FACTOR_REGISTRY,
    compute_jq_composite,
    compute_jq_factor_panels,
    factor_atr,
    factor_davol,
    factor_flow,
    factor_low_vol,
    factor_mom,
    factor_money_flow,
    factor_pb,
    factor_reversal,
    factor_small_cap,
)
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
    # JQ factors
    "JQ_FACTOR_CATEGORIES",
    "JQ_FACTOR_REGISTRY",
    "compute_jq_composite",
    "compute_jq_factor_panels",
    "factor_atr",
    "factor_davol",
    "factor_flow",
    "factor_low_vol",
    "factor_mom",
    "factor_money_flow",
    "factor_pb",
    "factor_reversal",
    "factor_small_cap",
    # Strategy B factors
    "factor_corr_c10_amt20",
    "factor_corr_c10_only",
    "factor_corr_c10_vol60",
    "factor_llr_low_corr_amt",
    "factor_val_pb_amt_corr",
    "factor_val_pb_corr_only",
    "factor_v34a_simple",
    "factor_xa_qvix500_mom10_amt_corr",
]
