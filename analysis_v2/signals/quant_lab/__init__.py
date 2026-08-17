"""Quant Lab strategy signals — 5 historical strategies."""

from .s1_ens_equal_pv import S1EnsEqualPvSignal
from .s2_regime_conditional import S2RegimeConditionalSignal
from .s3_weak_combo import S3WeakComboSignal
from .s4_fscore_longrev import S4FscoreLongrevSignal
from .s5_dynamic_weights import S5DynamicWeightsSignal

__all__ = [
    "S1EnsEqualPvSignal",
    "S2RegimeConditionalSignal",
    "S3WeakComboSignal",
    "S4FscoreLongrevSignal",
    "S5DynamicWeightsSignal",
]
