"""D8 宏观/跨资产因子。"""
from .yield_term_spread import compute_yield_term_spread
from .usd_index_trend import compute_usd_index_trend
from .m2_social_financing import compute_m2_social_financing_gap
from .pmi_signal import compute_pmi_signal

__all__ = [
    "compute_yield_term_spread",
    "compute_usd_index_trend",
    "compute_m2_social_financing_gap",
    "compute_pmi_signal",
]
