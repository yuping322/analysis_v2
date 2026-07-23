"""D8 宏观/跨资产因子。"""

from .m2_social_financing import compute_m2_social_financing_gap
from .pmi_signal import compute_pmi_signal
from .usd_index_trend import compute_usd_index_trend
from .yield_term_spread import compute_yield_term_spread

__all__ = [
    "compute_m2_social_financing_gap",
    "compute_pmi_signal",
    "compute_usd_index_trend",
    "compute_yield_term_spread",
]
