"""D1 市场趋势/技术面因子。"""

from .adx import compute_adx
from .donchian_breakout import compute_donchian_breakout
from .ma_alignment import compute_ma_alignment
from .macd_cross import compute_macd_cross_signal
from .trend_r2 import compute_trend_r2_score

__all__ = [
    "compute_adx",
    "compute_donchian_breakout",
    "compute_ma_alignment",
    "compute_macd_cross_signal",
    "compute_trend_r2_score",
]
