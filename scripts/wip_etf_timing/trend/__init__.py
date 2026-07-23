"""D1 市场趋势/技术面因子。"""
from .ma_alignment import compute_ma_alignment
from .adx import compute_adx
from .donchian_breakout import compute_donchian_breakout
from .trend_r2 import compute_trend_r2_score
from .macd_cross import compute_macd_cross_signal

__all__ = [
    "compute_ma_alignment",
    "compute_adx",
    "compute_donchian_breakout",
    "compute_trend_r2_score",
    "compute_macd_cross_signal",
]
