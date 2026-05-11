"""
Factor Constants Module

Contains constants used across factor calculations, such as default
lookback periods, industry classifications, etc.
"""

from __future__ import annotations

# Default lookback periods for common calculations
DEFAULT_TRADE_CAL_LOOKBACK = 252
DEFAULT_VOLATILITY_WINDOW = 20
DEFAULT_MOMENTUM_WINDOW = 20
DEFAULT_CORRELATION_WINDOW = 20
DEFAULT_BETA_WINDOW = 252

# Common industry classification mappings
SW_INDUSTRY_LEVEL_1 = [
    "农林牧渔",
    "采掘",
    "化工",
    "钢铁",
    "有色金属",
    "电子",
    "家用电器",
    "食品饮料",
    "纺织服装",
    "轻工制造",
    "医药生物",
    "公用事业",
    "交通运输",
    "房地产",
    "商业贸易",
    "休闲服务",
    "综合",
    "建筑材料",
    "建筑装饰",
    "电气设备",
    "国防军工",
    "计算机",
    "传媒",
    "通信",
    "银行",
    "非银金融",
    "汽车",
    "机械设备",
]

# Factor categories
FACTOR_CATEGORIES = [
    "technical",
    "style_value",
    "style_growth",
    "style_quality",
    "financial",
    "momentum",
    "volatility",
    "volume",
    "liquidity",
    "risk",
    "barra",
    "alpha191",
    "alpha101",
    "custom",
]

# Default preprocessing parameters
DEFAULT_WINSORIZE_THRESHOLD = 0.01  # 1% winsorization
DEFAULT_STANDARDIZE_WINDOW = 252
DEFAULT_NEUTRALIZE_INDUSTRY = True
DEFAULT_NEUTRALIZE_SIZE = True
