"""
Signals 模块 - 信号检测

信号是择时用的离散值，如金叉、死叉、突破、背离等。
"""

from .base import SignalBase, SignalDetector
from .cross import MACrossSignal, MACDSignal, RSISignal
from .breakthrough import BreakoutSignal, BollingerBreakoutSignal
from .divergence import RSIDivergenceSignal, MACDDivergenceSignal
from .extreme import KDJSignal, WRSignal, CCISignal
from .rsrs import RSSRSSignal, RSSRSIndexSignal
from .sentiment import (
    CrowdingRatioSignal,
    GISISignal,
    FedModelSignal,
    GrahamIndexSignal,
    BelowNetRatioSignal,
    NewHighRatioSignal,
    compute_crowding_ratio,
    compute_gisi,
    compute_fed_model,
    compute_graham_index,
    compute_below_net_ratio,
    compute_new_high_ratio,
    get_all_sentiment_indicators,
)

__all__ = [
    "SignalBase",
    "SignalDetector",
    "MACrossSignal",
    "MACDSignal",
    "RSISignal",
    "BreakoutSignal",
    "BollingerBreakoutSignal",
    "RSIDivergenceSignal",
    "MACDDivergenceSignal",
    "KDJSignal",
    "WRSignal",
    "CCISignal",
    "RSSRSSignal",
    "RSSRSIndexSignal",
    # 市场情绪信号
    "CrowdingRatioSignal",
    "GISISignal",
    "FedModelSignal",
    "GrahamIndexSignal",
    "BelowNetRatioSignal",
    "NewHighRatioSignal",
    "compute_crowding_ratio",
    "compute_gisi",
    "compute_fed_model",
    "compute_graham_index",
    "compute_below_net_ratio",
    "compute_new_high_ratio",
    "get_all_sentiment_indicators",
]