"""v4 — v2(周级) + v3(天级) 联合择时策略。"""

from __future__ import annotations

from analysis_v2.ml.v4.config import DEFAULT_V4_CONFIG, V4Config
from analysis_v2.ml.v4.strategy import CombinedStrategy

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_V4_CONFIG",
    "CombinedStrategy",
    "V4Config",
]
