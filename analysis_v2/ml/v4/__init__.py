"""v4 — v2(周级) + v3(天级) 联合择时策略。"""

from __future__ import annotations

from analysis_v2.ml.v4.config import V4Config, DEFAULT_V4_CONFIG
from analysis_v2.ml.v4.strategy import CombinedStrategy

__version__ = "0.1.0"

__all__ = [
    "V4Config",
    "DEFAULT_V4_CONFIG",
    "CombinedStrategy",
]
