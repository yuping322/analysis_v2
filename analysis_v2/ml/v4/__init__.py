"""
DEPRECATED — 功能已迁移到 ``analysis_v2.ml.platform``。

V4 代码保留以供现有的运行脚本引用，但不再开发。
所有新开发应使用 ``analysis_v2.ml.platform`` 组件框架。

迁移状态：
- CombinedStrategy 逻辑尚未组件化到 platform。
"""

from __future__ import annotations

from analysis_v2.ml.v4.config import DEFAULT_V4_CONFIG, V4Config
from analysis_v2.ml.v4.strategy import CombinedStrategy

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_V4_CONFIG",
    "CombinedStrategy",
    "V4Config",
]
