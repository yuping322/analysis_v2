"""factor_batch — 因子离线批量计算

从行情数据到因子值的一份可维护实现。
"""

from __future__ import annotations

from .pipeline import run
from .types import BatchConfig, BatchResult

__all__ = [
    "run",
    "BatchConfig",
    "BatchResult",
]
