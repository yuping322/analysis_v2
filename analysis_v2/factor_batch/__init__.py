"""factor_batch — 因子离线批量计算

从行情数据到因子值的一份可维护实现。
表达式求值已收敛至 factors/expression/ (P2 架构清理)。
"""

from __future__ import annotations

# raw_formatter 已迁至 factors/batch_compute;旧路径保留 re-export 以兼容下游。
from analysis_v2.factors.batch_compute.raw_formatter import (
    batch_format_raw_data,
    format_raw_data,
)

from .data import has_data, init_data_source

# PanelStore removed (P2: zero external consumers)
from .pipeline import run
from .store import get_factor_store
from .types import BatchConfig, BatchResult

# ExprEvaluator removed from public exports (P2).
# No external consumers; pending benchmark for backend migration to factors/expression/.

__all__ = [
    "BatchConfig",
    "BatchResult",
    "batch_format_raw_data",
    "format_raw_data",
    "get_factor_store",
    "has_data",
    "init_data_source",
    "run",
]
