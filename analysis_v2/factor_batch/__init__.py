"""factor_batch — 因子离线批量计算

从行情数据到因子值的一份可维护实现。
表达式求值已收敛至 factors/expression/ (P2 架构清理)。
纯化因子通过 ``factor_compute_bridge`` 薄桥接层路由至独立包 ``factor-compute``。
"""

from __future__ import annotations

# raw_formatter 已迁至 factors/batch_compute;旧路径保留 re-export 以兼容下游。
from analysis_v2.factors.batch_compute.raw_formatter import (
    batch_format_raw_data,
    format_raw_data,
)

from .data import has_data, init_data_source
from .factor_compute_bridge import (
    BridgeStats,
    build_panels_from_ohlcv,
    compute_factors_with_fallback,
    compute_long_frame_with_fallback,
    compute_via_factor_compute,
    is_factor_compute_available,
    partition_factors_for_bridge,
)

# PanelStore removed (P2: zero external consumers)
from .pipeline import run
from .store import get_factor_store
from .types import BatchConfig, BatchResult

# ExprEvaluator removed from public exports (P2).
# No external consumers; pending benchmark for backend migration to factors/expression/.

__all__ = [
    "BatchConfig",
    "BatchResult",
    "BridgeStats",
    "batch_format_raw_data",
    "build_panels_from_ohlcv",
    "compute_factors_with_fallback",
    "compute_long_frame_with_fallback",
    "compute_via_factor_compute",
    "format_raw_data",
    "get_factor_store",
    "has_data",
    "init_data_source",
    "is_factor_compute_available",
    "partition_factors_for_bridge",
    "run",
]
