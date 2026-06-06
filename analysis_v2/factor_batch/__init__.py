"""factor_batch — 因子离线批量计算

从行情数据到因子值的一份可维护实现。
"""

from __future__ import annotations

from .data import has_data, init_data_source
from .expr_evaluator import ExprEvaluator
from .panel_store import PanelStore
from .pipeline import run
from .raw_formatter import batch_format_raw_data, format_raw_data
from .store import get_factor_store
from .types import BatchConfig, BatchResult

from .expr_evaluator import ExprEvaluator
from .panel_store import PanelStore

__all__ = [
    "BatchConfig",
    "BatchResult",
    "ExprEvaluator",
    "batch_format_raw_data",
    "format_raw_data",
    "get_factor_store",
    "has_data",
    "init_data_source",
    "run",
]
