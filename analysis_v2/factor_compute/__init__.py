"""离线因子计算模块"""
from __future__ import annotations

from .runner import compute_factors, main
from .computer import FactorComputer, FactorResult
from .data import init_data_source
from .raw_formatter import format_raw_data
from .backfill import run_backfill, run_sequential_backfill, run_batch_backfill
from .complete_financial import (
    run_complete_financial,
    backfill_missing_financial,
    run_vectorized_financial,
)

__all__ = [
    "compute_factors", "main",
    "FactorComputer", "FactorResult",
    "init_data_source", "format_raw_data",
    "run_backfill",
    "run_sequential_backfill",
    "run_batch_backfill",
    "run_complete_financial",
    "backfill_missing_financial",
    "run_vectorized_financial",
]
