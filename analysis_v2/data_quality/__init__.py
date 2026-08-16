"""Data quality validation utilities.

公开 API 只保留各子模块的入口函数/核心数据类型；`cli_commands/data.py` 已经
全部改成直接 `from analysis_v2.data_quality.<submodule> import ...`（PR-6
之前就是这样，`__init__` 的 re-export 从未被它消费过），子模块内部实现细节
不再从包顶层暴露。需要内部件时请直接 `from analysis_v2.data_quality.xxx
import yyy`。

Submodules:
    sources          — Source registry and parallel data fetcher
    comparator       — Cross-source comparison logic and configs
    comparison_runner— 唯一 fetch→compare→汇总流水线（PR-1）
    consistency      — Historical consistency checks
    trust            — Source reliability and trust matrix
    report           — Markdown report writers
    symbols          — Symbol utilities
    scoring_core/scoring_rules — Five-dimension quality scoring
    spot_check       — Random spot check functions
    scan             — DuckDB null-rate scanning
    compare          — Multi-source cross comparison CLI
    validation       — Scheduled validation (daily/weekly/trust-matrix)
    coverage         — Per-table column coverage checking
    inventory        — Cache inventory & health (table-level catalog, storage audit)
    adapter_audit    — Adapter 方法实现质量审计
    audit            — Schema / 完整性 / 新鲜度审计 + 自愈
    doctor           — 聚合裁决
    source_check     — 数据源可用性探活
"""

from __future__ import annotations

from .availability import check_sources
from .comparator import ALL_CONFIGS, ComparisonSummary, compare_sources
from .compare import compare_sources_cli
from .comparison_runner import run_comparison
from .consistency import check_historical_consistency
from .coverage import check_table
from .freshness import get_freshness
from .inventory import run_inventory
from .scan import scan_table
from .scoring_core import generate_quality_report
from .spot_check import run_spot_check
from .trust import generate_trust_matrix
from .validation import run_validation

__all__ = [
    "ALL_CONFIGS",
    "ComparisonSummary",
    "check_historical_consistency",
    "check_sources",
    "check_table",
    "compare_sources",
    "compare_sources_cli",
    "generate_quality_report",
    "generate_trust_matrix",
    "get_freshness",
    "run_comparison",
    "run_inventory",
    "run_spot_check",
    "run_validation",
    "scan_table",
]
