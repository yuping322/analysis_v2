"""Data quality validation utilities.

Submodules:
    sources     — Source registry and parallel data fetcher
    comparator  — Cross-source comparison logic and configs
    consistency — Historical consistency checks
    trust       — Source reliability and trust matrix
    report      — Markdown report writers
    symbols     — Symbol utilities
"""
from __future__ import annotations


from .sources import FetchResult, available_sources, create_source, fetch_from_sources
from .comparator import (
    ALL_CONFIGS,
    ComparisonConfig,
    ComparisonSummary,
    Discrepancy,
    FieldRule,
    compare_sources,
)
from .consistency import ANCHOR_DATES, check_historical_consistency, check_timeseries_correlation
from .trust import (
    TRUST_GRADE_MAP,
    TRUST_DATA_TYPES,
    check_source_warnings,
    format_trust_matrix,
    generate_trust_matrix,
    get_source_reliability,
    grade_from_score,
)
from .report import write_report_to_md, write_spot_check_report
from .symbols import get_all_stock_symbols, get_index_constituents, get_random_symbols

__all__ = [
    "ALL_CONFIGS",
    "ComparisonConfig",
    "ComparisonSummary",
    "Discrepancy",
    "FetchResult",
    "FieldRule",
    "TRUST_GRADE_MAP",
    "TRUST_DATA_TYPES",
    "ANCHOR_DATES",
    "available_sources",
    "check_historical_consistency",
    "check_source_warnings",
    "check_timeseries_correlation",
    "compare_sources",
    "create_source",
    "fetch_from_sources",
    "format_trust_matrix",
    "generate_trust_matrix",
    "get_all_stock_symbols",
    "get_index_constituents",
    "get_random_symbols",
    "get_source_reliability",
    "grade_from_score",
    "write_report_to_md",
    "write_spot_check_report",
]
