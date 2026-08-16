"""Data quality validation utilities.

Submodules:
    sources     — Source registry and parallel data fetcher
    comparator  — Cross-source comparison logic and configs
    consistency — Historical consistency checks
    trust       — Source reliability and trust matrix
    report      — Markdown report writers
    symbols     — Symbol utilities
    scoring     — Five-dimension quality scoring
    spot_check  — Random spot check functions
    scan        — DuckDB null-rate scanning
    compare     — Multi-source cross comparison CLI
    validation  — Scheduled validation (daily/weekly/trust-matrix)
    coverage    — Per-table column coverage checking
    inventory   — Cache inventory & health (table-level catalog, storage audit)
"""

from __future__ import annotations

from .comparator import (
    ALL_CONFIGS,
    ComparisonConfig,
    ComparisonSummary,
    Discrepancy,
    FieldRule,
    compare_sources,
)
from .compare import compare_sources_cli, print_summary, run_compare
from .consistency import (
    ANCHOR_DATES,
    check_historical_consistency,
    check_timeseries_correlation,
)
from .coverage import ALL_TABLES, TABLES, TABLES_EXTRA, check_table
from .inventory import build_inventory, run_inventory, to_markdown
from .report import write_report_to_md, write_spot_check_report
from .scan import scan_table
from .scoring_core import generate_quality_report
from .scoring_rules import (
    score_accuracy,
    score_availability,
    score_completeness,
    score_consistency,
    score_freshness,
)
from .source_registry import SourceMeta, SourceRegistry, registry
from .sources import FetchResult, available_sources, create_source, fetch_from_sources
from .spot_check import (
    run_spot_check,
    spot_check_daily,
    spot_check_extreme_symbols,
    spot_check_finance,
    spot_check_index_coverage,
    spot_check_timeseries_completeness,
    spot_check_valuation,
)
from .symbols import get_all_stock_symbols, get_index_constituents, get_random_symbols
from .trust import (
    TRUST_DATA_TYPES,
    TRUST_GRADE_MAP,
    check_source_warnings,
    format_trust_matrix,
    generate_trust_matrix,
    get_source_reliability,
    grade_from_score,
)
from .validation import run_validation

__all__ = [
    "ALL_CONFIGS",
    "ALL_TABLES",
    "ANCHOR_DATES",
    "TABLES",
    "TABLES_EXTRA",
    "TRUST_DATA_TYPES",
    "TRUST_GRADE_MAP",
    "ComparisonConfig",
    "ComparisonSummary",
    "Discrepancy",
    "FetchResult",
    "FieldRule",
    "SourceMeta",
    "SourceRegistry",
    "available_sources",
    "build_inventory",
    "check_historical_consistency",
    "check_source_warnings",
    "check_table",
    "check_timeseries_correlation",
    "compare_sources",
    "compare_sources_cli",
    "create_source",
    "fetch_from_sources",
    "format_trust_matrix",
    "generate_quality_report",
    "generate_trust_matrix",
    "get_all_stock_symbols",
    "get_index_constituents",
    "get_random_symbols",
    "get_source_reliability",
    "grade_from_score",
    "print_summary",
    "registry",
    "run_compare",
    "run_inventory",
    "run_spot_check",
    "run_validation",
    "scan_table",
    "score_accuracy",
    "score_availability",
    "score_completeness",
    "score_consistency",
    "score_freshness",
    "spot_check_daily",
    "spot_check_extreme_symbols",
    "spot_check_finance",
    "spot_check_index_coverage",
    "spot_check_timeseries_completeness",
    "spot_check_valuation",
    "to_markdown",
    "write_report_to_md",
    "write_spot_check_report",
]
