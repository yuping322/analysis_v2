"""Compatibility facade for the archived analysis stack and qdata 1.x.

The extracted qdata 1.x package owns the contract gates and the public qdata
API. It did not include the full analysis_v2 comparison and audit patch.
Keep those versioned submodules together so their local source registry,
comparison types and scoring helpers agree with one another.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any

import qdata.data_quality as _qdq
from qdata.data_quality import *  # noqa: F403

# Only these two modules have no local counterpart. Never shadow a local
# submodule by assigning a different implementation to sys.modules.
from qdata.data_quality import contract_guard, verify
from qdata.quality import (
    GateResult,
    QualityLedger,
    contract_gate,
    dataset_gate,
    publish_gate,
    raw_gate,
)

from ._new_stack_shim import build_new_stack_sources
from .availability import SourceStatus, check_sources
from .comparator import (
    ALL_CONFIGS,
    ComparisonConfig,
    ComparisonSummary,
    Discrepancy,
    FieldRule,
    compare_sources,
)
from .compare import compare_sources_cli, print_summary, run_compare
from .comparison_runner import run_comparison
from .consistency import (
    ANCHOR_DATES,
    check_historical_consistency,
    check_timeseries_correlation,
)
from .coverage import ALL_TABLES, TABLES, TABLES_EXTRA, check_table
from .freshness import (
    FreshnessInfo,
    get_freshness,
    is_stale,
    score_for_days_since,
    status_for_days_since,
)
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

sys.modules[f"{__name__}.contract_guard"] = contract_guard
sys.modules[f"{__name__}.verify"] = verify


def __getattr__(name: str) -> Any:
    if name in {"_terminal", "adapter_audit", "audit", "doctor", "source_check"}:
        return importlib.import_module(f".{name}", __name__)
    return getattr(_qdq, name)
