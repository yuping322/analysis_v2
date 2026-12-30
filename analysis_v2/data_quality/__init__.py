"""Thin compatibility proxy delegating all data quality APIs to `qdata` (Single Source of Truth).

After applying `qdata_add_analysis_v2_dq_capabilities.patch` to `quant-data-platform`,
`qdata.data_quality` + `qdata.quality` own 100% of data quality, freshness, availability,
comparison_runner, and 4-layer Fail-Fast contract gates.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any

import qdata.data_quality as _qdq
from qdata.data_quality import *  # noqa: F403
from qdata.quality import (
    GateResult,
    QualityLedger,
    contract_gate,
    dataset_gate,
    publish_gate,
    raw_gate,
)

_DELEGATED_SUBMODULES = (
    "_new_stack_shim",
    "adapter_audit",
    "audit",
    "availability",
    "comparator",
    "compare",
    "comparison_runner",
    "consistency",
    "contract_guard",
    "coverage",
    "doctor",
    "freshness",
    "inventory",
    "recent_range",
    "report",
    "scan",
    "scoring_core",
    "scoring_rules",
    "scoring_utils",
    "source_check",
    "source_registry",
    "sources",
    "spot_check",
    "symbols",
    "trust",
    "validation",
    "verify",
)

for _sub in _DELEGATED_SUBMODULES:
    _alias = f"{__name__}.{_sub}"
    if _alias not in sys.modules:
        try:
            sys.modules[_alias] = importlib.import_module(f"qdata.data_quality.{_sub}")
        except ModuleNotFoundError:
            pass


def __getattr__(name: str) -> Any:
    return getattr(_qdq, name)
