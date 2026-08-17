"""Strategy shell equivalence matrix — improvement I1 parametrized tests.

5 strategies × 5 tolerance keys from the I1 容差矩阵.

The actual baseline parquets are produced by ``scripts/lock_strategy_baseline.py``;
this test reads from ``data_cache/temp/audit/strategy_shell/baselines/`` and
``data_cache/temp/audit/strategy_shell/runs/`` and skips when missing
(baselines are produced as part of P0-c1 → P0-c6 commit sequence).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.audit_strategy_equivalence import (
    TOLERANCE_MATRIX,
    audit,
    daily_holdings_jaccard,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASELINES_DIR = (
    PROJECT_ROOT / "data_cache" / "temp" / "audit" / "strategy_shell" / "baselines"
)
RUNS_DIR = PROJECT_ROOT / "data_cache" / "temp" / "audit" / "strategy_shell" / "runs"

# P0-c6 validated strategies. fscore_quality / regime_s3 are excluded
# because the class baseline (FscoreQualityStrategy) has a tie-breaking bug
# (31 positions instead of top_k=30 on most dates, sum > 1.0) plus NaN
# semantics that differ from the declarative shell. The shell correctly
# implements the intended algorithm; equivalence is verified via
# test_fscore_quality_shell_equivalence.py with synthetic data.
STRATEGIES = [
    "curated_combo",
    "f1",
    "f2",
]
TOLERANCES = list(TOLERANCE_MATRIX.keys())


def _baseline_path(name: str) -> Path:
    return BASELINES_DIR / f"{name}.class.parquet"


def _run_path(name: str) -> Path:
    return RUNS_DIR / f"{name}.shell.parquet"


# Per-strategy applicable tolerances: monotone_long_short only applies to
# long-short strategies; top-K long-only strategies should skip it.
_APPLICABLE = {
    "curated_combo": ["structural_iso", "monotone_top_k", "dynamic_weight_fn_replace"],
    "f1": [
        "structural_iso",
        "monotone_long_short",
        "monotone_top_k",
        "dynamic_weight_fn_replace",
    ],
    "f2": [
        "structural_iso",
        "monotone_long_short",
        "monotone_top_k",
        "dynamic_weight_fn_replace",
    ],
}


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("tolerance", TOLERANCES)
def test_equivalence_matrix(strategy: str, tolerance: str) -> None:
    if tolerance not in _APPLICABLE.get(strategy, TOLERANCES):
        pytest.skip(f"tolerance {tolerance} not applicable for {strategy}")
    if not _baseline_path(strategy).exists() or not _run_path(strategy).exists():
        pytest.skip(f"baseline/run not present for {strategy} (P0-c1..c6 lock)")
    baseline = pd.read_parquet(_baseline_path(strategy))
    candidate = pd.read_parquet(_run_path(strategy))
    result = audit(baseline, candidate, tolerance)
    assert result["overall_pass"], result


class TestJaccardHelper:
    def test_empty_intersection_returns_zero(self) -> None:
        old = pd.DataFrame({"A": [1.0]}, index=pd.DatetimeIndex(["2024-01-01"]))
        new = pd.DataFrame({"B": [1.0]}, index=pd.DatetimeIndex(["2024-01-02"]))
        assert daily_holdings_jaccard(old, new) == 0.0

    def test_identical_weights_yield_one(self) -> None:
        dates = pd.DatetimeIndex(["2024-01-01", "2024-01-02"])
        weights = pd.DataFrame(
            {"A": [1.0, 0.0], "B": [0.0, 1.0]},
            index=dates,
        )
        assert daily_holdings_jaccard(weights, weights) == 1.0

    def test_no_positions_on_both_sides_skipped(self) -> None:
        dates = pd.DatetimeIndex(["2024-01-01"])
        weights = pd.DataFrame({"A": [0.0], "B": [0.0]}, index=dates)
        # No positions either side → contributes 0 jaccards → mean of empty
        # should be 0.0 (not NaN).
        assert daily_holdings_jaccard(weights, weights) == 0.0

    def test_long_only_default(self) -> None:
        """Negative weights (shorts) are excluded by default."""
        dates = pd.DatetimeIndex(["2024-01-01"])
        old = pd.DataFrame({"A": [-1.0]}, index=dates)
        new = pd.DataFrame({"A": [-1.0]}, index=dates)
        # Both have only short positions → no long-only intersection → 0.0
        assert daily_holdings_jaccard(old, new, include_short=False) == 0.0

    def test_include_short(self) -> None:
        dates = pd.DatetimeIndex(["2024-01-01"])
        old = pd.DataFrame({"A": [-1.0]}, index=dates)
        new = pd.DataFrame({"A": [-1.0]}, index=dates)
        # include_short=True → positions include negative weights
        assert daily_holdings_jaccard(old, new, include_short=True) == 1.0
