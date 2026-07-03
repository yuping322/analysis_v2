"""Tests for _dedup_by_ic — IC-based candidate deduplication.

Tests the private dedup function directly with synthetic IC series.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform.pipeline.alpha_lab.evaluator import _dedup_by_ic


def _ic_series(name: str, rng: np.random.RandomState, n: int = 100) -> pd.Series:
    """Generate a synthetic IC series with a controlled seed."""
    return pd.Series(
        rng.randn(n) * 0.1,
        index=pd.date_range("2024-01-01", periods=n, freq="B"),
        name=name,
    )


class TestDedupByIc:
    def test_two_highly_correlated_keeps_one(self) -> None:
        """Highly correlated IC series → only the higher-fitness candidate kept."""
        rng = np.random.RandomState(42)
        base = _ic_series("base", rng)

        candidates = [
            {"expression": "expr_a", "fitness": 0.8},
            {"expression": "expr_b", "fitness": 0.6},
        ]
        ic_dict = {
            "expr_a": base + 0.001 * pd.Series(rng.randn(len(base)), index=base.index),
            "expr_b": base + 0.001 * pd.Series(rng.randn(len(base)), index=base.index),
        }

        result = _dedup_by_ic(candidates, ic_dict, threshold=0.9)
        assert len(result) == 1
        assert result[0]["expression"] == "expr_a"  # higher fitness kept

    def test_two_uncorrelated_keeps_both(self) -> None:
        """Uncorrelated IC series → both candidates kept."""
        rng = np.random.RandomState(42)
        series_a = _ic_series("a", rng)
        series_b = _ic_series("b", np.random.RandomState(99))

        corr = abs(series_a.corr(series_b))
        assert corr < 0.3, f"Expected low corr, got {corr}"

        candidates = [
            {"expression": "expr_a", "fitness": 0.8},
            {"expression": "expr_b", "fitness": 0.6},
        ]
        ic_dict = {"expr_a": series_a, "expr_b": series_b}

        result = _dedup_by_ic(candidates, ic_dict, threshold=0.7)
        assert len(result) == 2

    def test_empty_candidates(self) -> None:
        """Empty candidate list → empty list."""
        result = _dedup_by_ic([], {}, threshold=0.7)
        assert result == []

    def test_single_candidate(self) -> None:
        """Single candidate → kept as-is."""
        rng = np.random.RandomState(42)
        candidates = [
            {"expression": "expr_a", "fitness": 0.8},
        ]
        ic_dict = {"expr_a": _ic_series("a", rng)}
        result = _dedup_by_ic(candidates, ic_dict, threshold=0.7)
        assert len(result) == 1
        assert result[0]["expression"] == "expr_a"

    def test_expression_not_in_ic_dict(self) -> None:
        """Candidate expression missing from IC dict → still kept (no IC to compare)."""
        candidates = [
            {"expression": "expr_a", "fitness": 0.8},
            {"expression": "expr_b", "fitness": 0.6},
        ]
        ic_dict = {}
        result = _dedup_by_ic(candidates, ic_dict, threshold=0.7)
        # The code: `if not expr or expr not in ic_series_dict: if expr: selected.append(f)`
        # Since expr_a/expr_b are truthy, both get selected
        assert len(result) == 2

    def test_empty_expression_skipped(self) -> None:
        """Empty expression → candidate skipped entirely."""
        candidates = [
            {"expression": "", "fitness": 0.8},
            {"expression": "expr_b", "fitness": 0.6},
        ]
        result = _dedup_by_ic(candidates, {}, threshold=0.7)
        # Empty expression → `if not expr` → True → continue (skipped)
        # expr_b → not in ic_dict → added
        assert len(result) == 1
        assert result[0]["expression"] == "expr_b"

    def test_short_ic_series_ignored(self) -> None:
        """IC series with < 20 common dates should not trigger dedup."""
        rng = np.random.RandomState(42)
        short = _ic_series("short", rng, n=10)

        candidates = [
            {"expression": "expr_a", "fitness": 0.8},
            {"expression": "expr_b", "fitness": 0.6},
        ]
        ic_dict = {"expr_a": short, "expr_b": short.copy()}

        result = _dedup_by_ic(candidates, ic_dict, threshold=0.9)
        assert len(result) == 2

    def test_negatively_correlated_also_deduped(self) -> None:
        """Strongly negatively correlated IC series also get deduped (abs)."""
        rng = np.random.RandomState(42)
        base = _ic_series("base", rng)

        candidates = [
            {"expression": "expr_a", "fitness": 0.8},
            {"expression": "expr_b", "fitness": 0.6},
        ]
        ic_dict = {
            "expr_a": base,
            "expr_b": -base + 0.001 * pd.Series(rng.randn(len(base)), index=base.index),
        }

        corr = ic_dict["expr_a"].corr(ic_dict["expr_b"])
        assert corr < -0.99, f"Expected strong negative corr, got {corr}"

        result = _dedup_by_ic(candidates, ic_dict, threshold=0.9)
        assert len(result) == 1
        assert result[0]["expression"] == "expr_a"
