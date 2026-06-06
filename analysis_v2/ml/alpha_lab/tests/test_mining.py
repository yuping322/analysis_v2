"""Unit tests for mining module."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

logging.basicConfig(level=logging.WARNING)

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))


def test_complexity_basic():
    from analysis_v2.ml.alpha_lab.mining.complexity import (
        count_expression_complexity,
        expr_depth,
        is_simple_expression,
    )

    assert count_expression_complexity("market_cap") >= 1
    assert count_expression_complexity("rank(roe_ttm)") >= 2
    assert count_expression_complexity("roc(close, 20)") >= 3
    assert is_simple_expression("market_cap")
    assert not is_simple_expression(
        "zscore(sma(rank(roc(close, 20)) - std(close, 60), 5)) + sqrt(volatility_20)",
        max_complexity=10,
    )
    assert expr_depth("rank(roe_ttm)") >= 1
    assert expr_depth("roc(close, 20)") >= 1
    assert expr_depth("a + b * c") == 0  # no parens


def test_expression_bank():
    from analysis_v2.ml.alpha_lab.mining.expression_bank import (
        ALLOWED_WINDOWS,
        BINARY_OPS,
        ROLLING_OPS,
        UNARY_OPS,
        seed_expressions,
    )

    assert len(UNARY_OPS) >= 5
    assert len(ROLLING_OPS) >= 10
    assert len(BINARY_OPS) == 4
    assert 3 in ALLOWED_WINDOWS
    assert 240 in ALLOWED_WINDOWS
    seeds = seed_expressions()
    assert len(seeds) >= 10
    assert all(isinstance(s, str) for s in seeds)


def test_ga_runner_minimal():
    """Minimal GA run with 1 generation to ensure pipeline works."""
    import numpy as np
    import pandas as pd

    from analysis_v2.ml.alpha_lab.mining.ga_runner import run_ga

    dates = pd.date_range("2025-01-01", periods=60, freq="D")
    syms = [f"{i:06d}.XSHE" for i in range(100)]
    rng = np.random.default_rng(42)
    panel = pd.DataFrame(
        rng.normal(size=(60 * 100, 3)),
        index=pd.MultiIndex.from_product([dates, syms], names=["date", "instrument"]),
        columns=["factor_a", "factor_b", "factor_c"],
    )
    returns = pd.DataFrame(
        rng.normal(size=(60 * 100, 1)),
        index=panel.index,
        columns=["future_return_1d"],
    )
    res = run_ga(
        factor_panel=panel,
        returns_panel=returns,
        base_factors=["factor_a", "factor_b", "factor_c"],
        population_size=5,
        n_generations=2,
        max_depth=2,
        eval_sample_ratio=1.0,
        seed=42,
    )
    assert res.error is None
    assert res.n_generations_run >= 1
    assert len(res.best_factors) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
