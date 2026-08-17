"""Tests for factors/composite/gated_builder.py."""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors.composite.gated_builder import (
    CompositeSearchConfig,
    GateCondition,
    GatedCompositeBuilder,
    GatedConfig,
    build_composite_from_config,
    search_composite_factors,
)


# ── GateCondition ───────────────────────────────────────────────


def test_gate_condition_evaluate():
    series = pd.Series([1.0, 2.0, 3.0, 0.5])
    assert list(GateCondition("x", "gt", 1.0).evaluate(series)) == [
        False,
        True,
        True,
        False,
    ]
    assert list(GateCondition("x", "lt", 2.0).evaluate(series)) == [
        True,
        False,
        False,
        True,
    ]
    assert list(GateCondition("x", "gte", 2.0).evaluate(series)) == [
        False,
        True,
        True,
        False,
    ]
    assert list(GateCondition("x", "lte", 2.0).evaluate(series)) == [
        True,
        True,
        False,
        True,
    ]
    assert list(GateCondition("x", "eq", 2.0).evaluate(series)) == [
        False,
        True,
        False,
        False,
    ]
    assert list(GateCondition("x", "neq", 2.0).evaluate(series)) == [
        True,
        False,
        True,
        True,
    ]

    nan_series = pd.Series([1.0, np.nan, 3.0])
    assert list(GateCondition("x", "isna").evaluate(nan_series)) == [False, True, False]
    assert list(GateCondition("x", "notna").evaluate(nan_series)) == [True, False, True]


def test_gate_condition_unknown_op():
    with pytest.raises(ValueError, match="Unknown gate op"):
        GateCondition("x", "unknown_op").evaluate(pd.Series([1.0]))


# ── GatedConfig ─────────────────────────────────────────────────


def test_gated_config_valid():
    cfg = GatedConfig(
        gates={"f1": GateCondition("g1", "gt", 0)},
        weights={"f1": 0.5, "f2": 0.5},
        normalize="zscore",
    )
    assert cfg.normalize == "zscore"


def test_gated_config_invalid_normalize():
    with pytest.raises(ValueError, match="normalize"):
        GatedConfig(weights={"f1": 1.0}, normalize="invalid")


# ── GatedCompositeBuilder ───────────────────────────────────────


def test_gated_builder_basic():
    dates = pd.date_range("2026-01-01", periods=5)
    symbols = ["A", "B", "C"]
    panels = {
        "f1": pd.DataFrame(np.random.rand(5, 3), index=dates, columns=symbols),
        "f2": pd.DataFrame(np.random.rand(5, 3), index=dates, columns=symbols),
    }
    config = GatedConfig(
        gates={"f1": GateCondition("f2", "gt", 0.3)},
        weights={"f1": 0.6, "f2": 0.4},
    )
    builder = GatedCompositeBuilder(config)
    result = builder.build(panels)

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (5, 3)
    assert not result.isna().all().all()


def test_gated_builder_single_factor():
    dates = pd.date_range("2026-01-01", periods=3)
    symbols = ["A", "B"]
    panels = {
        "f1": pd.DataFrame(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], index=dates, columns=symbols
        )
    }
    config = GatedConfig(weights={"f1": 1.0})
    builder = GatedCompositeBuilder(config)
    result = builder.build(panels)

    assert isinstance(result, pd.DataFrame)
    assert not result.empty


def test_gated_builder_no_overlapping_factors():
    panels = {
        "f1": pd.DataFrame({"A": [1.0]}, index=pd.date_range("2026-01-01", periods=1))
    }
    config = GatedConfig(weights={"missing": 1.0})
    builder = GatedCompositeBuilder(config)
    with pytest.raises(ValueError, match="No overlapping factors"):
        builder.build(panels)


def test_gated_builder_missing_gate_factor():
    dates = pd.date_range("2026-01-01", periods=2)
    panels = {
        "f1": pd.DataFrame({"A": [1.0, 2.0]}, index=dates),
        "f2": pd.DataFrame({"A": [3.0, 4.0]}, index=dates),
    }
    config = GatedConfig(
        gates={"f1": GateCondition("nonexistent", "gt", 0)},
        weights={"f1": 1.0, "f2": 0.5},
    )
    builder = GatedCompositeBuilder(config)
    with pytest.raises(KeyError, match="Gate factor"):
        builder.build(panels)


def test_gated_builder_no_common_symbols():
    panels = {
        "f1": pd.DataFrame({"A": [1.0]}, index=pd.date_range("2026-01-01", periods=1)),
        "f2": pd.DataFrame({"B": [2.0]}, index=pd.date_range("2026-01-01", periods=1)),
    }
    config = GatedConfig(weights={"f1": 1.0, "f2": 1.0})
    builder = GatedCompositeBuilder(config)
    with pytest.raises(ValueError, match="overlapping"):
        builder.build(panels)


# ── build_composite_from_config ─────────────────────────────────


def test_build_composite_from_config():
    dates = pd.date_range("2026-01-01", periods=4)
    symbols = ["A", "B"]
    panels = {
        "f1": pd.DataFrame(np.random.rand(4, 2), index=dates, columns=symbols),
        "f2": pd.DataFrame(np.random.rand(4, 2), index=dates, columns=symbols),
    }
    composite = build_composite_from_config(
        panels, {"f1": 0.5, "f2": 0.5}, normalize="rank"
    )
    assert isinstance(composite, pd.DataFrame)
    assert composite.shape == (4, 2)


# ── search_composite_factors ────────────────────────────────────


def test_search_composite_factors_basic():
    dates = pd.date_range("2026-01-01", periods=60, freq="D")
    symbols = [f"S{i}" for i in range(30)]
    np.random.seed(42)
    panels = {
        "f1": pd.DataFrame(
            np.random.randn(60, 30).cumsum(axis=0), index=dates, columns=symbols
        ),
        "f2": pd.DataFrame(
            np.random.randn(60, 30).cumsum(axis=0), index=dates, columns=symbols
        ),
        "f3": pd.DataFrame(
            np.random.randn(60, 30).cumsum(axis=0), index=dates, columns=symbols
        ),
    }
    ret = pd.DataFrame(
        np.random.randn(60, 30) * 0.02,
        index=dates,
        columns=symbols,
    )

    config = CompositeSearchConfig(
        factor_pool=["f1", "f2", "f3"],
        weight_methods=["equal", "ic_weighted"],
        top_k=3,
    )
    result = search_composite_factors(panels, ret, config)
    assert isinstance(result, pd.DataFrame)
    assert not result.empty
    assert "method" in result.columns


def test_search_composite_factors_too_few():
    config = CompositeSearchConfig(factor_pool=["f1"])
    with pytest.raises(ValueError, match="at least 2 factors"):
        search_composite_factors({"f1": pd.DataFrame()}, pd.DataFrame(), config)
