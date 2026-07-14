"""Strategy comparison tests — verifies compare_all and its helpers.

Tests:
  1. compute_ic returns correct structure for valid inputs
  2. compute_returns_panel produces forward returns
  3. resolve_strategy_weights handles both StrategyMeta and raw dicts
  4. compare_all runs without errors
  5. results_to_dataframe flattening
  6. print_summary does not crash
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform.components.strategy.comparison import (
    StrategyComparisonComponent,
    compare_all,
    compute_ic,
    compute_returns_panel,
    print_summary,
    resolve_strategy_weights,
    results_to_dataframe,
)
from analysis_v2.ml.platform.components.strategy.strategy_registry import (
    ALL_STRATEGIES,
    BT_PERIODS,
    StrategyMeta,
    get_weights,
)


# ═══════════════════════════════════════════════════════════════════════
#  compute_ic
# ═══════════════════════════════════════════════════════════════════════


def test_compute_ic_structure(close_panel, seed):
    """compute_ic returns dict with all expected keys."""
    rng = np.random.default_rng(seed)
    n = min(100, len(close_panel))
    k = 20
    fp = pd.DataFrame(rng.uniform(0, 1, size=(n, k)),
                      index=close_panel.iloc[:n].index,
                      columns=close_panel.columns[:k])
    rets = compute_returns_panel(close_panel.iloc[:n, :k])
    ic = compute_ic(fp, rets)

    expected_keys = {"ic_mean", "ic_std", "ic_ir", "ic_positive_pct", "n_days"}
    assert set(ic.keys()) == expected_keys, f"IC keys mismatch: {set(ic.keys())}"
    assert ic["n_days"] > 0
    assert np.isfinite(ic["ic_mean"])


def test_compute_ic_no_overlap():
    """No overlapping symbols returns zero IC."""
    dates = pd.bdate_range("2024-01-01", periods=50)
    fp = pd.DataFrame(np.random.default_rng(42).uniform(0, 1, (50, 5)),
                      index=dates, columns=["A.SZ", "B.SZ", "C.SZ", "D.SZ", "E.SZ"])
    rets = pd.DataFrame(np.random.default_rng(99).uniform(-0.02, 0.02, (50, 5)),
                        index=dates, columns=["X.SZ", "Y.SZ", "Z.SZ", "W.SZ", "V.SZ"])
    ic = compute_ic(fp, rets)
    assert ic["ic_mean"] == 0.0
    assert ic["n_days"] == 0


# ═══════════════════════════════════════════════════════════════════════
#  compute_returns_panel
# ═══════════════════════════════════════════════════════════════════════


def test_compute_returns_panel_shape(close_panel):
    """Returns panel has same shape as input close panel."""
    rets = compute_returns_panel(close_panel)
    assert rets.shape == close_panel.shape
    assert rets.index.equals(close_panel.index)
    assert rets.columns.equals(close_panel.columns)


def test_compute_returns_panel_forward(close_panel):
    """Returns are forward-looking — ret[t] = close[t+1]/close[t] - 1.

    This means the last date should be NaN (no forward price).
    """
    rets = compute_returns_panel(close_panel)
    assert rets.index[-1] == close_panel.index[-1]
    # All values on last date should be NaN (or fillna)
    # Since fillna=0.0, we expect 0.0 for the last day
    assert rets.iloc[-1].sum() == 0.0


# ═══════════════════════════════════════════════════════════════════════
#  resolve_strategy_weights
# ═══════════════════════════════════════════════════════════════════════


def test_resolve_strategy_weights_from_none():
    """resolve_strategy_weights(None) returns weights for all strategies."""
    resolved = resolve_strategy_weights(None)
    for name, meta in ALL_STRATEGIES.items():
        assert name in resolved, f"Missing strategy '{name}' in resolved weights"
        assert isinstance(resolved[name], dict)
        if meta.weights:
            assert len(resolved[name]) > 0, (
                f"Strategy '{name}' has non-empty weights in registry "
                f"but resolved to empty dict"
            )


def test_resolve_strategy_weights_custom_dict():
    """resolve_strategy_weights handles raw weight dicts."""
    custom = {"MyStrategy": {"f1": 0.5, "f2": 0.5}}
    resolved = resolve_strategy_weights(custom)
    assert "MyStrategy" in resolved
    assert resolved["MyStrategy"] == {"f1": 0.5, "f2": 0.5}


def test_resolve_strategy_weights_strategy_meta():
    """resolve_strategy_weights extracts weights from StrategyMeta dict."""
    from analysis_v2.ml.platform.components.strategy.config import StrategyMeta
    sm = StrategyMeta(name="Test", display="Test", group="single",
                      weights={"f1": 1.0})
    resolved = resolve_strategy_weights({"Test": sm})
    assert resolved["Test"] == {"f1": 1.0}


# ═══════════════════════════════════════════════════════════════════════
#  compare_all
# ═══════════════════════════════════════════════════════════════════════


def test_compare_all_basic(close_panel, seed):
    """compare_all returns expected nested structure with valid metrics."""
    rng = np.random.default_rng(seed)
    n = min(60, len(close_panel))
    k = 20
    close = close_panel.iloc[:n, :k]

    factors = {
        "f1": pd.DataFrame(rng.uniform(0, 1, size=(n, k)),
                           index=close.index, columns=close.columns),
        "f2": pd.DataFrame(rng.uniform(0, 1, size=(n, k)),
                           index=close.index, columns=close.columns),
    }
    strategies = {"StratA": {"f1": 1.0}, "StratB": {"f1": 0.5, "f2": 0.5}}
    periods = [("P1", "2024-01-01", "2024-02-01")]

    results = compare_all(
        close, factors, strategies,
        periods=periods, rebalances=["10d"],
        top_k=5, cost_bp=0.0, include_ic=False,
    )

    assert "StratA" in results
    assert "StratB" in results
    assert "P1" in results["StratA"]
    assert "10d" in results["StratA"]["P1"]
    assert "total_return" in results["StratA"]["P1"]["10d"]


def test_compare_all_include_ic(close_panel, seed):
    """compare_all with include_ic=True includes _ic_meta key."""
    rng = np.random.default_rng(seed)
    n = min(60, len(close_panel))
    k = 20
    close = close_panel.iloc[:n, :k]
    factors = {
        "f1": pd.DataFrame(rng.uniform(0, 1, size=(n, k)),
                           index=close.index, columns=close.columns),
    }
    strategies = {"StratA": {"f1": 1.0}}
    periods = [("P1", "2024-01-01", "2024-02-01")]

    results = compare_all(
        close, factors, strategies,
        periods=periods, rebalances=["10d"],
        top_k=5, include_ic=True,
    )

    assert "_ic_meta" in results
    assert "f1" in results["_ic_meta"]
    assert "ic_mean" in results["_ic_meta"]["f1"]


# ═══════════════════════════════════════════════════════════════════════
#  results_to_dataframe
# ═══════════════════════════════════════════════════════════════════════


def test_results_to_dataframe_structure(close_panel, seed):
    """results_to_dataframe flattens nested dict to DataFrame."""
    rng = np.random.default_rng(seed)
    n = min(60, len(close_panel))
    k = 20
    close = close_panel.iloc[:n, :k]
    factors = {"f1": pd.DataFrame(rng.uniform(0, 1, size=(n, k)),
                                   index=close.index, columns=close.columns)}
    strategies = {"StratA": {"f1": 1.0}}
    periods = [("P1", "2024-01-01", "2024-02-01")]

    results = compare_all(close, factors, strategies,
                          periods=periods, rebalances=["10d", "5d"],
                          top_k=5)

    df = results_to_dataframe(results)
    assert isinstance(df, pd.DataFrame)
    # Expect 1 strategy * 1 period * 2 rebalances = 2 rows
    assert len(df) == 2, f"Expected 2 rows, got {len(df)}"
    assert "strategy" in df.columns
    assert "period" in df.columns
    assert "rebalance" in df.columns
    assert "total_return" in df.columns


def test_results_to_dataframe_ic_excluded():
    """_ic_meta entries are excluded from the flattened DataFrame."""
    results = {
        "StratA": {"P1": {"10d": {"total_return": 0.05}}},
        "_ic_meta": {"f1": {"ic_mean": 0.02}},
    }
    df = results_to_dataframe(results)
    assert "StratA" in df["strategy"].values
    assert "_ic_meta" not in df.columns.to_list()


# ═══════════════════════════════════════════════════════════════════════
#  print_summary
# ═══════════════════════════════════════════════════════════════════════


def test_print_summary_no_crash(close_panel, seed, capsys):
    """print_summary should not raise (output goes to stdout)."""
    rng = np.random.default_rng(seed)
    n = min(60, len(close_panel))
    k = 20
    close = close_panel.iloc[:n, :k]
    factors = {"f1": pd.DataFrame(rng.uniform(0, 1, size=(n, k)),
                                   index=close.index, columns=close.columns)}
    strategies = {"StratA": {"f1": 1.0}}
    periods = [("P1", "2024-01-01", "2024-02-01")]

    results = compare_all(close, factors, strategies,
                          periods=periods, rebalances=["10d"], top_k=5)

    # Should not raise
    print_summary(results, strategies=strategies)

    captured = capsys.readouterr()
    assert "StratA" in captured.out or captured.out == ""


# ═══════════════════════════════════════════════════════════════════════
#  StrategyComparisonComponent
# ═══════════════════════════════════════════════════════════════════════


def test_component_no_close_panel():
    """Component without close_panel returns empty DataFrame."""
    class _EmptyContext:
        def panel(self, name: str) -> pd.DataFrame:
            raise KeyError(name)
        metadata = {}

    comp = StrategyComparisonComponent(top_k=5)
    df = comp(_EmptyContext())
    assert df.empty
