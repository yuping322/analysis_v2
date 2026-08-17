"""Basic tests for the strategy composition framework.

Does not import analysis_v2.backtesting.__init__ (which pulls in a
currently-broken strategies.strategy_a module).  Instead imports
strategy_compose directly.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Import strategy_compose directly, bypassing backtesting/__init__.py which
# has a pre-existing broken import chain (strategies.strategy_a).  We do this
# by registering a stub `analysis_v2.backtesting` package pointing at the
# real directory, then importing strategy_compose normally.
_AV2 = Path(__file__).resolve().parent.parent / "analysis_v2"
_BT_DIR = _AV2 / "backtesting"

if "analysis_v2.backtesting" not in sys.modules:
    # real backtesting package may be importable via analysis_v2 itself;
    # only stub if not already loaded
    sys.path.insert(0, str(_AV2.parent))
    try:
        importlib.import_module("analysis_v2.backtesting")
    except Exception:
        pkg = types.ModuleType("analysis_v2.backtesting")
        pkg.__path__ = [str(_BT_DIR)]
        sys.modules["analysis_v2.backtesting"] = pkg

importlib.import_module("analysis_v2.backtesting.strategy_compose")
from analysis_v2.backtesting.strategy_compose import (
    Strategy,
    backtest_strategy,
    compare_strategies,
    compose_factors,
)


# --- fixtures ---------------------------------------------------------------


@pytest.fixture
def symbols() -> list[str]:
    return [f"s{i:03d}" for i in range(30)]


@pytest.fixture
def dates() -> pd.DatetimeIndex:
    return pd.bdate_range("2025-01-02", periods=60)


@pytest.fixture
def factor_a(symbols, dates) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        rng.normal(size=(len(dates), len(symbols))), index=dates, columns=symbols
    )


@pytest.fixture
def factor_b(symbols, dates) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        rng.normal(size=(len(dates), len(symbols))), index=dates, columns=symbols
    )


@pytest.fixture
def returns_panel(symbols, dates) -> pd.DataFrame:
    rng = np.random.default_rng(2)
    return pd.DataFrame(
        rng.normal(scale=0.01, size=(len(dates), len(symbols))),
        index=dates,
        columns=symbols,
    )


# --- dataclass --------------------------------------------------------------


def test_strategy_defaults():
    s = Strategy(name="s1", factors=["pb_ratio"])
    assert s.composite_method == "equal_weight"
    assert s.top_k == 20
    assert s.rebalance_days == 20
    assert s.direction == "long"
    assert s.commission_bps == 3.0
    assert s.benchmark == "000300.SH"
    assert s.commission == pytest.approx(0.0003)
    assert s.has_regime is False


def test_strategy_regime_map_merges_cash_rules():
    s = Strategy(
        name="s2",
        factors=["f1"],
        regime_rules={"trending": {"position_size": 1.0}},
        cash_rules={"CRASH": 0.5, "trending": 0.1},
    )
    rm = s.regime_map()
    assert rm["trending"]["position_size"] == 1.0
    assert rm["trending"]["cash_pct"] == 0.1
    assert rm["CRASH"]["cash_pct"] == 0.5
    assert s.has_regime is True


def test_rebalance_keyword():
    s = Strategy(name="s", factors=["f"])
    s.rebalance_days = 1
    assert s.rebalance_keyword() == "daily"
    s.rebalance_days = 5
    assert s.rebalance_keyword() == "weekly"
    s.rebalance_days = 20
    assert s.rebalance_keyword() == "monthly"


# --- equal_weight -----------------------------------------------------------


def test_compose_equal_weight_shape(factor_a, factor_b):
    s = Strategy(name="eq", factors=["a", "b"], composite_method="equal_weight")
    out = compose_factors(s, {"a": factor_a, "b": factor_b})
    assert isinstance(out, pd.DataFrame)
    assert out.shape == factor_a.shape
    assert not out.isna().any().any()


def test_compose_equal_weight_average_property(factor_a):
    """Equal weight of z-scored identical factors should give ~0 composite."""
    s = Strategy(name="eq", factors=["a", "b"])
    out = compose_factors(s, {"a": factor_a, "b": factor_a})
    assert out.values.mean() == pytest.approx(0.0, abs=1e-9)


# --- rank_composite ---------------------------------------------------------


def test_compose_rank_in_unit_interval(factor_a, factor_b):
    s = Strategy(name="rk", factors=["a", "b"], composite_method="rank_composite")
    out = compose_factors(s, {"a": factor_a, "b": factor_b})
    assert out.values.min() >= 0.0 - 1e-9
    assert out.values.max() <= 1.0 + 1e-9


# --- ic_weighted ------------------------------------------------------------


def test_compose_ic_weighted_without_returns_falls_back(factor_a, factor_b):
    s = Strategy(name="ic", factors=["a", "b"], composite_method="ic_weighted")
    out = compose_factors(s, {"a": factor_a, "b": factor_b})
    assert out.shape == factor_a.shape
    assert np.isfinite(out.values).all()


def test_compose_ic_weighted_with_returns(factor_a, factor_b, returns_panel):
    s = Strategy(name="ic", factors=["a", "b"], composite_method="ic_weighted")
    out = compose_factors(
        s,
        {"a": factor_a, "b": factor_b},
        returns_panel=returns_panel,
    )
    assert out.shape == factor_a.shape
    assert np.isfinite(out.values).all()


# --- pc1_anchor & pca_ridge --------------------------------------------------


def test_compose_pc1_anchor_shape(factor_a, factor_b):
    s = Strategy(name="pc1", factors=["a", "b"], composite_method="pc1_anchor")
    out = compose_factors(s, {"a": factor_a, "b": factor_b})
    assert out.shape == factor_a.shape


def test_compose_pca_ridge_with_returns(factor_a, factor_b, returns_panel):
    s = Strategy(name="pca", factors=["a", "b"], composite_method="pca_ridge")
    out = compose_factors(
        s,
        {"a": factor_a, "b": factor_b},
        returns_panel=returns_panel,
    )
    assert out.shape == factor_a.shape


# --- backtest_strategy ------------------------------------------------------


def test_backtest_long_short_smoke(factor_a, factor_b, returns_panel):
    s = Strategy(
        name="ls",
        factors=["a", "b"],
        composite_method="equal_weight",
        direction="long_short",
        top_k=10,
    )
    r = backtest_strategy(
        s,
        factor_panels={"a": factor_a, "b": factor_b},
        returns_panel=returns_panel,
    )
    for key in (
        "equity_curve",
        "sharpe",
        "max_drawdown",
        "annual_return",
        "turnover",
        "regime_breakdown",
        "final_nav",
        "n_dates",
        "strategy_name",
    ):
        assert key in r, f"missing key: {key}"
    assert r["strategy_name"] == "ls"
    assert r["n_dates"] >= 1
    assert isinstance(r["equity_curve"], list)


# --- compare_strategies -----------------------------------------------------


def test_compare_strategies_dataframe(factor_a, factor_b, returns_panel):
    s1 = Strategy(
        name="eq",
        factors=["a", "b"],
        composite_method="equal_weight",
        direction="long_short",
    )
    s2 = Strategy(
        name="rk",
        factors=["a", "b"],
        composite_method="rank_composite",
        direction="long_short",
    )
    df = compare_strategies(
        [s1, s2],
        factor_panels={"a": factor_a, "b": factor_b},
        returns_panel=returns_panel,
    )
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    assert {
        "strategy",
        "composite_method",
        "sharpe",
        "annual_return",
        "max_drawdown",
    } <= set(df.columns)
