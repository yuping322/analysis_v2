"""P1 seam tests — compare_all must go through the strategy compiler.

Covers the two latent bugs of the old private path and the seam rule:

  1. Declarative strategies (directional_weights only) were silently
     skipped because ``resolve_strategy_weights`` read only ``weights``.
  2. The rebalance sweep was a no-op: ``"5d"/"20d"`` strings fell into
     ``factor_strategy._apply_rebalance``'s else branch (= daily).
  3. Seam rule (tech spec §3.1): comparison.py must not interpret
     StrategyMeta fields via its own composite/backtest path.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from analysis_v2.strategies.config import StrategyMeta


N_DAYS = 120
N_SYMS = 25
TOP_K = 5


@pytest.fixture(scope="module")
def panels() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-02", periods=N_DAYS)
    syms = [f"S{i:03d}" for i in range(N_SYMS)]
    close = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, (N_DAYS, N_SYMS)), axis=0)),
        index=dates,
        columns=syms,
    )
    f1 = pd.DataFrame(rng.normal(size=(N_DAYS, N_SYMS)), index=dates, columns=syms)
    f2 = pd.DataFrame(rng.normal(size=(N_DAYS, N_SYMS)), index=dates, columns=syms)
    return close, {"f1": f1, "f2": f2}


@pytest.fixture(scope="module")
def period(panels) -> list[tuple[str, str, str]]:
    close, _ = panels
    return [("all", str(close.index[0].date()), str(close.index[-1].date()))]


def _compare(panels, period, strategies, rebalances):
    from analysis_v2.strategies.comparison import compare_all

    close, factor_panels = panels
    return compare_all(
        close=close,
        factor_panels=factor_panels,
        strategies=strategies,
        periods=period,
        rebalances=rebalances,
        top_k=TOP_K,
    )


def test_directional_weights_strategy_not_skipped(panels, period) -> None:
    """Bug 2: declarative metas must enter the comparison, not be skipped."""
    meta = StrategyMeta(
        name="d_only",
        directional_weights={"f1": 1.0},
        min_factors_required=1,
    )
    results = _compare(panels, period, {"d_only": meta}, ["5d"])
    assert "d_only" not in results.get("_skipped", {}), (
        "directional_weights-only strategy was skipped"
    )
    assert "d_only" in results
    metrics = results["d_only"]["all"]["5d"]
    assert metrics["n_days"] > 0


def test_rebalance_sweep_is_effective(panels, period) -> None:
    """Bug 1: '5d' vs '20d' must produce different turnover, not identical runs."""
    meta = StrategyMeta(name="w_only", weights={"f1": 0.6, "f2": 0.4})
    results = _compare(panels, period, {"w_only": meta}, ["5d", "20d"])
    m5 = results["w_only"]["all"]["5d"]
    m20 = results["w_only"]["all"]["20d"]
    assert m5["avg_turnover"] != pytest.approx(m20["avg_turnover"]), (
        "rebalance sweep is a no-op: 5d and 20d turnover identical"
    )
    # Slower rebalance must trade less on average.
    assert m20["avg_turnover"] < m5["avg_turnover"]


def test_holdings_match_old_composite_ordering(panels) -> None:
    """Old build_composite vs compiled legacy path: same top-K selections.

    Full-coverage rank composite ordering is identical between the two
    formulas (they differ by an additive constant), so per-date holdings
    Jaccard should be ~1.0 (tolerance per I1: >= 0.95 on average).
    """
    from analysis_v2.factors.cross_section_ops import build_composite
    from analysis_v2.strategies.protocol import WeightedCompositeStrategy

    close, factor_panels = panels
    weights = {"f1": 0.6, "f2": 0.4}
    meta = StrategyMeta(name="w_only", weights=weights, top_k=TOP_K)

    composite_old = build_composite(factor_panels, weights, close)
    weights_new = WeightedCompositeStrategy(meta=meta).generate(factor_panels, close)

    jaccards: list[float] = []
    for date in close.index[::5]:
        old_top = set(composite_old.loc[date].nlargest(TOP_K).index)
        new_top = set(
            weights_new.loc[date][weights_new.loc[date] > 0].nlargest(TOP_K).index
        )
        if not old_top and not new_top:
            continue
        jaccards.append(len(old_top & new_top) / len(old_top | new_top))
    assert jaccards, "no dates compared"
    assert float(np.mean(jaccards)) >= 0.95


def test_algo_with_weights_compared_as_weight_proxy(panels, period) -> None:
    """Foundation audit A1: baseline entries carry both strategy_class and
    weights; compare_all must use the historical weight-proxy semantics,
    never instantiate the algorithm class."""
    meta = StrategyMeta(
        name="algo_w",
        weights={"f1": 1.0},
        # Nonexistent class: if compare_all tried to instantiate it,
        # compilation would fail and the period would be missing.
        strategy_class="no.such.module.NoSuchStrategy",
    )
    results = _compare(panels, period, {"algo_w": meta}, ["5d"])
    assert "algo_w" in results
    assert results["algo_w"]["all"]["5d"]["n_days"] > 0


def test_empty_strategies_dict_compares_nothing(panels, period) -> None:
    """Foundation audit A2: {} must not fall back to ALL_STRATEGIES."""
    results = _compare(panels, period, {}, ["5d"])
    assert [k for k in results if not k.startswith("_")] == []


def test_comparison_module_does_not_bypass_seam() -> None:
    """Seam rule: comparison.py must not use the private composite path."""
    from analysis_v2.strategies import comparison

    src = inspect.getsource(comparison)
    for forbidden in ("build_composite", "run_factor_strategy_backtest"):
        assert forbidden not in src, (
            f"comparison.py references {forbidden!r} — it must interpret "
            "strategies only through strategies.compiler.build_strategy "
            "(tech spec §3.1)"
        )
