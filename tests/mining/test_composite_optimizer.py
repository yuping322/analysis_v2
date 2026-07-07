"""Tests for mining/composite_optimizer.py"""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.mining.composite_optimizer import (
    build_composite,
    evaluate_composite,
    gated_composite,
    ols_ensemble,
    optimize_composite,
    perturb_weights,
    perturb_weights_random,
    select_low_correlation,
)


@pytest.fixture
def base_weights():
    return {"a": 0.4, "b": 0.3, "c": 0.3}


@pytest.fixture
def panels():
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    syms = ["A", "B", "C", "D"]
    rng = np.random.default_rng(42)
    return {f"f{i}": pd.DataFrame(rng.normal(size=(5, 4)), index=dates, columns=syms) for i in range(1, 4)}


@pytest.fixture
def returns(panels):
    rng = np.random.default_rng(7)
    p = list(panels.values())[0]
    return pd.DataFrame(rng.normal(0.001, 0.02, size=p.shape), index=p.index, columns=p.columns)


def test_perturb_weights_l1_normalized(base_weights):
    for v in perturb_weights(base_weights):
        assert abs(sum(abs(w) for w in v.values()) - 1.0) < 1e-9


def test_perturb_weights_preserves_sign(base_weights):
    for v in perturb_weights(base_weights):
        assert all(w > 0 for w in v.values())


def test_perturb_weights_seed_reproducible():
    a = perturb_weights({"x": 0.5, "y": 0.5}, seed=42)
    b = perturb_weights({"x": 0.5, "y": 0.5}, seed=42)
    assert a == b


def test_perturb_weights_random_within_bounds():
    out = perturb_weights_random({"a": 0.5, "b": 0.5}, 10, noise=0.15, seed=1)
    assert len(out) == 10
    for v in out:
        assert 0.35 < abs(v["a"]) < 0.65


def test_perturb_weights_random_invalid_noise():
    with pytest.raises(ValueError):
        perturb_weights_random({"a": 1.0}, 1, noise=1.5)


def test_build_composite_alignment(panels):
    p3 = panels["f3"].iloc[1:]
    out = build_composite({**panels, "f3": p3}, {"f1": 0.3, "f2": 0.3, "f3": 0.4})
    assert out.shape[0] == 4


def test_build_composite_single_factor(panels):
    out = build_composite(panels, {"f1": 1.0})
    pd.testing.assert_frame_equal(out, panels["f1"])


def test_build_composite_empty_overlap(panels):
    with pytest.raises(ValueError):
        build_composite(panels, {"unknown": 1.0})


def test_gated_composite_nulls_below_threshold(panels):
    gate = panels["f1"].copy()
    gate.iloc[:, :] = -1.0
    panels_with_gate = {**panels, "gate": gate}
    out = gated_composite(panels_with_gate, {"f1": 1.0, "f2": 1.0},
                          gate_factor="gate", gated_factors=["f1"],
                          threshold=0.0, null_when="below")
    pd.testing.assert_frame_equal(out, panels["f2"])


def test_gated_composite_above_mode(panels):
    gate = panels["f1"].copy()
    gate.iloc[:, :] = 2.0
    panels_with_gate = {**panels, "gate": gate}
    out = gated_composite(panels_with_gate, {"f1": 1.0},
                          gate_factor="gate", gated_factors=["f1"],
                          threshold=1.0, null_when="above")
    assert (out == 0).all().all()


def test_ols_ensemble_recovers_linear_target(panels):
    target = 2.0 * panels["f1"] + 3.0 * panels["f2"]
    out = ols_ensemble(panels, target, method="ols")
    assert abs(out["f1"] - 2.0) < 1e-6
    assert abs(out["f2"] - 3.0) < 1e-6
    assert abs(out["f3"]) < 1e-6


def test_ols_ensemble_empty_panels():
    with pytest.raises(ValueError):
        ols_ensemble({}, pd.DataFrame())


def test_select_low_correlation_greedy():
    rng = np.random.default_rng(1)
    f1 = pd.DataFrame(rng.normal(size=(10, 4)),
                      index=pd.date_range("2024-01-01", periods=10),
                      columns=["A", "B", "C", "D"])
    f2 = f1 * 0.95 + pd.DataFrame(rng.normal(0, 0.05, size=f1.shape),
                                  index=f1.index, columns=f1.columns)
    f3 = pd.DataFrame(rng.normal(size=f1.shape), index=f1.index, columns=f1.columns)
    ic_scores = {"f1": 0.10, "f2": 0.09, "f3": 0.05}
    out = select_low_correlation({"f1": f1, "f2": f2, "f3": f3}, ic_scores,
                                 min_ic=0.02, max_corr=0.70)
    assert "f1" in out
    assert "f2" not in out


def test_select_low_correlation_min_ic_filter():
    rng = np.random.default_rng(1)
    f1 = pd.DataFrame(rng.normal(size=(10, 4)),
                      index=pd.date_range("2024-01-01", periods=10),
                      columns=["A", "B"])
    ic_scores = {"f1": 0.01}
    out = select_low_correlation({"f1": f1}, ic_scores, min_ic=0.02)
    assert out == []


def test_evaluate_composite_min_dates(panels, returns):
    out = evaluate_composite(panels["f1"], returns, min_dates=100)
    assert out["score"] == 0.0


def test_optimize_composite_end_to_end(monkeypatch, panels, returns):
    def fake_get_many(names, start, end, **kw):
        return {n: panels[n] for n in names if n in panels}

    def fake_with_returns(names, start, end, **kw):
        return ({n: panels[n] for n in names if n in panels}, returns)

    import analysis_v2.core.factor_cache as fc
    monkeypatch.setattr(fc.FactorCache, "get_many", fake_get_many)
    monkeypatch.setattr(fc.FactorCache, "with_returns", fake_with_returns)

    result = optimize_composite(
        factor_names=["f1", "f2", "f3"],
        base_weights={"f1": 0.4, "f2": 0.3, "f3": 0.3},
        start="2024-01-01", end="2024-01-05",
        strategy="perturb", n_iterations=5, seed=42,
    )
    assert "best_weights" in result
    assert len(result["all_results"]) > 0
    assert abs(sum(abs(v) for v in result["best_weights"].values()) - 1.0) < 1e-6
