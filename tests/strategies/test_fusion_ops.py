"""T9 fusion ops — corr_penalized / return_drawdown_ratio / cap_weights /
decay_gated (docs/plans/backend_tasks/T9_fusion_ops.md).

Covers the T9 §5 acceptance criteria:

  1. all four names resolve via ``resolve_compose_op``
  2. corr_penalized: an independent signal outweighs two duplicated ones
  3. cap_weights: max(weight) <= cap and sum(weight) == 1 (tol < 1e-9)
  4. cap_weights: 100 random extreme inputs converge, no infinite loop
  5. decay_gated: a decaying signal's multiplier steps down by tier
  6. decay_gated actually calls DecayMonitor (not a reimplementation)
  7. stacking: cap_weights(corr_penalized(...)) satisfies both 2 and 3
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from analysis_v2.strategies._runtime.registry import get_compose_op
from analysis_v2.strategies._runtime.weight.compose import (
    _decay_tier,
    cap_weight_vector,
    cap_weights,
    compute_corr_penalized_weights,
    compute_decay_multipliers,
    compute_return_drawdown_weights,
    corr_penalized_compose,
    decay_gated,
    equal_compose,
    resolve_compose_op,
    return_drawdown_ratio_compose,
)
from analysis_v2.strategies.config import StrategyMeta
from analysis_v2.strategies.risk.decay_monitor import DecayConfig, DecayMonitor

# ═══════════════════════════════════════════════════════════════════════════
# 1. registry resolution
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize(
    "name", ["corr_penalized", "return_drawdown_ratio", "cap_weights", "decay_gated"]
)
def test_all_four_ops_resolve(name: str) -> None:
    op = resolve_compose_op(name)
    assert op is not None
    assert get_compose_op(name) is op


# ═══════════════════════════════════════════════════════════════════════════
# 2. corr_penalized — independent signal outweighs two duplicates
# ═══════════════════════════════════════════════════════════════════════════


def _corr_penalized_fixture(n_dates: int = 40, n_symbols: int = 30):
    """3 signals: ``a``/``b`` near-perfectly correlated, ``c`` independent.

    ``returns`` is driven mostly by the same underlying factor as ``c``
    (weight 0.7) and less by ``a``/``b``'s underlying factor (weight 0.3),
    so ``c`` has the strongest raw IC *and* is uncorrelated with ``a``/``b``
    — the two properties needed to unambiguously beat both duplicates after
    the correlation penalty (empirically verified: with seed 42 this gives
    ic_mean ~= {a: 0.25, b: 0.25, c: 0.74} and corr(a,b) ~= 1.0,
    corr(a,c) ~= corr(b,c) ~= -0.10).
    """
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    symbols = [f"S{i:03d}" for i in range(n_symbols)]
    alpha1 = rng.normal(size=n_symbols)
    alpha2 = rng.normal(size=n_symbols)

    noise_r = rng.normal(scale=0.3, size=(n_dates, n_symbols))
    returns = pd.DataFrame(
        0.3 * alpha1 + 0.7 * alpha2 + noise_r, index=dates, columns=symbols
    )

    noise_a = rng.normal(scale=0.3, size=(n_dates, n_symbols))
    factor_a = pd.DataFrame(alpha1 + noise_a, index=dates, columns=symbols)
    factor_b = factor_a + pd.DataFrame(
        rng.normal(scale=0.01, size=(n_dates, n_symbols)), index=dates, columns=symbols
    )
    noise_c = rng.normal(scale=0.3, size=(n_dates, n_symbols))
    factor_c = pd.DataFrame(alpha2 + noise_c, index=dates, columns=symbols)

    close = pd.DataFrame(
        100 + rng.normal(size=(n_dates, n_symbols)).cumsum(axis=0),
        index=dates,
        columns=symbols,
    )
    return {"a": factor_a, "b": factor_b, "c": factor_c}, returns, close


def test_corr_penalized_independent_signal_gets_higher_weight() -> None:
    factor_panels, returns, _close = _corr_penalized_fixture()
    weights = compute_corr_penalized_weights(
        factor_panels, returns, clip_ic=1.0, gamma=4.0
    )
    assert set(weights) == {"a", "b", "c"}
    # independent signal beats BOTH members of the correlated pair
    assert weights["c"] > weights["a"]
    assert weights["c"] > weights["b"]
    # sanity: the duplicate that's processed second is crushed relative to
    # the one processed first (both had ~equal raw IC)
    assert min(weights["a"], weights["b"]) < 0.5 * max(weights["a"], weights["b"])


def test_corr_penalized_weights_sum_to_one_in_magnitude() -> None:
    factor_panels, returns, _close = _corr_penalized_fixture()
    weights = compute_corr_penalized_weights(factor_panels, returns)
    assert sum(abs(v) for v in weights.values()) == pytest.approx(1.0, abs=1e-9)


def test_corr_penalized_compose_op_shape_and_requires_returns() -> None:
    factor_panels, returns, close = _corr_penalized_fixture()
    meta = StrategyMeta(name="t", directional_weights={"a": 1, "b": 1, "c": 1})
    out = corr_penalized_compose(factor_panels, returns, close, meta)
    assert out.shape == close.shape
    with pytest.raises(ValueError, match="returns_panel"):
        corr_penalized_compose(factor_panels, None, close, meta)


# ═══════════════════════════════════════════════════════════════════════════
# return_drawdown_ratio
# ═══════════════════════════════════════════════════════════════════════════


def test_return_drawdown_ratio_prefers_smoother_curve() -> None:
    idx = pd.bdate_range("2024-01-01", periods=100)
    good = pd.Series(1.0 + np.linspace(0.0, 0.5, 100), index=idx)  # smooth, no drawdown
    bad_vals = np.concatenate(
        [
            np.linspace(1.0, 1.3, 30),
            np.linspace(1.3, 0.8, 30),  # ~38% drawdown
            np.linspace(0.8, 1.05, 40),
        ]
    )
    bad = pd.Series(bad_vals, index=idx)
    weights = compute_return_drawdown_weights({"good": good, "bad": bad}, window=100)
    assert weights["good"] > weights["bad"]
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-9)


def test_return_drawdown_ratio_requires_explicit_opt_in() -> None:
    factor_panels, returns, close = _corr_penalized_fixture()
    meta = StrategyMeta(name="t", directional_weights={"a": 1, "b": 1, "c": 1})
    with pytest.raises(ValueError, match="use_ic_proxy"):
        return_drawdown_ratio_compose(factor_panels, returns, close, meta)
    # explicit opt-in works
    out = return_drawdown_ratio_compose(
        factor_panels, returns, close, meta, use_ic_proxy=True
    )
    assert out.shape == close.shape


# ═══════════════════════════════════════════════════════════════════════════
# 3 & 4. cap_weights — cap satisfied + convergence on random extreme inputs
# ═══════════════════════════════════════════════════════════════════════════


def test_cap_weight_vector_respects_cap_and_normalizes() -> None:
    weights = {"a": 0.7, "b": 0.2, "c": 0.1}
    capped = cap_weight_vector(weights, cap=0.4)
    assert max(capped.values()) <= 0.4 + 1e-9
    assert sum(capped.values()) == pytest.approx(1.0, abs=1e-9)
    # the excess from "a" must have flowed to b/c
    assert capped["a"] == pytest.approx(0.4, abs=1e-9)
    assert capped["b"] > 0.2
    assert capped["c"] > 0.1


def test_cap_weight_vector_preserves_sign() -> None:
    capped = cap_weight_vector({"a": 0.9, "b": -0.08, "c": 0.02}, cap=0.5)
    assert capped["a"] > 0
    assert capped["b"] < 0
    assert capped["c"] > 0
    assert sum(abs(v) for v in capped.values()) == pytest.approx(1.0, abs=1e-9)


def test_cap_weight_vector_infeasible_cap_raises() -> None:
    with pytest.raises(ValueError, match="infeasible"):
        cap_weight_vector({"a": 1.0, "b": 1.0}, cap=0.3)


def test_cap_weight_vector_invalid_cap_raises() -> None:
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        cap_weight_vector({"a": 1.0}, cap=0.0)
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        cap_weight_vector({"a": 1.0}, cap=1.5)


def test_cap_weight_vector_convergence_on_100_random_extreme_inputs() -> None:
    """One signal's raw weight dwarfs the others — must still converge."""
    rng = np.random.default_rng(123)
    for _ in range(100):
        n = int(rng.integers(3, 12))
        cap = float(rng.uniform(1.0 / n + 1e-6, 1.0))
        raw = rng.exponential(scale=1.0, size=n)
        raw[0] *= 1000.0  # one signal's IC far exceeds the others
        weights = {f"s{i}": float(v) for i, v in enumerate(raw)}
        capped = cap_weight_vector(weights, cap)
        assert max(capped.values()) <= cap + 1e-9
        assert sum(capped.values()) == pytest.approx(1.0, abs=1e-9)


def test_cap_weights_requires_factor_weights_hook() -> None:
    with pytest.raises(TypeError, match="factor_weights"):
        cap_weights(equal_compose, 0.3)


def test_cap_weights_wraps_corr_penalized_end_to_end() -> None:
    factor_panels, returns, close = _corr_penalized_fixture()
    meta = StrategyMeta(name="t", directional_weights={"a": 1, "b": 1, "c": 1})
    wrapped = cap_weights(corr_penalized_compose, 0.5)
    weights = wrapped.factor_weights(factor_panels, returns, close, meta)
    assert max(weights.values()) <= 0.5 + 1e-9
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-9)
    out = wrapped(factor_panels, returns, close, meta)
    assert out.shape == close.shape


# ═══════════════════════════════════════════════════════════════════════════
# 5 & 6. decay_gated — tiered downgrade, reuses DecayMonitor
# ═══════════════════════════════════════════════════════════════════════════


def _seed_cert(cert_dir: Path, name: str, oos_sharpe: float) -> None:
    cert_dir.mkdir(parents=True, exist_ok=True)
    (cert_dir / f"{name}.json").write_text(
        json.dumps(
            {
                "pass_gate": True,
                "n_windows": 5,
                "oos_sharpe": oos_sharpe,
                "oos_return": 0.10,
                "oos_sharpe_std": 0.05,
                "is_sharpe": 1.5,
                "sharpe_decay_rate": 0.2,
                "oos_rank_ic": 0.05,
                "ic_decay_rate": 0.2,
                "direction_consistency": 0.8,
                "oos_data_insufficient": False,
                "failure_reasons": [],
                "window_results": [],
            }
        )
    )


def _decaying_signal_panel(
    mix: float, noise_scale: float, seed: int, returns: pd.DataFrame
) -> pd.DataFrame:
    """A factor panel whose predictive strength is controlled by ``mix``.

    ``mix`` close to 1 -> tightly tracks ``returns`` (strong, stable IC);
    close to 0 -> mostly noise (weak IC). Used to simulate a signal's
    predictive Sharpe decaying across successive monitoring snapshots.
    """
    rng = np.random.default_rng(seed)
    noise = pd.DataFrame(
        rng.normal(scale=noise_scale, size=returns.shape),
        index=returns.index,
        columns=returns.columns,
    )
    return returns.mul(mix) + noise


def _decay_fixture_returns(n_dates: int = 60, n_symbols: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    symbols = [f"S{i:03d}" for i in range(n_symbols)]
    return pd.DataFrame(
        rng.normal(scale=0.02, size=(n_dates, n_symbols)), index=dates, columns=symbols
    )


def test_decay_gated_multiplier_steps_down_by_tier(tmp_path: Path) -> None:
    """A signal whose predictive strength decays across 4 snapshots gets
    multiplier 1.0 -> 0.5 -> 0.2 -> 0.0 (healthy -> warning -> degraded ->
    dead), matching T9 §3.1④'s fixed tier multipliers."""
    cert_dir = tmp_path / "cert"
    state_dir = tmp_path / "state"
    _seed_cert(cert_dir, "sig1", oos_sharpe=100.0)
    monitor = DecayMonitor(
        certificate_dir=cert_dir,
        state_dir=state_dir,
        config=DecayConfig(decay_retire_ratio=0.3, decay_retire_streak=2),
    )
    returns = _decay_fixture_returns()

    snapshots = [
        ("healthy", 0.9, 0.01, 1, 1.0),
        ("warning", 0.5, 0.02, 2, 0.5),
        ("degraded", 0.15, 0.03, 3, 0.2),
        ("dead", 0.02, 0.05, 4, 0.0),
    ]
    observed: list[float] = []
    for _label, mix, noise_scale, seed, expected_mult in snapshots:
        panel = _decaying_signal_panel(mix, noise_scale, seed, returns)
        mult = compute_decay_multipliers({"sig1": panel}, returns, monitor=monitor)
        observed.append(mult["sig1"])
        assert mult["sig1"] == pytest.approx(expected_mult), (
            f"{_label}: expected {expected_mult}, got {mult['sig1']}"
        )

    # Weight strictly (non-strictly for the two ties allowed by design)
    # decreases across the decay progression.
    assert observed == sorted(observed, reverse=True)
    assert observed[0] > observed[-1]


def test_decay_gated_missing_baseline_is_healthy_noop(tmp_path: Path) -> None:
    """No certificate on disk -> fail-open (multiplier 1.0), not a penalty."""
    monitor = DecayMonitor(
        certificate_dir=tmp_path / "cert", state_dir=tmp_path / "state"
    )
    returns = _decay_fixture_returns()
    panel = _decaying_signal_panel(0.9, 0.01, 1, returns)
    mult = compute_decay_multipliers({"sig1": panel}, returns, monitor=monitor)
    assert mult["sig1"] == 1.0


def test_decay_gated_reuses_decay_monitor_not_reimplemented(tmp_path: Path) -> None:
    """T9 §5 criterion 6: decay_gated must call DecayMonitor.evaluate_against_value
    rather than recomputing the retire/streak decision itself."""
    cert_dir = tmp_path / "cert"
    state_dir = tmp_path / "state"
    _seed_cert(cert_dir, "sig1", oos_sharpe=100.0)
    monitor = DecayMonitor(certificate_dir=cert_dir, state_dir=state_dir)
    returns = _decay_fixture_returns()
    panel = _decaying_signal_panel(0.9, 0.01, 1, returns)

    with patch.object(
        DecayMonitor, "evaluate_against_value", wraps=monitor.evaluate_against_value
    ) as spy:
        mult = compute_decay_multipliers({"sig1": panel}, returns, monitor=monitor)

    assert spy.call_count == 1
    assert mult["sig1"] == 1.0  # ratio ~= real_sharpe/100 >= 1 here
    # DecayMonitor's own state machinery actually ran (a real write, not a
    # value we fabricated): the streak state file it persists must exist.
    assert (state_dir / "sig1.json").exists()
    persisted = json.loads((state_dir / "sig1.json").read_text())
    assert "streak" in persisted


def test_decay_gated_requires_factor_weights_hook() -> None:
    with pytest.raises(TypeError, match="factor_weights"):
        decay_gated(equal_compose)


def test_decay_gated_wraps_corr_penalized_end_to_end(tmp_path: Path) -> None:
    factor_panels, returns, close = _corr_penalized_fixture()
    meta = StrategyMeta(name="t", directional_weights={"a": 1, "b": 1, "c": 1})
    monitor = DecayMonitor(
        certificate_dir=tmp_path / "cert", state_dir=tmp_path / "state"
    )
    wrapped = decay_gated(corr_penalized_compose, monitor=monitor)
    out = wrapped(factor_panels, returns, close, meta)
    assert out.shape == close.shape
    # no certificates seeded -> fail-open -> identical to the unwrapped op
    base_out = corr_penalized_compose(factor_panels, returns, close, meta)
    pd.testing.assert_frame_equal(out, base_out)


# ═══════════════════════════════════════════════════════════════════════════
# 7. stacking — cap_weights(corr_penalized(...)) satisfies criteria 2 & 3
# ═══════════════════════════════════════════════════════════════════════════


def test_stacking_cap_and_corr_penalized_satisfy_both_constraints() -> None:
    factor_panels, returns, close = _corr_penalized_fixture()
    # add a 4th (independent, weak) signal so cap=0.4 is feasible (n=4 -> 4*0.4=1.6 >= 1)
    rng = np.random.default_rng(99)
    factor_panels = dict(factor_panels)
    factor_panels["d"] = returns.mul(0.05) + pd.DataFrame(
        rng.normal(scale=0.3, size=returns.shape),
        index=returns.index,
        columns=returns.columns,
    )
    cap = 0.4

    raw = compute_corr_penalized_weights(factor_panels, returns, clip_ic=1.0, gamma=4.0)
    wrapped = cap_weights(corr_penalized_compose, cap)
    capped = wrapped.factor_weights(
        factor_panels, returns, close, StrategyMeta(name="t"), clip_ic=1.0, gamma=4.0
    )

    # criterion 3: cap respected, magnitudes sum to 1
    assert max(abs(v) for v in capped.values()) <= cap + 1e-9
    assert sum(abs(v) for v in capped.values()) == pytest.approx(1.0, abs=1e-9)
    # criterion 2: independent/dominant signal "c" still clearly ahead of
    # both members of the correlated pair, even after capping
    assert capped["c"] > capped["a"]
    assert capped["c"] > capped["b"]
    # sanity: capping actually did something (raw c was way over the cap)
    assert raw["c"] > cap
    assert capped["c"] == pytest.approx(cap, abs=1e-9)


def test_stacking_decay_gated_of_cap_weights(tmp_path: Path) -> None:
    """decay_gated(cap_weights(corr_penalized_compose, 0.5)) — full T9 §3.2 chain."""
    factor_panels, returns, close = _corr_penalized_fixture()
    meta = StrategyMeta(name="t", directional_weights={"a": 1, "b": 1, "c": 1})
    monitor = DecayMonitor(
        certificate_dir=tmp_path / "cert", state_dir=tmp_path / "state"
    )
    capped_op = cap_weights(corr_penalized_compose, 0.5)
    gated_op = decay_gated(capped_op, monitor=monitor)

    weights = gated_op.factor_weights(factor_panels, returns, close, meta)
    assert max(weights.values()) <= 0.5 + 1e-9
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-9)

    out = gated_op(factor_panels, returns, close, meta)
    assert out.shape == close.shape
