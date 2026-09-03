"""Regression tests for statistics/robustness/pbo.py::compute_pbo.

A prior implementation compared the bootstrap resample of a segment against
that same segment's own sample mean (``boot_is >= real_is_ic and boot_oos <
real_oos_ic``). Since a bootstrap resampling distribution is approximately
symmetric around its own sample mean, both halves of that conjunction are
~50% events for *any* input data, independent of real IS/OOS decay — PBO
came out to ~0.25 for every scenario tested (robust, overfit, extreme
overfit, pure noise), so the gate could never fail. These tests pin down
that the fixed implementation actually discriminates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation.statistics.robustness.pbo import compute_pbo

N_IS = 200
N_OOS = 90
N_SYMBOLS = 10


def _panels_with_ic_profile(
    is_ic: float, oos_ic: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a factor/returns panel pair whose realized cross-sectional IC
    fluctuates around ``is_ic`` for the first N_IS dates and around
    ``oos_ic`` for the remaining N_OOS dates.

    Construction: returns are pure noise; factor = target_ic * returns +
    orthogonal noise, scaled so the population correlation is ~target_ic.
    """
    rng = np.random.RandomState(seed)
    n = N_IS + N_OOS
    dates = pd.bdate_range("2020-01-01", periods=n)
    cols = [f"S{i:03d}" for i in range(N_SYMBOLS)]

    returns = rng.normal(scale=0.02, size=(n, N_SYMBOLS))
    factor = np.empty_like(returns)
    for t in range(n):
        target_ic = is_ic if t < N_IS else oos_ic
        noise = rng.normal(size=N_SYMBOLS)
        # corr(target_ic * r + sqrt(1-target_ic^2) * noise, r) ≈ target_ic
        # when r and noise are independent unit-variance-ish series.
        r_std = returns[t] / (returns[t].std() + 1e-12)
        factor[t] = target_ic * r_std + np.sqrt(max(1e-6, 1 - target_ic**2)) * noise

    fp = pd.DataFrame(factor, index=dates, columns=cols)
    rp = pd.DataFrame(returns, index=dates, columns=cols)
    return fp, rp


@pytest.mark.parametrize(
    ("name", "is_ic", "oos_ic", "expect_overfit", "seed"),
    [
        ("robust_no_decay", 0.10, 0.10, False, 101),
        ("mild_decay_still_positive", 0.12, 0.05, False, 102),
        # oos_ic pushed clearly negative rather than exactly 0.0 — a true
        # population IC of 0 is a genuine statistical boundary where the
        # sample mean lands on either side of 0 with ~50% probability
        # regardless of the seed, which would make this assertion flaky
        # by construction rather than by bug.
        ("overfit_oos_vanishes", 0.15, -0.03, True, 103),
        ("extreme_overfit_oos_reverses", 0.20, -0.15, True, 104),
    ],
)
def test_pbo_discriminates_real_scenarios(name, is_ic, oos_ic, expect_overfit, seed):
    fp, rp = _panels_with_ic_profile(is_ic, oos_ic, seed=seed)
    pbo, evidence = compute_pbo(fp, rp, n_bootstrap=1000, oos_ratio=N_OOS / (N_IS + N_OOS))

    assert "error" not in evidence, evidence
    if expect_overfit:
        assert pbo >= 0.5, f"{name}: expected PBO >= 0.5 (overfit), got {pbo:.3f}"
    else:
        assert pbo < 0.5, f"{name}: expected PBO < 0.5 (not overfit), got {pbo:.3f}"


def test_pbo_is_not_stuck_at_quarter_regardless_of_input():
    """The specific numerical signature of the old bug: every scenario
    landing in a narrow band around 0.25. The fixed implementation must
    spread PBO across a wide range as the OOS decay varies."""
    scenarios = [
        (0.10, 0.10),
        (0.15, -0.03),
        (0.20, -0.15),
    ]
    pbos = []
    for i, (is_ic, oos_ic) in enumerate(scenarios):
        fp, rp = _panels_with_ic_profile(is_ic, oos_ic, seed=1000 + i)
        pbo, _ = compute_pbo(fp, rp, n_bootstrap=1000, oos_ratio=N_OOS / (N_IS + N_OOS))
        pbos.append(pbo)

    # Old (buggy) implementation clustered all three scenarios within
    # roughly [0.24, 0.27]. The fixed one must show a real spread and must
    # be monotonically non-decreasing as OOS decay worsens.
    assert max(pbos) - min(pbos) > 0.3, f"PBO barely varies across scenarios: {pbos}"
    assert pbos[0] <= pbos[1] <= pbos[2], f"PBO not monotonic in decay severity: {pbos}"
