"""Regression test: RegimeGate must surface the ANOVA significance test
from statistics.regime_conditional.test_regime_conditional_ic instead of
only reporting its own ad-hoc "positive in >=2 of 3 regimes" heuristic.

Prior to this, test_regime_conditional_ic (a proper F-test of whether
per-regime IC distributions differ significantly) existed but was never
called from RegimeGate — the only gate that actually runs per-evaluation —
so its result was unreachable from the evaluation pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.evaluation.gates.regime_gate import RegimeGate
from analysis_v2.evaluation.unified_types import GateContext


def _make_ctx(seed: int = 1):
    rng = np.random.default_rng(seed)
    n = 900
    dates = pd.bdate_range("2016-01-01", periods=n)
    cols = [f"S{i:03d}" for i in range(30)]

    # Strong uptrend for the first third (bull), strong downtrend for the
    # second third (bear), flat/noisy for the rest (sideways) — so the
    # 252-day rolling-return regime classifier in RegimeGate reliably picks
    # up all three regimes with plenty of observations in each.
    daily = np.concatenate(
        [
            rng.normal(0.0025, 0.01, n // 3),
            rng.normal(-0.0025, 0.01, n // 3),
            rng.normal(0.0, 0.01, n - 2 * (n // 3)),
        ]
    )
    close = pd.DataFrame(
        100 * (1 + np.outer(daily, np.ones(30)) + rng.normal(0, 0.003, (n, 30))).cumprod(
            axis=0
        ),
        index=dates,
        columns=cols,
    )
    returns = close.pct_change(fill_method=None).shift(-1)

    # Factor with genuinely regime-dependent informativeness: predictive in
    # the first regime, anti-predictive in the second, pure noise in the
    # third — this should make the ANOVA across regimes come back
    # significant.
    factor = pd.DataFrame(index=dates, columns=cols, dtype=float)
    thirds = [slice(0, n // 3), slice(n // 3, 2 * (n // 3)), slice(2 * (n // 3), n)]
    target_ics = [0.3, -0.3, 0.0]
    for sl, target_ic in zip(thirds, target_ics, strict=False):
        for i in range(sl.start, sl.stop):
            r = returns.iloc[i].to_numpy()
            r = np.nan_to_num(r, nan=0.0)
            r_std = r / (np.std(r) + 1e-12)
            noise = rng.normal(size=30)
            factor.iloc[i] = target_ic * r_std + np.sqrt(max(1e-6, 1 - target_ic**2)) * noise

    return GateContext(
        factor_panel=factor,
        close_data=close,
        returns_panel={1: returns},
        universe="csi500",
        factor_name="f1",
        config={"horizon": 1},
        cache={},
    )


def test_regime_gate_reports_anova_significance():
    ctx = _make_ctx()
    gate = RegimeGate()
    result = gate.evaluate(ctx)

    assert "anova_p_value" in result.evidence
    assert "anova_significance" in result.evidence
    assert result.evidence["anova_significance"] in {
        "significant",
        "not_significant",
        "insufficient_groups",
        "insufficient_dates",
    }
    # With genuinely regime-dependent IC (+0.3 / -0.3 / 0.0) and hundreds of
    # observations per regime, the ANOVA should actually detect the
    # difference rather than land in a degenerate "insufficient" bucket.
    assert result.evidence["anova_significance"] == "significant"
    assert result.evidence["anova_p_value"] is not None
    assert result.evidence["anova_p_value"] < 0.05

    # Existing evidence shape (consumed by reports) must be unchanged.
    assert set(result.evidence["regime_breakdown"].keys()) >= {"bull", "bear", "sideways"}
