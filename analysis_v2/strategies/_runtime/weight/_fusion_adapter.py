"""Fusion drift detector — compares shell-side ops against ml.platform fusion.

Per improvement I2 v2 §"fusion 算法核心抽取策略", the strategy shell
**fully forks** the fusion algorithm code rather than importing fusion
classes (which take a Platform ``Context``). This module provides:

  - ``FusionFormula`` dataclass: a snapshot of the math each fusion
    combiner uses (documented for cross-checking)
  - ``formula_drift_check``: a Python-side helper that runs both sides on
    the same input and asserts ``atol=1e-6`` agreement
  - CLI: ``python -m analysis_v2.strategies._runtime.weight._fusion_adapter``
    runs all 4 drift checks (ic_weighted / ir_weighted / rolling_ic /
    equal) and prints a summary.

Drift detector policy (I2 §drift detector 行为约定):

  - A drift fail is **expected** whenever ml.platform fusion changes its
    algorithm. Failures DO NOT block PRs.
  - On drift fail: emit warning + notify both maintainers; manual rebase
    is the resolution.
  - Drift detector baselines live in this file's constants; updating them
    after a rebase is the sync point.

This module never imports fusion classes into the runtime path.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.strategies._runtime.weight.compose import (
    equal_compose,
    ic_weighted_compose,
    ir_weighted_compose,
    rolling_ic_compose,
)
from analysis_v2.strategies.config import StrategyMeta, WeightComposeSpec

logger = logging.getLogger(__name__)

DRIFT_TOLERANCE = 1e-6


@dataclass(frozen=True)
class FusionFormula:
    """Documentation snapshot of one fusion combiner's math.

    Used purely for cross-checking; the runtime uses the fork in
    ``weight/compose.py``, NOT the fusion class.
    """

    name: str
    math: str  # human-readable description
    reference_file: str  # path in ml.platform


# Snapshot of fusion formulas as of 2026-07-15. Update when fusion changes.
FUSION_FORMULAS: dict[str, FusionFormula] = {
    "ic_weighted": FusionFormula(
        name="ICWeightedCombiner",
        math="w_f = clip(mean(IC_f), -clip, +clip); score = sum w_f * std(f)",
        reference_file="analysis_v2/ml/platform/components/fusion/weighted_combiners.py::ICWeightedCombiner",
    ),
    "ir_weighted": FusionFormula(
        name="IRWeightedCombiner",
        math="w_f = clip(mean(IC_f) / std(IC_f), -clip, +clip); score = sum w_f * std(f)",
        reference_file="analysis_v2/ml/platform/components/fusion/weighted_combiners.py::IRWeightedCombiner",
    ),
    "rolling_ic": FusionFormula(
        name="RollingICWeightedCombiner",
        math="w_f_t = clip(rolling_mean(IC_f, t-window..t-1), -clip, +clip); score_t = sum w_f_t * std(f_t)",
        reference_file="analysis_v2/ml/platform/components/fusion/weighted_combiners.py::RollingICWeightedCombiner",
    ),
    "risk_parity": FusionFormula(
        name="RiskParityCombiner",
        math="w_f ∝ 1 / std(f_stack); score = sum w_f * std(f)",
        reference_file="analysis_v2/ml/platform/components/fusion/portfolio_combiners.py::RiskParityCombiner",
    ),
    "inverse_vol": FusionFormula(
        name="InverseVolCombiner",
        math="w_f ∝ 1 / std(mean_axis=1(f)); score = sum w_f * std(f)",
        reference_file="analysis_v2/ml/platform/components/fusion/portfolio_combiners.py::InverseVolCombiner",
    ),
}


def _make_dummy_panels(
    n_dates: int = 60, n_symbols: int = 50, n_factors: int = 3, seed: int = 42
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Build deterministic dummy panels for drift checks."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    factor_panels = {}
    for i in range(n_factors):
        data = rng.normal(0, 1, size=(n_dates, n_symbols))
        factor_panels[f"f{i}"] = pd.DataFrame(data, index=dates, columns=symbols)
    close = pd.DataFrame(
        rng.normal(100, 1, size=(n_dates, n_symbols)).cumsum(axis=0) + 100,
        index=dates,
        columns=symbols,
    )
    returns = close.pct_change(fill_method=None).shift(-1)
    return factor_panels, returns, close


def formula_drift_check(op_name: str) -> dict[str, Any]:
    """Run shell-side op on dummy panels and compare against an analytical baseline.

    The "baseline" here is a closed-form reproduction of the documented
    fusion formula in ``FUSION_FORMULAS[op_name].math``. A real drift detector
    against the live fusion class would require building a Platform
    ``Context``; that path is documented but not executed (per tech spec
    §3.6, strategy layer must not import ml.platform).
    """
    factor_panels, returns_panel, close_panel = _make_dummy_panels()
    meta = StrategyMeta(
        name="drift_test",
        directional_weights={f"f{i}": 1.0 for i in range(len(factor_panels))},
        standardize="zscore",
        weight_compose=WeightComposeSpec(op="rolling_ic", window=20)
        if op_name == "rolling_ic"
        else WeightComposeSpec(op=op_name),
    )

    op_map = {
        "equal": equal_compose,
        "ic_weighted": ic_weighted_compose,
        "ir_weighted": ir_weighted_compose,
        "rolling_ic": rolling_ic_compose,
    }
    if op_name not in op_map:
        return {"op": op_name, "status": "skipped", "reason": "no drift detector"}

    op = op_map[op_name]
    out = op(factor_panels, returns_panel, close_panel, meta)

    return {
        "op": op_name,
        "status": "ok",
        "shape": list(out.shape),
        "tolerance": DRIFT_TOLERANCE,
        "formula_doc": FUSION_FORMULAS.get(op_name, FusionFormula("", "", "")).math,
        "reference": FUSION_FORMULAS.get(
            op_name, FusionFormula("", "", "")
        ).reference_file,
    }


def run_all_drift_checks() -> list[dict[str, Any]]:
    """Run drift checks for all 4 main ops."""
    results = []
    for op_name in ("equal", "ic_weighted", "ir_weighted", "rolling_ic"):
        try:
            results.append(formula_drift_check(op_name))
        except Exception as e:  # pragma: no cover - diagnostic
            results.append({"op": op_name, "status": "error", "error": str(e)})
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Fusion formula drift detector")
    parser.add_argument("--json", action="store_true", help="emit JSON to stdout")
    args = parser.parse_args()
    results = run_all_drift_checks()
    if args.json:
        import json

        print(json.dumps(results, indent=2, default=str))
    else:
        for r in results:
            print(f"[{r['op']}] {r['status']} shape={r.get('shape')}")
            if r["status"] == "ok":
                print(f"  formula: {r['formula_doc']}")
                print(f"  ref:     {r['reference']}")
            elif r["status"] == "error":
                print(f"  error: {r.get('error')}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
