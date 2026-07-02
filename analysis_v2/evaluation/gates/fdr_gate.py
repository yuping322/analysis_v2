"""
FDRGate — 多重检验校正。
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import stats

from analysis_v2.core.ic_core import cross_sectional_ic
from analysis_v2.evaluation.statistics.fdr import FDRController
from analysis_v2.evaluation.gates.base import Gate

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult


class FDRGate(Gate):
    """FDR 多重比较校正 Gate。"""

    def __init__(self, **config: Any):
        self._config = config

    @property
    def name(self) -> str:
        return "fdr"

    def evaluate(self, ctx: GateContext) -> GateResult:
        try:
            from analysis_v2.evaluation.unified_types import GateResult as GR

            factor_panel = ctx.factor_panel
            if factor_panel is None or factor_panel.empty:
                return GR(
                    gate_name=self.name,
                    passed=False,
                    score=0.0,
                    evidence={"n_factors": 0, "n_surviving": 0, "corrected_pvalues": []},
                    warnings=["Empty factor panel"],
                )

            n_factors = len(factor_panel.columns)
            if n_factors < 2:
                return GR(
                    gate_name=self.name,
                    passed=False,
                    score=0.0,
                    evidence={"n_factors": n_factors, "n_surviving": 0, "corrected_pvalues": []},
                    warnings=["Need at least 2 factors for FDR correction"],
                )

            primary_returns = list(ctx.returns_panel.values())[0]

            pvalues = []
            for col in factor_panel.columns:
                factor_series = factor_panel[[col]]
                ic_series = cross_sectional_ic(factor_series, primary_returns)
                valid = ic_series.dropna()
                if len(valid) < 3:
                    pvalues.append(1.0)
                else:
                    _, p_val = stats.ttest_1samp(valid, 0)
                    pvalues.append(float(p_val) if np.isfinite(p_val) else 1.0)

            controller = FDRController(config=self._config)
            fdr_result = controller.correct_multiple_testing(pvalues)

            n_surviving = int(fdr_result.num_rejected)
            corrected_pvals = fdr_result.corrected_pvalues.tolist()

            result = GR(
                gate_name=self.name,
                passed=n_surviving > 0,
                score=float(n_surviving / max(n_factors, 1)),
                evidence={
                    "n_factors": n_factors,
                    "n_surviving": n_surviving,
                    "corrected_pvalues": corrected_pvals,
                    "original_pvalues": pvalues,
                    "method": fdr_result.method,
                    "alpha": fdr_result.alpha,
                    "rejected": fdr_result.rejected.tolist(),
                },
                warnings=[],
            )

            return result

        except Exception as e:
            from analysis_v2.evaluation.unified_types import GateResult as GR
            return GR(
                gate_name=self.name,
                passed=False,
                score=0.0,
                evidence={},
                warnings=[str(e)],
            )
