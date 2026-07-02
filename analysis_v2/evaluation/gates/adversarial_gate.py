"""
AdversarialGate — 封装已有的 AdversarialValidator。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.evaluation.gates.base import Gate, register_gate

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult


@register_gate
class AdversarialGate(Gate):
    """对已有 AdversarialValidator 的 Gate 封装。"""

    def __init__(self, **config: Any):
        self._config = config

    @property
    def name(self) -> str:
        return "adversarial"

    def evaluate(self, ctx: GateContext) -> GateResult:
        from analysis_v2.evaluation.adversarial import AdversarialValidator
        from analysis_v2.evaluation.unified_types import GateResult as GR

        try:
            periods = ctx.config.get("periods", [1])
            returns = ctx.returns_panel.get(periods[0])
            if returns is None or not hasattr(returns, "shape") or returns.shape[0] < 10:
                return GR(
                    gate_name=self.name,
                    passed=True,
                    score=1.0,
                    evidence={},
                    warnings=["Insufficient returns data for adversarial validation"],
                )

            validator = AdversarialValidator(ctx.factor_panel, returns)
            result = validator.run_all()

            # Store raw result for cert population
            ctx.cache["adversarial_result"] = result

            return GR(
                gate_name=self.name,
                passed=result.score >= 60,
                score=float(result.score),
                evidence={
                    "recommendation": result.recommendation or "",
                    "score": float(result.score),
                },
                warnings=[result.recommendation] if result.recommendation else [],
            )
        except Exception as e:
            return GR(
                gate_name=self.name,
                passed=False,
                score=0.0,
                evidence={},
                warnings=[str(e)],
            )
