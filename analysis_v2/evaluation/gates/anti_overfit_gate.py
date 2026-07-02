"""
AntiOverfitGate — 封装已有的 AntiOverfitDetector。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.evaluation.gates.base import Gate, register_gate

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult


@register_gate
class AntiOverfitGate(Gate):
    """对已有 AntiOverfitDetector 的 Gate 封装。"""

    def __init__(self, **config: Any):
        self._config = config

    @property
    def name(self) -> str:
        return "anti_overfit"

    def evaluate(self, ctx: GateContext) -> GateResult:
        from analysis_v2.evaluation.anti_overfit import AntiOverfitDetector
        from analysis_v2.evaluation.unified_types import GateResult as GR

        try:
            detector = AntiOverfitDetector(
                ctx.factor_panel,
                ctx.returns_panel,
            )
            result = detector.run_all()

            # Store raw result for cert population
            ctx.cache["anti_overfit_result"] = result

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
