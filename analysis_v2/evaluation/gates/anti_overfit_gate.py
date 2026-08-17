"""
AntiOverfitGate — 封装已有的 AntiOverfitDetector。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.evaluation.gates.base import Gate

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult


class AntiOverfitGate(Gate):
    """对已有 AntiOverfitDetector 的 Gate 封装。

    protocol/v1.yaml 的 overfitting 检验专指 DSR（见 dsr_gate.py，是 blocking）；
    这里的多维度统计电池是 DSR 之外的补充信号，定为 advisory。
    """

    severity = "advisory"

    def __init__(self, **config: Any):
        self._config = config

    @property
    def name(self) -> str:
        return "anti_overfit"

    def evaluate(self, ctx: GateContext) -> GateResult:
        from analysis_v2.evaluation.statistics.robustness.anti_overfit import (
            AntiOverfitDetector,
        )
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
                payload=result,
            )
        except Exception as e:
            return GR(
                gate_name=self.name,
                passed=False,
                status="ERROR",
                score=0.0,
                evidence={},
                warnings=[str(e)],
            )
