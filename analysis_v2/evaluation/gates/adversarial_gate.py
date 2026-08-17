"""
AdversarialGate — 封装已有的 AdversarialValidator。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.evaluation.gates.base import Gate

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult


class AdversarialGate(Gate):
    """对已有 AdversarialValidator 的 Gate 封装。

    protocol/v1.yaml 未把对抗验证列为强制检验项，因此定为 advisory：
    失败只会把证书降到 WEAK，不会单独导致 FAIL。
    """

    severity = "advisory"

    def __init__(self, **config: Any):
        self._config = config

    @property
    def name(self) -> str:
        return "adversarial"

    def evaluate(self, ctx: GateContext) -> GateResult:
        from analysis_v2.evaluation.statistics.robustness.adversarial import (
            AdversarialValidator,
        )
        from analysis_v2.evaluation.unified_types import GateResult as GR

        try:
            periods = ctx.config.get("periods", [1])
            returns = ctx.returns_panel.get(periods[0])
            if (
                returns is None
                or not hasattr(returns, "shape")
                or returns.shape[0] < 10
            ):
                # passed=True so this doesn't block the pipeline on missing
                # data, but score=0.0 (not 1.0) — a skipped check must not
                # look like a "perfect" adversarial result.
                return GR(
                    gate_name=self.name,
                    passed=True,
                    score=0.0,
                    evidence={"skipped": True},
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
