"""
QualityGate — 封装已有的 QualityGate + FactorScorer。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.evaluation.gates.base import Gate
from analysis_v2.evaluation.statistics.quality_gate import QualityGate
from analysis_v2.evaluation.statistics.scoring import FactorScorer

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult


class QualityGateWrapper(Gate):
    """对已有 QualityGate 的 Gate 封装。"""

    def __init__(self, **config: Any):
        self._config = config

    @property
    def name(self) -> str:
        return "quality_gate"

    def evaluate(self, ctx: GateContext) -> GateResult:
        try:
            cached = ctx.cache.get("quality_gate_result")
            if cached is not None:
                return cached

            from analysis_v2.evaluation.unified_types import GateResult as GR

            qg = QualityGate(config=self._config)
            qg_result = qg.validate_factor(
                ctx.factor_panel,
                ctx.returns_panel,
            )
            ctx.cache["quality_gate_raw_result"] = qg_result

            scorer = FactorScorer()
            score_result = scorer.score(
                qg_result,
                period=ctx.config.get("horizon", 5),
            )
            ctx.cache["quality_gate_score_result"] = score_result

            ic_mean = (
                float(qg_result.ic_analysis.ic_mean) if qg_result.ic_analysis else 0.0
            )
            ic_ir = float(qg_result.ic_analysis.ic_ir) if qg_result.ic_analysis else 0.0
            spread_return = (
                float(qg_result.group_analysis.spread_return)
                if qg_result.group_analysis
                else 0.0
            )

            # QualityGateResult 有三态 (PASSED/WARNING/FAILED)；WARNING 应当只把证书
            # 降到 WEAK 而不是硬 FAIL，所以映射到 GateResult 的 WARNED 态（见
            # unified_types.GateResult 与 UnifiedEvaluator._consolidate 的裁决规则），
            # 而不是把 WARNING 和 FAILED 一起塌缩成单一的 passed=False。
            _STATUS_MAP = {"PASSED": "PASSED", "WARNING": "WARNED", "FAILED": "FAILED"}
            gate_status = _STATUS_MAP.get(qg_result.status, "FAILED")

            result = GR(
                gate_name=self.name,
                passed=gate_status == "PASSED",
                status=gate_status,
                score=float(score_result.total_score),
                evidence={
                    "ic_mean": ic_mean,
                    "ic_ir": ic_ir,
                    "spread_return": spread_return,
                    "grade": score_result.grade,
                    "status": qg_result.status,
                    "dimension_scores": score_result.dimension_scores,
                },
                warnings=list(qg_result.warnings),
                recommendations=list(qg_result.recommendations),
                payload={
                    "quality_gate_result": qg_result,
                    "score_result": score_result,
                },
            )

            ctx.cache["quality_gate_result"] = result
            return result

        except Exception as e:
            import logging

            logging.getLogger(__name__).warning(
                "QualityGateWrapper.evaluate(%s) failed: %s", ctx.factor_name, e
            )
            from analysis_v2.evaluation.unified_types import GateResult as GR

            result = GR(
                gate_name=self.name,
                passed=False,
                status="ERROR",
                score=0.0,
                evidence={},
                warnings=[str(e)],
            )
            ctx.cache["quality_gate_result"] = result
            return result
