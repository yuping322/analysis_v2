"""
NeutralizedICGate — 市值/行业中性化后的 IC 门控。

protocol/v1.yaml 的 statistical_tests.neutralized_ic 要求因子在剥离
log_market_cap + sw_industry_l1 暴露后，IC 仍不低于 min_ic（0.015）——
这是此前评估管道里唯一"协议要求但没有对应 Gate"的检验项（见
docs/design/eval-pipeline-coherence-design.md A4）。

industry_panel/market_cap_panel 目前没有统一的数据接入点，本 Gate 从
ctx.cache 读取（键 "industry_panel"/"market_cap_panel"），缺失时退化为对
原始 IC 的检验并在 evidence 里如实标注 neutralized=False——不伪造中性化
结果，等数据接入点补上后无需改这个 Gate。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.evaluation.gates.base import Gate

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult


class NeutralizedICGate(Gate):
    """市值/行业中性化 IC 门控（protocol statistical_tests.neutralized_ic）。"""

    def __init__(
        self,
        min_ic: float = 0.015,
        factors: list[str] | None = None,
        **config: Any,
    ):
        self._min_ic = min_ic
        self._factors = factors or ["log_market_cap", "sw_industry_l1"]
        self._config = config

    @property
    def name(self) -> str:
        return "neutralized_ic"

    def evaluate(self, ctx: GateContext) -> GateResult:
        from analysis_v2.evaluation.unified_types import GateResult as GR

        try:
            from analysis_v2.evaluation.statistics.ic.neutralized_ic import (
                compute_neutralized_ic,
            )

            horizon = ctx.config.get("horizon", 1)
            returns = ctx.returns_panel.get(horizon)
            if returns is None:
                returns = next(iter(ctx.returns_panel.values()), None)
            if ctx.factor_panel is None or returns is None:
                return GR(
                    gate_name=self.name,
                    passed=True,
                    status="SKIPPED",
                    score=0.0,
                    evidence={},
                    warnings=["Missing factor or returns panel"],
                )

            industry_panel = ctx.cache.get("industry_panel")
            market_cap_panel = ctx.cache.get("market_cap_panel")
            neutralized = industry_panel is not None or market_cap_panel is not None

            result = compute_neutralized_ic(
                ctx.factor_panel,
                returns,
                industry_panel=industry_panel,
                market_cap_panel=market_cap_panel,
            )

            passed = (
                result.neutral_ic_mean >= self._min_ic
                if neutralized
                else (result.raw_ic_mean >= self._min_ic)
            )

            warnings = list(result.failure_reasons)
            if not neutralized:
                warnings.append(
                    "No industry/market_cap panel in ctx.cache — checked raw IC "
                    "against min_ic instead of neutralized IC"
                )

            return GR(
                gate_name=self.name,
                passed=bool(passed),
                score=float(result.neutral_ic_mean),
                evidence={
                    "min_ic": self._min_ic,
                    "factors": self._factors,
                    "neutralized": neutralized,
                    **result.to_dict(),
                },
                warnings=warnings,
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
