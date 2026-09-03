"""
LookaheadGate — 前视/未来函数检测。

`evaluation/statistics/audit/pit_audit.py::run_pit_audit`（因子与未来收益
相关性的统计检验）和 `evaluation/statistics/audit/lookahead_audit.py::
run_lookahead_audit`（表达式模式 + t vs t+1 IC 不对称 + 异常 IR 的多探测器
打分）此前都完整实现、有独立测试，但没有对应的 Gate——`UnifiedEvaluator`
的证书流程里没有任何一步调用它们，只有 `cli_commands/data.py` 的一个
抽样健康检查和一个 debug 脚本会碰到。一个真的有未来函数泄漏的因子，此前
可以正常拿到 PASS 证书并写入研究账本。

severity=blocking：前视偏差意味着这个因子的 IC/OOS/回测等其它所有指标都
不可信——不是"这个因子不够好"，是"这些数字可能是假的"，跟其它 advisory
gate（日历效应、体制分段之类"仅供参考"的检验）不是一个量级，理应能让
证书整体 FAIL。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.evaluation.gates.base import Gate

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult

_BLOCKING_LEVELS = ("critical", "high")


class LookaheadGate(Gate):
    """前视/未来函数检测 Gate（PIT 审计 + lookahead 多探测器）。"""

    def __init__(
        self,
        max_future_corr: float = 0.3,
        max_leak_dates_pct: float = 0.05,
        lookback_warmup: int = 20,
        **config: Any,
    ):
        self._max_future_corr = max_future_corr
        self._max_leak_dates_pct = max_leak_dates_pct
        self._lookback_warmup = lookback_warmup
        self._config = config

    @property
    def name(self) -> str:
        return "lookahead"

    def evaluate(self, ctx: GateContext) -> GateResult:
        from analysis_v2.evaluation.unified_types import GateResult as GR

        factor = ctx.factor_panel
        close = ctx.close_data
        if factor is None or close is None or close.empty:
            return GR(
                gate_name=self.name,
                passed=True,
                status="SKIPPED",
                score=0.0,
                evidence={},
                warnings=["Missing factor or close data, skipping lookahead audit"],
            )

        try:
            from analysis_v2.evaluation.statistics.audit.lookahead_audit import (
                run_lookahead_audit,
            )
            from analysis_v2.evaluation.statistics.audit.pit_audit import (
                run_pit_audit,
            )

            pit_result = run_pit_audit(
                factor,
                close,
                lookback_warmup=self._lookback_warmup,
                max_future_corr=self._max_future_corr,
                max_leak_dates_pct=self._max_leak_dates_pct,
            )

            expression = ctx.cache.get("expression") or None
            lookahead_result = run_lookahead_audit(
                factor,
                close,
                factor_name=ctx.factor_name or "factor",
                expr_str=expression,
            )

            failures = list(pit_result.failure_reasons)
            if lookahead_result.level in _BLOCKING_LEVELS:
                failures.extend(lookahead_result.failure_reasons)
            warnings = []
            if lookahead_result.level == "medium":
                warnings.append(
                    f"lookahead_audit level=medium (score="
                    f"{lookahead_result.lookahead_score:.1f}): "
                    f"{'; '.join(lookahead_result.failure_reasons) or 'sub-threshold signal'}"
                )

            passed = pit_result.pass_gate and lookahead_result.level not in _BLOCKING_LEVELS

            return GR(
                gate_name=self.name,
                passed=bool(passed),
                score=float(1.0 - lookahead_result.lookahead_score / 100.0),
                evidence={
                    "pit_audit": pit_result.to_dict(),
                    "lookahead_audit": lookahead_result.to_dict(),
                },
                warnings=[*failures, *warnings] if not passed else warnings,
                payload={"pit_audit": pit_result, "lookahead_audit": lookahead_result},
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
