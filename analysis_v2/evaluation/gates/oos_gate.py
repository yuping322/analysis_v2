"""
OOSGate — OOS walk-forward 门控。

注意：reporting/oos_certificate 放 evaluate() 内部延迟加载，
避免 Layer 1 强制引入 Layer 2 的回测依赖。
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.evaluation.gates.base import Gate

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult


class OOSGateWrapper(Gate):
    """对已有 OOS certificate 的 Gate 封装。"""

    def __init__(self, **config: Any):
        self._config = config

    @property
    def name(self) -> str:
        return "oos"

    def evaluate(self, ctx: GateContext) -> GateResult:
        try:
            from analysis_v2.evaluation.unified_types import GateResult as GR
            from analysis_v2.evaluation.reporting.oos_certificate import (
                OOSValidationConfig,
                generate_oos_certificate,
            )

            horizon = ctx.config.get("horizon", 1)
            oos_config = OOSValidationConfig(
                horizon=horizon,
                **{k: v for k, v in self._config.items() if k != "horizon"},
            )

            oos_result = generate_oos_certificate(
                factor_panel=ctx.factor_panel,
                close_panel=ctx.close_data,
                config=oos_config,
            )
            ctx.cache["oos_raw_result"] = oos_result

            result = GR(
                gate_name=self.name,
                passed=oos_result.pass_gate,
                score=float(oos_result.oos_sharpe),
                evidence={
                    "n_windows": oos_result.n_windows,
                    "oos_sharpe": float(oos_result.oos_sharpe),
                    "oos_return": float(oos_result.oos_return),
                    "oos_sharpe_std": float(oos_result.oos_sharpe_std),
                    "is_sharpe": float(oos_result.is_sharpe),
                    "sharpe_decay_rate": float(oos_result.sharpe_decay_rate),
                    "oos_rank_ic": float(oos_result.oos_rank_ic),
                    "ic_decay_rate": float(oos_result.ic_decay_rate),
                    "direction_consistency": float(oos_result.direction_consistency),
                    "oos_data_insufficient": oos_result.oos_data_insufficient,
                },
                warnings=list(oos_result.failure_reasons),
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
