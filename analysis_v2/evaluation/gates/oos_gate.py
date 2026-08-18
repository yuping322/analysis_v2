"""
OOSGate — OOS walk-forward 门控。

train_days/test_days/embargo_days 来自 protocol/v1.yaml 的
window.walk_forward（train_months/test_months/embargo_months，按
_TRADING_DAYS_PER_MONTH=21 换算，唯一换算点见 unified_types.UnifiedConfig）。
不传时退回 OOSValidationConfig/PurgedWalkForwardConfig 各自的默认值。

注意：reporting/oos_certificate 放 evaluate() 内部延迟加载，
避免 Layer 1 强制引入 Layer 2 的回测依赖。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.core.types import PurgedWalkForwardConfig
from analysis_v2.evaluation.gates.base import Gate

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult


class OOSGateWrapper(Gate):
    """对已有 OOS certificate 的 Gate 封装。"""

    def __init__(
        self,
        train_days: int | None = None,
        test_days: int | None = None,
        embargo_days: int | None = None,
        **config: Any,
    ):
        self._train_days = train_days
        self._test_days = test_days
        self._embargo_days = embargo_days
        self._config = config

    @property
    def name(self) -> str:
        return "oos"

    def _build_walk_forward_config(self, horizon: int) -> Any:
        if (
            self._train_days is None
            and self._test_days is None
            and self._embargo_days is None
        ):
            return None

        kwargs: dict[str, Any] = {"purge": horizon}
        if self._train_days is not None:
            kwargs["n_train"] = self._train_days
        if self._test_days is not None:
            kwargs["n_test"] = self._test_days
        if self._embargo_days is not None:
            kwargs["embargo"] = max(self._embargo_days, horizon)
        return PurgedWalkForwardConfig(**kwargs)

    def evaluate(self, ctx: GateContext) -> GateResult:
        try:
            from analysis_v2.evaluation.reporting.oos_certificate import (
                OOSValidationConfig,
                generate_oos_certificate,
            )
            from analysis_v2.evaluation.unified_types import GateResult as GR

            horizon = ctx.config.get("horizon", 1)
            oos_config = OOSValidationConfig(
                horizon=horizon,
                walk_forward_config=self._build_walk_forward_config(horizon),
                **{
                    k: v
                    for k, v in self._config.items()
                    if k not in ("horizon", "walk_forward_config")
                },
            )

            oos_result = generate_oos_certificate(
                factor_panel=ctx.factor_panel,
                close_panel=ctx.close_data,
                config=oos_config,
            )
            ctx.cache["oos_raw_result"] = oos_result

            return GR(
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
                payload=oos_result,
            )


        except Exception as e:
            from analysis_v2.evaluation.unified_types import GateResult as GR

            return GR(
                gate_name=self.name,
                passed=False,
                status="ERROR",
                score=0.0,
                evidence={},
                warnings=[str(e)],
            )
