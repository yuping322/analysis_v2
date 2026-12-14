"""PBOGate — 修正版 CSCV Probability of Backtest Overfitting (PBO) Gate。

修复：
  1. 严格按 ctx.config.get("horizon", 5) 从 returns_panel 读取对应周期；
  2. 调用修正后的方向对齐 CSCV compute_pbo，彻底消除原独立 Bootstrap 恒为 ~0.25 的缺陷。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.evaluation.gates.base import Gate
from analysis_v2.evaluation.statistics.robustness.pbo import compute_pbo

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult

PBO_THRESHOLD = 0.5


class PBOGate(Gate):
    """Probability of Backtest Overfitting — 方向对齐 CSCV 分块过拟合检验。"""

    def __init__(
        self,
        threshold: float = PBO_THRESHOLD,
        n_bootstrap: int = 2000,
        oos_ratio: float = 0.3,
        n_blocks: int = 8,
        **config: Any,
    ):
        self._threshold = threshold
        self._n_bootstrap = n_bootstrap
        self._oos_ratio = oos_ratio
        self._n_blocks = n_blocks
        self._config = config

    @property
    def name(self) -> str:
        return "pbo"

    def evaluate(self, ctx: GateContext) -> GateResult:
        from analysis_v2.evaluation.unified_types import GateResult as GR

        factor = ctx.factor_panel
        raw_returns = ctx.returns_panel
        if factor is None or raw_returns is None:
            return GR(
                gate_name=self.name,
                passed=False,
                score=0.5,
                evidence={},
                warnings=["missing factor or returns panel"],
            )

        horizon = int(ctx.config.get("horizon", 5) or 5)
        if isinstance(raw_returns, dict):
            if not raw_returns:
                return GR(
                    gate_name=self.name,
                    passed=False,
                    score=0.5,
                    evidence={},
                    warnings=["empty returns_panel dict"],
                )
            returns = raw_returns.get(horizon)
            if returns is None:
                returns = next(iter(raw_returns.values()))
        else:
            returns = raw_returns

        explicit_dir = ctx.config.get("direction")
        direction = int(explicit_dir) if explicit_dir in (1, -1) else None

        try:
            pbo, evidence = compute_pbo(
                factor,
                returns,
                n_bootstrap=self._n_bootstrap,
                oos_ratio=self._oos_ratio,
                n_blocks=self._n_blocks,
                purge=horizon,
                direction=direction,
            )
        except Exception as exc:
            return GR(
                gate_name=self.name,
                passed=False,
                score=0.5,
                evidence={},
                warnings=[f"PBO computation failed: {exc}"],
            )

        passed = pbo < self._threshold

        warnings = []
        if not passed:
            is_ic = evidence.get("real_is_ic", "?")
            oos_ic = evidence.get("real_oos_ic", "?")
            is_part = f"IS IC={is_ic:.4f}" if isinstance(is_ic, (int, float)) else f"IS IC={is_ic}"
            oos_part = f"OOS IC={oos_ic:.4f}" if isinstance(oos_ic, (int, float)) else f"OOS IC={oos_ic}"
            warnings.append(f"PBO={pbo:.3f} ≥ {self._threshold} ({is_part}, {oos_part})")

        ctx.cache["pbo_result"] = evidence

        return GR(
            gate_name=self.name,
            passed=passed,
            score=float(1.0 - pbo),
            evidence={
                "pbo": float(pbo),
                "threshold": self._threshold,
                "horizon": horizon,
                "direction": evidence.get("direction", 1),
                "real_is_ic": evidence.get("real_is_ic", 0.0),
                "real_oos_ic": evidence.get("real_oos_ic", 0.0),
                "oos_ic_drop": evidence.get("oos_ic_drop", 0.0),
                "cscv_splits": evidence.get("cscv_splits", 0),
                "cscv_fail_splits": evidence.get("cscv_fail_splits", 0),
                "n_is_dates": evidence.get("n_is_dates", 0),
                "n_oos_dates": evidence.get("n_oos_dates", 0),
            },
            warnings=warnings,
        )
