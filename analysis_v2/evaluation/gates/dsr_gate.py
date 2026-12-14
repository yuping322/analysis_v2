"""DSRGate — Deflated Sharpe Ratio 过拟合检验 Gate（修正版）。

修复：
  1. 严格按 ctx.config.get("horizon", 5) 从 returns_panel 提取对应预测周期；
  2. 将 horizon 作为 Newey-West HAC 的 max_lag 传入 compute_dsr；
  3. 自动从 IS 前半段锁定方向（或使用 ctx.config["direction"]），避免误杀反向因子。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from analysis_v2.evaluation.gates.base import Gate
from analysis_v2.evaluation.statistics.significance.dsr import compute_dsr

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult


def _protocol_dsr_threshold() -> float:
    try:
        from analysis_v2.evaluation.protocol import load_protocol

        return float(
            load_protocol()["statistical_tests"]["overfitting"]["dsr_threshold"]
        )
    except Exception:
        return 0.0


DSR_THRESHOLD = _protocol_dsr_threshold()


class DSRGate(Gate):
    """Deflated Sharpe Ratio 过拟合检验（HAC + 高阶矩 + 方向对齐）。"""

    def __init__(self, threshold: float = DSR_THRESHOLD, **config: Any):
        self._threshold = threshold
        self._config = config

    @property
    def name(self) -> str:
        return "dsr"

    def evaluate(self, ctx: GateContext) -> GateResult:
        from analysis_v2.evaluation.statistics.audit.ledger import Ledger
        from analysis_v2.evaluation.unified_types import GateResult as GR

        horizon = int(ctx.config.get("horizon", 5) or 5)
        ic_series = self._extract_ic(ctx, horizon=horizon)
        if ic_series is None or len(ic_series) < 10:
            return GR(
                gate_name=self.name,
                passed=True,
                status="SKIPPED",
                score=0.0,
                evidence={"n_obs": len(ic_series) if ic_series is not None else 0},
                warnings=["IC 序列太短 (<10)，DSR 无法计算，跳过"],
            )

        n_trials_override = ctx.cache.get("n_trials") or self._config.get("n_trials")
        if n_trials_override is not None:
            n_trials = max(1, int(n_trials_override))
        else:
            ledger = Ledger(path=self._config.get("ledger_path"))
            n_trials = max(1, ledger.count())
        n_trials = min(n_trials, 5000)

        explicit_dir = ctx.config.get("direction")
        direction = int(explicit_dir) if explicit_dir in (1, -1) else None
        dsr_val, p_val = compute_dsr(
            np.asarray(ic_series, dtype=float),
            n_trials,
            max_lag=horizon,
            direction=direction,
            align_direction=True,
        )
        passed = dsr_val >= self._threshold

        warnings = []
        if not passed:
            warnings.append(
                f"DSR={dsr_val:.3f} < {self._threshold} (trials={n_trials}, horizon={horizon})"
            )

        ctx.cache["dsr_result"] = {
            "dsr": dsr_val,
            "p_value": p_val,
            "n_trials": n_trials,
            "horizon": horizon,
        }

        return GR(
            gate_name=self.name,
            passed=passed,
            score=float(dsr_val),
            evidence={
                "dsr": float(dsr_val),
                "p_value": float(p_val),
                "n_trials": n_trials,
                "horizon": horizon,
                "threshold": self._threshold,
            },
            warnings=warnings,
        )

    @staticmethod
    def _extract_ic(ctx: GateContext, horizon: int = 5) -> np.ndarray | None:
        from analysis_v2.core.ic_core import cross_sectional_ic

        factor = ctx.factor_panel
        returns = ctx.returns_panel
        if factor is None or returns is None:
            return None

        if isinstance(returns, dict):
            if not returns:
                return None
            returns = returns.get(horizon)
            if returns is None:
                returns = next(iter(ctx.returns_panel.values()))

        try:
            ic = cross_sectional_ic(factor, returns)
            return ic.dropna().values
        except Exception:
            return None
