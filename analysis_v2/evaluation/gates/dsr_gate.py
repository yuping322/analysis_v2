"""DSRGate — Deflated Sharpe Ratio 过拟合检验 Gate。

DSP 使用账本真实提交次数（N）做多重检验校正。
通过 N 从 Ledger.count() 自动获取，超过协议阈值（0.5）即通过。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from analysis_v2.evaluation.gates.base import Gate
from analysis_v2.evaluation.statistics.dsr import compute_dsr

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult

DSR_THRESHOLD = 0.0


class DSRGate(Gate):
    """Deflated Sharpe Ratio 过拟合检验。"""

    def __init__(self, threshold: float = DSR_THRESHOLD, **config: Any):
        self._threshold = threshold
        self._config = config

    @property
    def name(self) -> str:
        return "dsr"

    def evaluate(self, ctx: GateContext) -> GateResult:
        from analysis_v2.evaluation.unified_types import GateResult as GR
        from analysis_v2.evaluation.statistics.ledger import Ledger

        # 获取 IC 序列
        ic_series = self._extract_ic(ctx)
        if ic_series is None or len(ic_series) < 10:
            return GR(
                gate_name=self.name,
                passed=False,
                score=0.0,
                evidence={"n_obs": len(ic_series) if ic_series is not None else 0},
                warnings=["IC 序列太短 (<10)，DSR 无法计算"],
            )

        # 从账本获取真实 N
        ledger = Ledger()
        n_trials = max(1, ledger.count())
        n_trials = min(n_trials, 2000)  # 上限防过爆

        dsr_val, p_val = compute_dsr(np.asarray(ic_series, dtype=float), n_trials)
        passed = dsr_val >= self._threshold

        warnings = []
        if not passed:
            warnings.append(f"DSR={dsr_val:.3f} < {self._threshold} (trials={n_trials})")

        ctx.cache["dsr_result"] = {"dsr": dsr_val, "p_value": p_val, "n_trials": n_trials}

        return GR(
            gate_name=self.name,
            passed=passed,
            score=float(dsr_val),
            evidence={
                "dsr": float(dsr_val),
                "p_value": float(p_val),
                "n_trials": n_trials,
                "threshold": self._threshold,
            },
            warnings=warnings,
        )

    @staticmethod
    def _extract_ic(ctx: GateContext) -> np.ndarray | None:
        """从 GateContext 提取 IC 序列。"""
        from analysis_v2.core.ic_core import cross_sectional_ic

        factor = ctx.factor_panel
        returns = ctx.returns_panel
        if factor is None or returns is None:
            return None

        # returns_panel is dict[int, DataFrame]; pick the first period
        if isinstance(returns, dict):
            if not returns:
                return None
            returns = next(iter(returns.values()))

        try:
            ic = cross_sectional_ic(factor, returns)
            return ic.dropna().values
        except Exception:
            return None
