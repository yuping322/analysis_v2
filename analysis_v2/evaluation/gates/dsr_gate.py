"""DSRGate — Deflated Sharpe Ratio 过拟合检验 Gate。

DSR 使用账本真实提交次数（N）做多重检验校正——N 越大，说明搜索空间越大，
统计上越可能是"矮子里拔将军"，因此对同一批 IC 序列的显著性要求也越高。
N 取全部账本记录数（不区分 submit/scan），这是 Bailey & de Prado 的
"best-of-many"语义本身要求的：应计入你在选中这个因子之前实际看过的候选数，
而不只是最终提交的那一次。UnifiedEvaluator.evaluate(record=True) 是账本
的唯一写入口——见 reporting/unified.py。

阈值来自 protocol/v1.yaml: statistical_tests.overfitting.dsr_threshold。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from analysis_v2.evaluation.gates.base import Gate
from analysis_v2.evaluation.statistics.significance.dsr import compute_dsr

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult


def _protocol_dsr_threshold() -> float:
    """协议阈值的唯一来源；协议不可用时退回 0.0（与当前冻结值一致）。"""
    try:
        from analysis_v2.evaluation.protocol import load_protocol

        return float(
            load_protocol()["statistical_tests"]["overfitting"]["dsr_threshold"]
        )
    except Exception:
        return 0.0


DSR_THRESHOLD = _protocol_dsr_threshold()


class DSRGate(Gate):
    """Deflated Sharpe Ratio 过拟合检验。"""

    def __init__(
        self,
        threshold: float = DSR_THRESHOLD,
        max_n_trials: int | None = None,
        **config: Any,
    ):
        self._threshold = threshold
        # 默认不截断：ledger 是"看过多少候选"的真实计数，长期运行的研究
        # 项目会超过任何固定上限，截断会让 N 停止随真实搜索空间增长，
        # 恰好在候选看得最多、最需要强校正的时候削弱校正力度。需要上限时
        # （比如担心极端 N 下 deflation 数值不稳）可通过 gate_configs
        # 显式传 max_n_trials。
        self._max_n_trials = max_n_trials
        self._config = config

    @property
    def name(self) -> str:
        return "dsr"

    def evaluate(self, ctx: GateContext) -> GateResult:
        from analysis_v2.evaluation.statistics.audit.ledger import Ledger
        from analysis_v2.evaluation.unified_types import GateResult as GR

        # 获取 IC 序列
        ic_series = self._extract_ic(ctx)
        if ic_series is None or len(ic_series) < 10:
            return GR(
                gate_name=self.name,
                passed=True,
                status="SKIPPED",
                score=0.0,
                evidence={"n_obs": len(ic_series) if ic_series is not None else 0},
                warnings=["IC 序列太短 (<10)，DSR 无法计算，跳过"],
            )

        # 从账本获取真实 N（见上方模块 docstring：语义上应含 scan+submit 全量）
        ledger = Ledger(path=self._config.get("ledger_path"))
        n_trials = max(1, ledger.count())
        if self._max_n_trials is not None:
            n_trials = min(n_trials, self._max_n_trials)

        dsr_val, p_val = compute_dsr(np.asarray(ic_series, dtype=float), n_trials)
        passed = dsr_val >= self._threshold

        warnings = []
        if not passed:
            warnings.append(
                f"DSR={dsr_val:.3f} < {self._threshold} (trials={n_trials})"
            )

        ctx.cache["dsr_result"] = {
            "dsr": dsr_val,
            "p_value": p_val,
            "n_trials": n_trials,
        }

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
