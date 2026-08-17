"""
CostGate — 费后信号检验（protocol/v1.yaml 的 cost 节）。

此前 evaluation/cost_adjustment.py 定义了完整的 gap/滑点/佣金/印花税成本模型，
但在整条评估管道里零消费（见 docs/design/eval-pipeline-coherence-design.md A4）。
本 Gate 把它接入：用因子的多空价差收益近似策略信号收益，按协议成本参数
（commission/stamp_tax/首档 slippage）扣成本后检验 Sharpe 是否仍然为正、
是否显著优于半档成本水平（alpha_survives）。

advisory：协议要求"参考年化成本 3-4%"，这里给出的是费后信号是否存活的
参考判断，不作为单独否决因子的硬门槛。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.evaluation.gates.base import Gate

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult


class CostGate(Gate):
    """费后信号存活检验（protocol.cost）。"""

    severity = "advisory"

    def __init__(
        self,
        commission: float = 0.00025,
        stamp_tax: float = 0.0005,
        slippage_tiers: list[dict[str, Any]] | None = None,
        **config: Any,
    ):
        self._commission = commission
        self._stamp_tax = stamp_tax
        tiers = slippage_tiers or []
        self._slippage = tiers[0]["rate"] if tiers else 0.001
        self._config = config

    @property
    def name(self) -> str:
        return "cost"

    def _spread_returns(self, ctx: GateContext) -> Any:
        import numpy as np

        horizon = ctx.config.get("horizon", 1)
        returns = ctx.returns_panel.get(horizon)
        if returns is None:
            returns = next(iter(ctx.returns_panel.values()), None)
        factor = ctx.factor_panel
        if factor is None or returns is None:
            return None

        common_idx = factor.index.intersection(returns.index)
        spreads = {}
        for d in common_idx:
            fv = factor.loc[d].dropna()
            rv = returns.loc[d].reindex(fv.index).dropna()
            common = fv.index.intersection(rv.index)
            if len(common) < 10:
                continue
            ranked = fv[common].rank(pct=True)
            top = rv[common][ranked >= 0.8].mean()
            bottom = rv[common][ranked <= 0.2].mean()
            if np.isfinite(top) and np.isfinite(bottom):
                spreads[d] = top - bottom

        if not spreads:
            return None
        import pandas as pd

        return pd.Series(spreads).sort_index()

    def evaluate(self, ctx: GateContext) -> GateResult:
        from analysis_v2.evaluation.unified_types import GateResult as GR

        try:
            from analysis_v2.evaluation.statistics.cost_adjustment import (
                GapCostConfig,
                GapCostModel,
                evaluate_signal_net_of_gap,
            )

            signal_returns = self._spread_returns(ctx)
            if signal_returns is None or len(signal_returns) < 20:
                return GR(
                    gate_name=self.name,
                    passed=True,
                    status="SKIPPED",
                    score=0.0,
                    evidence={},
                    warnings=["Insufficient spread-return series for cost evaluation"],
                )

            cfg = GapCostConfig(
                commission_bps=round(self._commission * 10000),
                stamp_bps=round(self._stamp_tax * 10000),
                slippage_bps=round(self._slippage * 10000),
            )
            result = evaluate_signal_net_of_gap(
                signal_returns, gap_model=GapCostModel(config=cfg)
            )

            passed = bool(result["net_sharpe"] > 0 and result["alpha_survives"])

            return GR(
                gate_name=self.name,
                passed=passed,
                score=float(result["net_sharpe"]),
                evidence=result,
                warnings=(
                    []
                    if passed
                    else [
                        f"费后 Sharpe={result['net_sharpe']:.3f}"
                        f"（费前 {result['gross_sharpe']:.3f}），协议成本模型下信号强度不足"
                    ]
                ),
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
