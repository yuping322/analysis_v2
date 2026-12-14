"""
CostGate — 真实换手率 + A 股纯多 1x/2x 成本存活检验（修正版）。

修复原实现的两处核心缺陷：
  1. 原实现只扣理论多空固定 bps，完全忽略组合真实换手率；
  2. 原实现无视 A 股做空受限（long_only=True），且未做方向对齐。

新实现基于周期调仓五分组回测：
  - 按样本内方向锁定 Top Quintile (Q5)；
  - 过滤停牌与一字涨跌停不可交易标的（如提供 tradable_panel）；
  - 按真实换手率扣除双边 1x 成本（默认单边 15 bps）及 2x 压力成本（单边 30 bps）；
  - 检验纯多头在 1x 与 2x 成本下是否仍能跑赢基准且保持正夏普。
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from analysis_v2.evaluation.gates.base import Gate

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult


class CostGate(Gate):
    """真实换手率与纯多 1x/2x 成本压力存活检验（protocol.cost）。"""

    severity = "advisory"

    def __init__(
        self,
        commission: float = 0.00025,
        stamp_tax: float = 0.0005,
        slippage_tiers: list[dict[str, Any]] | None = None,
        long_only: bool = True,
        stress_multiplier: float = 2.0,
        min_sharpe_1x: float = 0.30,
        **config: Any,
    ):
        self._commission = commission
        self._stamp_tax = stamp_tax
        tiers = slippage_tiers or []
        self._slippage = tiers[0]["rate"] if tiers else 0.001
        self._long_only = long_only
        self._stress_multiplier = stress_multiplier
        self._min_sharpe_1x = min_sharpe_1x
        self._config = config

    @property
    def name(self) -> str:
        return "cost"

    def _oneway_cost(self) -> float:
        # 买/卖平均单边成本：佣金 + 半边印花税 + 滑点
        return float(self._commission + 0.5 * self._stamp_tax + self._slippage)

    def evaluate(self, ctx: GateContext) -> GateResult:
        from analysis_v2.evaluation.unified_types import GateResult as GR

        try:
            factor = ctx.factor_panel
            close_df = ctx.close_data
            if factor is None or close_df is None or close_df.empty:
                return GR(
                    gate_name=self.name,
                    passed=True,
                    status="SKIPPED",
                    score=0.0,
                    evidence={},
                    warnings=["Missing factor_panel or close_data for turnover-aware cost test"],
                )

            horizon = int(ctx.config.get("horizon", 5) or 5)
            common_dates = factor.index.intersection(close_df.index).sort_values()
            common_syms = factor.columns.intersection(close_df.columns)
            if len(common_dates) < 60 or len(common_syms) < 25:
                return GR(
                    gate_name=self.name,
                    passed=True,
                    status="SKIPPED",
                    score=0.0,
                    evidence={},
                    warnings=["Insufficient aligned dates/symbols for cost evaluation"],
                )

            F = factor.loc[common_dates, common_syms].to_numpy(dtype=float)
            close_mat = close_df.loc[common_dates, common_syms]
            daily_ret = close_mat.pct_change().to_numpy(dtype=float)

            tradable_df = ctx.cache.get("tradable_panel")
            if isinstance(tradable_df, pd.DataFrame):
                tradable = tradable_df.reindex(index=common_dates, columns=common_syms).fillna(False).to_numpy(dtype=bool)
            else:
                tradable = np.isfinite(close_mat.to_numpy(dtype=float))

            # 方向锁定：优先使用 ctx.cache / ctx.config，否则在前半段锁定
            direction = ctx.cache.get("aligned_direction") or ctx.config.get("direction")
            if direction not in (1, -1):
                ret_h = ctx.returns_panel.get(horizon) if isinstance(ctx.returns_panel, dict) else None
                if ret_h is not None:
                    from analysis_v2.core.ic_core import cross_sectional_ic

                    ic_s = cross_sectional_ic(factor.loc[common_dates, common_syms], ret_h.reindex(index=common_dates, columns=common_syms)).dropna()
                    half = max(len(ic_s) // 2, 1)
                    ref = float(ic_s.iloc[:half].mean()) if len(ic_s) >= 20 else float(ic_s.mean()) if len(ic_s) else 1.0
                    direction = 1 if ref >= 0 else -1
                else:
                    direction = 1
            direction = int(direction)

            # 基准日收益：优先 benchmark_returns，否则等权基准
            bench_s = ctx.cache.get("benchmark_returns")
            if isinstance(bench_s, pd.Series):
                bench_ret = bench_s.reindex(common_dates).fillna(0.0).to_numpy(dtype=float)
            else:
                bench_ret = np.nanmean(np.where(tradable, daily_ret, np.nan), axis=1)
                bench_ret = np.where(np.isfinite(bench_ret), bench_ret, 0.0)

            T = len(common_dates)
            rebal_days = list(range(0, T - 1, max(horizon, 1)))
            c1 = self._oneway_cost()
            c2 = c1 * self._stress_multiplier

            q5_gross = np.zeros(T, dtype=float)
            q5_net1 = np.zeros(T, dtype=float)
            q5_net2 = np.zeros(T, dtype=float)
            q1_gross = np.zeros(T, dtype=float)
            turnovers_q5: list[float] = []
            turnovers_q1: list[float] = []
            prev_q5: set[int] = set()
            prev_q1: set[int] = set()

            for i_r, t in enumerate(rebal_days):
                t_end = rebal_days[i_r + 1] if i_r + 1 < len(rebal_days) else T - 1
                if t + 1 > t_end:
                    continue
                fv = F[t] * direction
                valid_idx = np.where(np.isfinite(fv) & tradable[t + 1])[0]
                if len(valid_idx) < 25:
                    continue
                order = np.argsort(fv[valid_idx])
                splits = np.array_split(valid_idx[order], 5)
                q5_idx, q1_idx = splits[4], splits[0]
                q5_set, q1_set = set(q5_idx.tolist()), set(q1_idx.tolist())

                if prev_q5:
                    to5 = 1.0 - len(q5_set & prev_q5) / max(len(q5_set), 1)
                    to1 = 1.0 - len(q1_set & prev_q1) / max(len(q1_set), 1)
                    turnovers_q5.append(to5)
                    turnovers_q1.append(to1)
                else:
                    to5 = to1 = 1.0
                prev_q5, prev_q1 = q5_set, q1_set

                r5 = np.nanmean(daily_ret[t + 1 : t_end + 1, q5_idx], axis=1)
                r5 = np.where(np.isfinite(r5), r5, 0.0)
                r1 = np.nanmean(daily_ret[t + 1 : t_end + 1, q1_idx], axis=1)
                r1 = np.where(np.isfinite(r1), r1, 0.0)

                q5_gross[t + 1 : t_end + 1] = r5
                q5_net1[t + 1 : t_end + 1] = r5
                q5_net2[t + 1 : t_end + 1] = r5
                q1_gross[t + 1 : t_end + 1] = r1

                q5_net1[t + 1] -= 2.0 * c1 * to5
                q5_net2[t + 1] -= 2.0 * c2 * to5

            def _ann_stats(r: np.ndarray) -> tuple[float, float]:
                r = r[1:]
                if len(r) < 20:
                    return 0.0, 0.0
                nav = np.cumprod(1.0 + r)
                ann = float(nav[-1] ** (243.0 / len(r)) - 1.0) if nav[-1] > 0 else -1.0
                sd = float(np.std(r, ddof=1))
                sh = float((np.mean(r) / sd) * math.sqrt(243.0)) if sd > 1e-12 else 0.0
                return ann, sh

            long_gross_ann, _ = _ann_stats(q5_gross)
            long_net1_ann, long_sharpe1 = _ann_stats(q5_net1)
            long_net2_ann, long_sharpe2 = _ann_stats(q5_net2)
            bench_ann, _ = _ann_stats(bench_ret)
            ex1 = long_net1_ann - bench_ann
            ex2 = long_net2_ann - bench_ann
            avg_to = float(np.mean(turnovers_q5)) if turnovers_q5 else 1.0

            ls_net1 = q5_net1 - q1_gross
            for i_r, t in enumerate(rebal_days):
                if t + 1 < T:
                    to_s = turnovers_q1[i_r - 1] if (i_r > 0 and i_r - 1 < len(turnovers_q1)) else 1.0
                    ls_net1[t + 1] -= 2.0 * c1 * to_s
            ls_net1_ann, ls_sharpe1 = _ann_stats(ls_net1)

            if self._long_only:
                passed = bool(ex1 > 0.0 and ex2 > 0.0 and long_sharpe1 >= self._min_sharpe_1x)
                score = float(ex2)
            else:
                passed = bool(ls_sharpe1 > 0.0 and ls_net1_ann > 0.0)
                score = float(ls_sharpe1)

            warnings = []
            if not passed:
                warnings.append(
                    f"真实换手({avg_to:.1%}/期)扣费后纯多超额 1x={ex1:.2%}, 2x={ex2:.2%}, Sharpe={long_sharpe1:.2f} 未达标"
                )

            return GR(
                gate_name=self.name,
                passed=passed,
                score=score,
                evidence={
                    "long_only": self._long_only,
                    "direction": direction,
                    "rebal_horizon": horizon,
                    "oneway_cost_1x": c1,
                    "oneway_cost_2x": c2,
                    "avg_period_turnover": round(avg_to, 4),
                    "long_ann_gross": round(long_gross_ann, 4),
                    "long_ann_net_1x": round(long_net1_ann, 4),
                    "long_ann_net_2x": round(long_net2_ann, 4),
                    "benchmark_ann": round(bench_ann, 4),
                    "long_excess_1x": round(ex1, 4),
                    "long_excess_2x": round(ex2, 4),
                    "long_sharpe_1x": round(long_sharpe1, 4),
                    "long_sharpe_2x": round(long_sharpe2, 4),
                    "ls_ann_net_1x": round(ls_net1_ann, 4),
                    "ls_sharpe_1x": round(ls_sharpe1, 4),
                },
                warnings=warnings,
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
