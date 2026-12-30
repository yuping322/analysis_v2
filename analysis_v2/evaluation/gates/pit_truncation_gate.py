"""PITTruncationGate — 真正的截断不变性未来函数审计门控（阻断级）。

核心原理：
  在截断日期 T_cut 处截断原始行情数据后重新计算因子面板 truncated_factor_panel，
  对比全量面板与截断面板在：
    1. 截断前的多个历史截面日期（抓全样本归一化/扩展窗口泄露）；
    2. 截断边界日 T_cut 当天（抓 shift(-1) / future_return_1d 类短窗口未来泄露）。

只要任一截面秩相关 < min_corr (0.999)、中位相对误差 > max_rel_diff (1e-3)，
或边界日有效覆盖率骤降 > 10%，立即阻断判 FAIL（LOOKAHEAD_LEAK）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic
from analysis_v2.evaluation.gates.base import Gate

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult


class PITTruncationGate(Gate):
    """点时不变性（PIT）真截断审计门控。"""

    severity = "blocking"

    def __init__(
        self,
        min_corr: float = 0.999,
        max_rel_diff: float = 1e-3,
        max_boundary_nan_drop: float = 0.10,
        **config: Any,
    ):
        self._min_corr = min_corr
        self._max_rel_diff = max_rel_diff
        self._max_boundary_nan_drop = max_boundary_nan_drop
        self._config = config

    @property
    def name(self) -> str:
        return "pit_truncation"

    def evaluate(self, ctx: GateContext) -> GateResult:
        from analysis_v2.evaluation.unified_types import GateResult as GR

        full_panel = ctx.factor_panel
        trunc_panel = ctx.cache.get("truncated_factor_panel")
        cutoff_date = ctx.cache.get("pit_cutoff_date")

        if full_panel is None or trunc_panel is None:
            return GR(
                gate_name=self.name,
                passed=True,
                status="SKIPPED",
                score=1.0,
                evidence={"tested": False},
                warnings=["ctx.cache 中未提供 truncated_factor_panel，跳过 PIT 真截断审计"],
            )

        try:
            common_dates = full_panel.index.intersection(trunc_panel.index).sort_values()
            common_syms = full_panel.columns.intersection(trunc_panel.columns)
            if len(common_dates) < 5 or len(common_syms) < 20:
                return GR(
                    gate_name=self.name,
                    passed=False,
                    score=0.0,
                    evidence={"tested": True, "reason": "insufficient_overlap"},
                    warnings=["截断面板与全量面板重叠日期/股票不足，无法通过 PIT 审计"],
                )

            if cutoff_date is not None:
                t_cut = pd.Timestamp(cutoff_date)
                common_dates = common_dates[common_dates <= t_cut]
            if len(common_dates) == 0:
                return GR(
                    gate_name=self.name,
                    passed=False,
                    score=0.0,
                    evidence={"tested": True, "reason": "no_dates_before_cutoff"},
                    warnings=["截断日期前无有效截面"],
                )

            # 抽样 4 个内部截面 + 必检最后一个边界日
            idx_positions = sorted(
                set(
                    [
                        int(len(common_dates) * 0.25),
                        int(len(common_dates) * 0.50),
                        int(len(common_dates) * 0.75),
                        len(common_dates) - 2,
                        len(common_dates) - 1,
                    ]
                )
            )
            check_dates = [common_dates[i] for i in idx_positions if 0 <= i < len(common_dates)]
            boundary_date = common_dates[-1]

            corrs: list[float] = []
            max_rel = 0.0
            boundary_leak_reason = None

            for d in check_dates:
                a = full_panel.loc[d, common_syms].to_numpy(dtype=float)
                b = trunc_panel.loc[d, common_syms].to_numpy(dtype=float)
                n_a = int(np.isfinite(a).sum())
                n_b = int(np.isfinite(b).sum())

                # 边界日覆盖骤降检测（精准捕捉 shift(-1) 类未来泄露）
                if d == boundary_date and n_a >= 30 and n_b < n_a * (1.0 - self._max_boundary_nan_drop):
                    boundary_leak_reason = f"boundary_nan_drop:{n_a}->{n_b}"
                    corrs.append(0.0)
                    continue

                m = np.isfinite(a) & np.isfinite(b)
                if m.sum() >= 30:
                    aligned = cross_sectional_ic(
                        pd.DataFrame([a[m]], index=[d]),
                        pd.DataFrame([b[m]], index=[d]),
                        method="rank",
                        min_stocks=30,
                    )
                    c = float(aligned.iloc[0])
                    if np.isfinite(c):
                        corrs.append(c)
                    denom = np.maximum(np.abs(a[m]), 1e-6)
                    rd = float(np.median(np.abs(a[m] - b[m]) / denom))
                    max_rel = max(max_rel, rd)

            min_corr = min(corrs) if corrs else 0.0
            passed = (
                boundary_leak_reason is None
                and min_corr >= self._min_corr
                and max_rel <= self._max_rel_diff
            )

            warnings = []
            if not passed:
                warnings.append(
                    f"LOOKAHEAD_LEAK: min_corr={min_corr:.4f}, max_rel_diff={max_rel:.4g}"
                    + (f", {boundary_leak_reason}" if boundary_leak_reason else "")
                )

            return GR(
                gate_name=self.name,
                passed=bool(passed),
                score=float(min_corr),
                evidence={
                    "tested": True,
                    "pit_status": "PIT_CLEAN" if passed else "LOOKAHEAD_LEAK",
                    "min_corr": round(float(min_corr), 6),
                    "max_rel_diff": round(float(max_rel), 6),
                    "boundary_date": str(boundary_date.date()),
                    "boundary_leak_reason": boundary_leak_reason,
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
