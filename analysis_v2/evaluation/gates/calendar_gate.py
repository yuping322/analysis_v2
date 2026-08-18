"""
CalendarGate — 日历效应分段评估。

按关键日历节点（月末/发薪日/财报公告/期权到期等）拆分因子表现。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic
from analysis_v2.evaluation.gates.base import Gate

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult


class CalendarGate(Gate):
    """日历效应分段评估 Gate。

    protocol/v1.yaml 未把日历效应列为强制检验项，定为 advisory。
    """

    severity = "advisory"

    @property
    def name(self) -> str:
        return "calendar"

    @staticmethod
    def _detect_month_ends(idx: pd.DatetimeIndex) -> np.ndarray:
        result = np.zeros(len(idx), dtype=bool)
        for yr in range(idx.year.min(), idx.year.max() + 1):
            for mo in range(1, 13):
                mask = (idx.year == yr) & (idx.month == mo)
                positions = np.where(mask)[0]
                if len(positions) >= 3:
                    result[positions[-3:]] = True
        return result

    @staticmethod
    def _detect_month_starts(idx: pd.DatetimeIndex) -> np.ndarray:
        result = np.zeros(len(idx), dtype=bool)
        for yr in range(idx.year.min(), idx.year.max() + 1):
            for mo in range(1, 13):
                mask = (idx.year == yr) & (idx.month == mo)
                positions = np.where(mask)[0]
                if len(positions) >= 3:
                    result[positions[:3]] = True
        return result

    @staticmethod
    def _detect_payday(idx: pd.DatetimeIndex) -> np.ndarray:
        result = np.zeros(len(idx), dtype=bool)
        for i, d in enumerate(idx):
            day = d.day
            if day in (9, 10, 11) or day in (24, 25, 26):
                result[i] = True
        return result

    @staticmethod
    def _detect_earnings(idx: pd.DatetimeIndex) -> np.ndarray:
        result = np.zeros(len(idx), dtype=bool)
        for i, d in enumerate(idx):
            if d.month in (4, 8, 10):
                result[i] = True
        return result

    @staticmethod
    def _detect_option_expiry(idx: pd.DatetimeIndex) -> np.ndarray:
        result = np.zeros(len(idx), dtype=bool)
        for i, d in enumerate(idx):
            if d.weekday() == 4 and 22 <= d.day <= 28:
                result[i] = True
        return result

    def evaluate(self, ctx: GateContext) -> GateResult:
        from analysis_v2.evaluation.unified_types import GateResult as GR

        close = ctx.close_data
        if close is None or close.empty:
            return GR(
                gate_name="calendar",
                passed=True,
                score=0.0,
                evidence={"calendar_breakdown": {}},
                warnings=["No close data available, skipping calendar analysis"],
            )

        idx = close.index
        if not isinstance(idx, pd.DatetimeIndex):
            return GR(
                gate_name="calendar",
                passed=True,
                score=0.0,
                evidence={"calendar_breakdown": {}},
                warnings=["Index is not DatetimeIndex, skipping calendar analysis"],
            )

        factor_panel = ctx.factor_panel
        horizon = ctx.config.get("horizon", 1)
        returns_panel = ctx.returns_panel.get(horizon)
        if returns_panel is None:
            returns_panel = ctx.returns_panel.get(1)

        if factor_panel is None or returns_panel is None:
            return GR(
                gate_name="calendar",
                passed=True,
                score=0.0,
                evidence={"calendar_breakdown": {}},
                warnings=["Factor or returns data unavailable"],
            )

        ic_full = cross_sectional_ic(
            factor_panel, returns_panel, method="rank", min_stocks=5
        ).dropna()
        if ic_full.empty:
            return GR(
                gate_name="calendar",
                passed=True,
                score=0.0,
                evidence={"calendar_breakdown": {}},
                warnings=["No valid IC values computed"],
            )

        common_dates = ic_full.index.intersection(idx)
        ic_full = ic_full[common_dates]
        idx_aligned = idx[idx.isin(common_dates)]

        if len(ic_full) == 0:
            return GR(
                gate_name="calendar",
                passed=True,
                score=0.0,
                evidence={"calendar_breakdown": {}},
                warnings=["No overlapping dates between IC and close data"],
            )

        events = {
            "month_end": self._detect_month_ends(idx_aligned),
            "month_start": self._detect_month_starts(idx_aligned),
            "payday": self._detect_payday(idx_aligned),
            "earnings_season": self._detect_earnings(idx_aligned),
            "option_expiry": self._detect_option_expiry(idx_aligned),
        }

        calendar_breakdown: dict[str, dict] = {}
        max_abs_event_ic = 0.0
        best_event: str | None = None

        for event_name, event_mask in events.items():
            n_events = int(event_mask.sum())
            if n_events < 3:
                continue

            event_ic = ic_full[event_mask]
            non_event_ic = ic_full[~event_mask]

            if len(non_event_ic) < 3:
                continue

            mean_event = float(event_ic.mean())
            mean_non = float(non_event_ic.mean())
            var_event = float(event_ic.var())
            var_non = float(non_event_ic.var())

            se = np.sqrt(var_event / n_events + var_non / len(non_event_ic))
            t_stat = (mean_event - mean_non) / se if se > 1e-15 else 0.0

            calendar_breakdown[event_name] = {
                "event_ic": round(mean_event, 6),
                "non_event_ic": round(mean_non, 6),
                "t_stat": round(float(t_stat), 6),
                "n_events": n_events,
            }

            abs_ic = abs(mean_event)
            if abs_ic > max_abs_event_ic:
                max_abs_event_ic = abs_ic
                best_event = event_name

        if not calendar_breakdown:
            return GR(
                gate_name="calendar",
                passed=True,
                score=0.0,
                evidence={"calendar_breakdown": {}},
                warnings=[
                    "No calendar events found with sufficient data (need >=3 event days)"
                ],
            )

        passed = any(abs(v["t_stat"]) > 1.96 for v in calendar_breakdown.values())
        score = max_abs_event_ic

        recommendations = []
        if best_event and passed:
            t_val = calendar_breakdown[best_event]["t_stat"]
            recommendations.append(f"检测到显著日历效应: {best_event} (t={t_val:.2f})")

        return GR(
            gate_name="calendar",
            passed=passed,
            score=round(float(score), 6),
            evidence={"calendar_breakdown": calendar_breakdown},
            recommendations=recommendations,
        )
