"""multi_period — 多年期 IC/IR 统计聚合。"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import (
    cross_sectional_ic,
    ic_ir,
    ic_mean,
    ic_positive_ratio,
    ic_std,
)

logger = logging.getLogger(__name__)


@dataclass
class PeriodICStats:
    """单个时段的 IC 统计。"""

    period: str
    n_dates: int
    ic_mean: float
    ic_std: float
    ic_ir: float
    ic_pos_ratio: float
    yearly_means: dict[str, float] = field(default_factory=dict)
    n_yearly_reversals: int = 0
    sign_consistent: bool = True

    def to_dict(self) -> dict:
        return {
            "period": self.period,
            "n_dates": self.n_dates,
            "ic_mean": self.ic_mean,
            "ic_std": self.ic_std,
            "ic_ir": self.ic_ir,
            "ic_pos_ratio": self.ic_pos_ratio,
            "yearly_means": self.yearly_means,
            "n_yearly_reversals": self.n_yearly_reversals,
            "sign_consistent": self.sign_consistent,
        }


def compute_period_stats(
    factor_wide: pd.DataFrame,
    returns_wide: pd.DataFrame,
    period: str,
    min_dates: int = 20,
) -> PeriodICStats:
    """计算指定时段（"2024"/"2025"/"2026"/"all"）的 IC 统计。"""
    common_dates = factor_wide.index.intersection(returns_wide.index)
    common_syms = factor_wide.columns.intersection(returns_wide.columns)
    if len(common_dates) == 0 or len(common_syms) == 0:
        return PeriodICStats(
            period=period,
            n_dates=0,
            ic_mean=0.0,
            ic_std=0.0,
            ic_ir=0.0,
            ic_pos_ratio=0.0,
        )

    f_w = factor_wide.loc[common_dates, common_syms]
    r_w = returns_wide.loc[common_dates, common_syms]

    ic_series = cross_sectional_ic(f_w, r_w).dropna()

    if period != "all":
        year = int(period)
        ic_series = ic_series[ic_series.index.year == year]

    if len(ic_series) < min_dates:
        return PeriodICStats(
            period=period,
            n_dates=len(ic_series),
            ic_mean=float(ic_series.mean()) if len(ic_series) else 0.0,
            ic_std=float(ic_series.std()) if len(ic_series) else 0.0,
            ic_ir=0.0,
            ic_pos_ratio=float((ic_series > 0).mean()) if len(ic_series) else 0.0,
        )

    ic_m = float(ic_mean(ic_series))
    ic_s = float(ic_std(ic_series))
    ir = float(ic_ir(ic_series)) if ic_s > 0 else 0.0
    pos = float(ic_positive_ratio(ic_series))

    yearly_means: dict[str, float] = {}
    for y in sorted(ic_series.index.year.unique()):
        ydata = ic_series[ic_series.index.year == y]
        if len(ydata) > 0:
            yearly_means[str(int(y))] = float(ydata.mean())

    signs = [np.sign(v) for v in yearly_means.values() if v != 0]
    if not signs:
        sign_consistent = True
        n_reversals = 0
    else:
        sign_consistent = len(set(signs)) <= 1
        n_reversals = sum(1 for s in signs if s != signs[0])

    return PeriodICStats(
        period=period,
        n_dates=len(ic_series),
        ic_mean=ic_m,
        ic_std=ic_s,
        ic_ir=ir,
        ic_pos_ratio=pos,
        yearly_means=yearly_means,
        n_yearly_reversals=n_reversals,
        sign_consistent=sign_consistent,
    )


__all__ = ["PeriodICStats", "compute_period_stats"]
