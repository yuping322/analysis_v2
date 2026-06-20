from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import spearmanr


@dataclass
class NeutralizedICResult:
    raw_ic_mean: float
    neutral_ic_mean: float
    raw_ic_ir: float
    neutral_ic_ir: float
    reduction_pct: float
    pass_gate: bool
    details: dict[str, Any] = field(default_factory=dict)
    failure_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_ic_mean": self.raw_ic_mean,
            "neutral_ic_mean": self.neutral_ic_mean,
            "raw_ic_ir": self.raw_ic_ir,
            "neutral_ic_ir": self.neutral_ic_ir,
            "reduction_pct": self.reduction_pct,
            "pass_gate": self.pass_gate,
            "failure_reasons": self.failure_reasons,
        }


def compute_neutralized_ic(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    industry_panel: pd.DataFrame | None = None,
    market_cap_panel: pd.DataFrame | None = None,
    *,
    max_reduction_pct: float = 0.5,
) -> NeutralizedICResult:
    aligned = _align_all(factor_panel, returns_panel, industry_panel, market_cap_panel)
    if aligned is None:
        return NeutralizedICResult(
            raw_ic_mean=0.0, neutral_ic_mean=0.0,
            raw_ic_ir=0.0, neutral_ic_ir=0.0,
            reduction_pct=0.0, pass_gate=False,
            failure_reasons=["data alignment failed"],
        )

    factor, returns, industry, mcap = aligned
    raw_ic = _cross_sectional_ic_series(factor, returns)
    if industry is not None:
        factor = _neutralize_industry(factor, industry)
    if mcap is not None:
        factor = _neutralize_market_cap(factor, mcap)

    neutral_ic = _cross_sectional_ic_series(factor, returns)

    if raw_ic.empty or neutral_ic.empty:
        return NeutralizedICResult(
            raw_ic_mean=0.0, neutral_ic_mean=0.0,
            raw_ic_ir=0.0, neutral_ic_ir=0.0,
            reduction_pct=0.0, pass_gate=False,
            failure_reasons=["IC computation failed"],
        )

    raw_ic_mean = float(raw_ic.mean())
    neutral_ic_mean = float(neutral_ic.mean())
    raw_ic_std = float(raw_ic.std()) if len(raw_ic) > 1 else 1.0
    neutral_ic_std = float(neutral_ic.std()) if len(neutral_ic) > 1 else 1.0
    raw_ic_ir = raw_ic_mean / raw_ic_std if raw_ic_std > 1e-12 else 0.0
    neutral_ic_ir = neutral_ic_mean / neutral_ic_std if neutral_ic_std > 1e-12 else 0.0

    reduction_pct = 0.0
    if abs(raw_ic_mean) > 1e-12:
        reduction_pct = float(max(0.0, 1.0 - abs(neutral_ic_mean) / abs(raw_ic_mean)))

    failures = []
    if reduction_pct > max_reduction_pct:
        failures.append(f"IC reduction {reduction_pct:.1%} > {max_reduction_pct:.0%}")

    return NeutralizedICResult(
        raw_ic_mean=raw_ic_mean,
        neutral_ic_mean=neutral_ic_mean,
        raw_ic_ir=raw_ic_ir,
        neutral_ic_ir=neutral_ic_ir,
        reduction_pct=reduction_pct,
        pass_gate=not failures,
        failure_reasons=failures,
    )


def _align_all(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    industry: pd.DataFrame | None,
    mcap: pd.DataFrame | None,
):
    f = factor.copy()
    r = returns.copy()
    f.index = pd.to_datetime(f.index)
    r.index = pd.to_datetime(r.index)
    idx = f.index.intersection(r.index).sort_values()
    cols = f.columns.intersection(r.columns)
    if idx.empty or cols.empty:
        return None

    f = f.loc[idx, cols]
    r = r.loc[idx, cols]

    ind = None
    if industry is not None:
        ind = industry.copy()
        ind.index = pd.to_datetime(ind.index)
        common_ind = ind.index.intersection(idx)
        f = f.loc[f.index.intersection(common_ind)]
        r = r.loc[r.index.intersection(common_ind)]
        ind = ind.loc[f.index, cols]

    mc = None
    if mcap is not None:
        mc = mcap.copy()
        mc.index = pd.to_datetime(mc.index)
        common_mc = mc.index.intersection(f.index)
        f = f.loc[f.index.intersection(common_mc)]
        r = r.loc[r.index.intersection(common_mc)]
        mc = mc.loc[f.index, cols]
        if ind is not None:
            ind = ind.loc[f.index, cols]

    return f, r, ind, mc


def _neutralize_industry(factor: pd.DataFrame, industry: pd.DataFrame) -> pd.DataFrame:
    result = factor.copy()
    for date in factor.index:
        f_row = factor.loc[date]
        ind_row = industry.loc[date]
        valid = f_row.notna() & ind_row.notna()
        if valid.sum() < 10:
            continue
        f_vals = f_row[valid]
        ind_vals = ind_row[valid]
        industry_means = f_vals.groupby(ind_vals).transform("mean")
        result.loc[date, valid] = f_vals - industry_means
    return result


def _neutralize_market_cap(factor: pd.DataFrame, mcap: pd.DataFrame) -> pd.DataFrame:
    result = factor.copy()
    mcap_log = np.log(mcap.replace(0, np.nan))
    for date in factor.index:
        f_row = factor.loc[date]
        mc_row = mcap_log.loc[date]
        valid = f_row.notna() & mc_row.notna()
        if valid.sum() < 10:
            continue
        f_vals = f_row[valid].values
        mc_vals = mc_row[valid].values.astype(float)
        if np.std(mc_vals) < 1e-12:
            continue
        slope, intercept, _, _, _ = stats.linregress(mc_vals, f_vals)
        residuals = f_vals - (slope * mc_vals + intercept)
        result.loc[date, valid] = residuals
    return result


def _cross_sectional_ic_series(factor: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    ics = []
    dates = []
    for date in factor.index:
        f_vals = factor.loc[date]
        r_vals = returns.loc[date]
        valid = f_vals.notna() & r_vals.notna()
        if valid.sum() < 10:
            continue
        corr, _ = spearmanr(f_vals[valid], r_vals[valid])
        if np.isfinite(corr):
            ics.append(float(corr))
            dates.append(date)
    return pd.Series(ics, index=pd.DatetimeIndex(dates))
