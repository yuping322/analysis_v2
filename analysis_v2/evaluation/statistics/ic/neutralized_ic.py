from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from analysis_v2.core import ic_core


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
            raw_ic_mean=0.0,
            neutral_ic_mean=0.0,
            raw_ic_ir=0.0,
            neutral_ic_ir=0.0,
            reduction_pct=0.0,
            pass_gate=False,
            failure_reasons=["data alignment failed"],
        )

    factor, returns, industry, mcap = aligned
    raw_ic = ic_core.cross_sectional_ic(factor, returns, method="rank", min_stocks=10)
    if industry is not None:
        factor = _neutralize_industry(factor, industry)
    if mcap is not None:
        factor = _neutralize_market_cap(factor, mcap)

    neutral_ic = ic_core.cross_sectional_ic(
        factor, returns, method="rank", min_stocks=10
    )

    if raw_ic.empty or neutral_ic.empty:
        return NeutralizedICResult(
            raw_ic_mean=0.0,
            neutral_ic_mean=0.0,
            raw_ic_ir=0.0,
            neutral_ic_ir=0.0,
            reduction_pct=0.0,
            pass_gate=False,
            failure_reasons=["IC computation failed"],
        )

    raw_ic_mean = ic_core.ic_mean(raw_ic)
    neutral_ic_mean = ic_core.ic_mean(neutral_ic)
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


def _normalize_symbol_columns(cols: pd.Index) -> pd.Index:
    """Strip exchange suffix (.SZ/.SH/.BJ) for cross-panel matching."""
    return cols.str.replace(r"\.[a-z]+$", "", regex=True)


def _align_columns(left: pd.Index, right: pd.Index) -> pd.Index:
    """Return left columns that match right columns, with suffix-stripping fallback."""
    import pandas as pd

    common = left.intersection(right)
    if len(common) > 0:
        return common
    # Try stripping exchange suffix
    left_stripped = _normalize_symbol_columns(left)
    right_stripped = _normalize_symbol_columns(right)
    left_map = dict(zip(left_stripped, left, strict=False))
    right_set = set(right_stripped)
    matched = [left_map[s] for s in left_stripped if s in right_set]
    return pd.Index(matched) if matched else pd.Index([])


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
    cols = _align_columns(f.columns, r.columns)
    if idx.empty or len(cols) == 0:
        return None

    f = f.loc[idx, cols]
    r = r.loc[idx, cols]

    ind = None
    if industry is not None:
        ind = industry.copy()
        ind.index = pd.to_datetime(ind.index)
        common_ind = ind.index.intersection(idx)
        if len(common_ind) == 0:
            ind = None
        else:
            f = f.loc[f.index.intersection(common_ind)]
            r = r.loc[r.index.intersection(common_ind)]
            ind_cols = _align_columns(f.columns, ind.columns)
            if len(ind_cols) > 0:
                ind = ind.loc[f.index, ind_cols]
                f = f.loc[:, ind_cols]
                r = r.loc[:, ind_cols]
            else:
                ind = None

    mc = None
    if mcap is not None:
        mc = mcap.copy()
        mc.index = pd.to_datetime(mc.index)
        common_mc = mc.index.intersection(f.index)
        if len(common_mc) == 0:
            mc = None
        else:
            f = f.loc[f.index.intersection(common_mc)]
            r = r.loc[r.index.intersection(common_mc)]
            mc_cols = _align_columns(f.columns, mc.columns)
            if len(mc_cols) > 0:
                mc = mc.loc[f.index, mc_cols]
                f = f.loc[:, mc_cols]
                r = r.loc[:, mc_cols]
                if ind is not None:
                    ind = ind.loc[f.index, mc_cols]
            else:
                mc = None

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
