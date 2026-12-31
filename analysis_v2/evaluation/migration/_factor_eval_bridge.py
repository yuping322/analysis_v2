"""M5 migration bridge adapting analysis_v2 callers to factor-evaluation v1.0.

Follows docs/migration.md field mappings and fallback guarantees:
- Read-only in-memory evaluation via ``factor_evaluation`` (never writes ledger
  or certificates, never alters legacy consumer outputs).
- Maps ``summary.ic_ir`` -> ``true_ir``, ``summary.nw_p`` -> ``ic_nw_p_value``,
  ``by_group.mean_return`` -> ``q1_return`` / ``q5_return`` (when G=5),
  ``summary.spread_mean`` -> ``spread_return``, and
  ``daily.n_factor.sum() / daily.n_eligible.sum()`` -> ``coverage``.
- Provides shadow-comparison helpers for ``enhanced_metrics``,
  ``compute_factor_returns``, ``QualityAnalyzer``, ``EvaluationEngine``, and
  ``UnifiedEvaluator`` (including batch-level BHY adjustment).
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import pandas as pd
from factor_evaluation import (
    EvaluationResult,
    PortfolioResult,
    evaluate,
    factor_portfolios,
    summarize_portfolios,
)
from factor_evaluation.research import adjust_pvalues


def _prepare_common_panels(
    factor_panel: pd.DataFrame,
    other_panel: pd.DataFrame,
    *,
    eligible: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Normalize daily tz-naive axes and align factor, other, and eligible panels."""
    f = factor_panel.copy()
    o = other_panel.copy()
    f.index = pd.DatetimeIndex(pd.to_datetime(f.index)).tz_localize(None).normalize()
    o.index = pd.DatetimeIndex(pd.to_datetime(o.index)).tz_localize(None).normalize()
    f.columns = pd.Index([str(c).upper() for c in f.columns], name="symbol")
    o.columns = pd.Index([str(c).upper() for c in o.columns], name="symbol")

    # Deduplicate messy legacy axes (keep latest observation / rightmost column)
    if f.index.has_duplicates:
        f = f.loc[~f.index.duplicated(keep="last")]
    if o.index.has_duplicates:
        o = o.loc[~o.index.duplicated(keep="last")]
    if f.columns.has_duplicates:
        f = f.loc[:, ~f.columns.duplicated(keep="last")]
    if o.columns.has_duplicates:
        o = o.loc[:, ~o.columns.duplicated(keep="last")]

    common_dates = f.index.intersection(o.index).sort_values()
    common_syms = f.columns.intersection(o.columns).sort_values()

    f_aligned = (
        f.loc[common_dates, common_syms]
        .astype("float64")
        .replace([np.inf, -np.inf], np.nan)
    )
    o_aligned = (
        o.loc[common_dates, common_syms]
        .astype("float64")
        .replace([np.inf, -np.inf], np.nan)
    )

    if eligible is not None:
        e = eligible.copy()
        e.index = pd.DatetimeIndex(pd.to_datetime(e.index)).tz_localize(None).normalize()
        e.columns = pd.Index([str(c).upper() for c in e.columns], name="symbol")
        if e.index.has_duplicates:
            e = e.loc[~e.index.duplicated(keep="last")]
        if e.columns.has_duplicates:
            e = e.loc[:, ~e.columns.duplicated(keep="last")]
        e_aligned = e.reindex(index=common_dates, columns=common_syms, fill_value=False).astype(
            bool
        )
    else:
        e_aligned = pd.DataFrame(True, index=common_dates, columns=common_syms, dtype=bool)

    return f_aligned, o_aligned, e_aligned


def evaluate_panel_v1(
    factor_panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    *,
    eligible: pd.DataFrame | None = None,
    entry_shift: int = 1,
    horizon: int = 1,
    method: Literal["rank", "pearson"] = "rank",
    min_observations: int = 10,
    min_dates: int = 10,
    groups: int = 5,
    nw_lags: int | None = None,
) -> EvaluationResult:
    """Run ``factor_evaluation.evaluate`` on analysis_v2-style panels."""
    f_al, r_al, e_al = _prepare_common_panels(factor_panel, forward_returns, eligible=eligible)
    lags = horizon - 1 if nw_lags is None else nw_lags
    return evaluate(
        f_al,
        forward_returns=r_al,
        eligible=e_al,
        entry_shift=entry_shift,
        horizon=horizon,
        method=method,
        min_observations=min_observations,
        min_dates=min_dates,
        groups=groups,
        nw_lags=lags,
    )


def map_evaluation_to_legacy_fields(result: EvaluationResult) -> dict[str, Any]:
    """Map ``EvaluationResult`` to legacy analysis_v2 summary field names (docs/migration.md)."""
    s = result.summary
    n_elig_tot = int(result.daily["n_eligible"].sum())
    n_fac_tot = int(result.daily["n_factor"].sum())
    coverage = float(n_fac_tot / n_elig_tot) if n_elig_tot > 0 else math.nan

    q1_ret = math.nan
    q5_ret = math.nan
    g = result.parameters.groups
    g1 = result.by_group.xs(1, level="group")["mean_return"].dropna()
    gg = result.by_group.xs(g, level="group")["mean_return"].dropna()
    if len(g1) > 0:
        q1_ret = float(g1.mean())
    if len(gg) > 0:
        q5_ret = float(gg.mean())

    valid_mono = result.daily["monotonicity"].dropna()
    mono_mean = float(valid_mono.mean()) if len(valid_mono) > 0 else math.nan

    return {
        "n_dates": s.n_dates,
        "n_ic": s.n_ic,
        "n_spread": s.n_spread,
        "ic_mean": s.ic_mean,
        "ic_std": s.ic_std,
        "true_ir": s.ic_ir,
        "ic_positive_ratio": s.ic_positive_ratio,
        "ic_nw_t_stat": s.nw_t,
        "ic_nw_p_value": s.nw_p,
        "q1_return": q1_ret,
        "q5_return": q5_ret,
        "spread_return": s.spread_mean,
        "monotonicity": mono_mean,
        "coverage": coverage,
        "ic_reason": s.ic_reason,
        "ir_reason": s.ir_reason,
        "nw_reason": s.nw_reason,
        "spread_reason": s.spread_reason,
    }


def run_canonical_portfolios(
    factor_panel: pd.DataFrame,
    asset_returns: pd.DataFrame,
    *,
    eligible: pd.DataFrame | None = None,
    decision_dates: pd.DatetimeIndex | None = None,
    entry_shift: int = 1,
    groups: int = 5,
    min_members: int = 5,
    direction: Literal["high", "low"] = "high",
    benchmark_returns: pd.Series | None = None,
    buy_cost_bps: float = 0.0,
    sell_cost_bps: float = 0.0,
    periods_per_year: int = 252,
    risk_free_annual: float = 0.0,
    min_periods: int = 10,
) -> tuple[PortfolioResult, pd.DataFrame]:
    """Run ``factor_portfolios`` + ``summarize_portfolios`` from analysis_v2 panels."""
    f_al, r_al, e_al = _prepare_common_panels(factor_panel, asset_returns, eligible=eligible)
    dates = f_al.index
    if decision_dates is None:
        dec = dates[: max(1, len(dates) - entry_shift - 1)]
    else:
        dec = pd.DatetimeIndex(pd.to_datetime(decision_dates)).tz_localize(None).normalize()

    if benchmark_returns is None:
        bench = pd.Series(np.nan, index=dates, dtype="float64")
    else:
        b = benchmark_returns.copy()
        b.index = pd.DatetimeIndex(pd.to_datetime(b.index)).tz_localize(None).normalize()
        bench = b.reindex(dates).astype("float64")

    path = factor_portfolios(
        f_al,
        asset_returns=r_al,
        eligible=e_al,
        decision_dates=dec,
        entry_shift=entry_shift,
        groups=groups,
        min_members=min_members,
        direction=direction,
        benchmark_returns=bench,
        buy_cost_bps=buy_cost_bps,
        sell_cost_bps=sell_cost_bps,
    )
    summary = summarize_portfolios(
        path,
        periods_per_year=periods_per_year,
        risk_free_annual=risk_free_annual,
        min_periods=min_periods,
    )
    return path, summary


def shadow_compare_ic(
    legacy_ic: pd.Series,
    new_result: EvaluationResult,
    *,
    atol: float = 1e-12,
    rtol: float = 1e-9,
) -> pd.DataFrame:
    """Produce per-date differential table classifying legacy vs factor-evaluation IC."""
    old_idx = pd.DatetimeIndex(pd.to_datetime(legacy_ic.index)).tz_localize(None).normalize()
    old_s = pd.Series(legacy_ic.to_numpy(dtype=np.float64), index=old_idx)
    new_s = new_result.daily["ic"]
    all_dates = old_s.index.union(new_s.index).sort_values()

    rows: list[dict[str, object]] = []
    for dt in all_dates:
        ov = float(old_s.get(dt, np.nan))
        nv = float(new_s.get(dt, np.nan))
        if math.isnan(ov) and math.isnan(nv):
            status = "MATCH"
        elif math.isnan(ov) != math.isnan(nv):
            status = (
                str(new_result.daily.loc[dt, "ic_reason"])
                if dt in new_s.index
                else "TIME_ALIGNMENT"
            )
        elif math.isclose(ov, nv, rel_tol=rtol, abs_tol=atol):
            status = "MATCH"
        else:
            status = "DIFF"
        rows.append(
            {
                "date": dt,
                "ic_old": ov,
                "ic_new": nv,
                "abs_diff": abs(ov - nv) if not (math.isnan(ov) or math.isnan(nv)) else math.nan,
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def _abs_diff(a: float, b: float) -> float:
    return abs(a - b) if not (math.isnan(a) or math.isnan(b)) else math.nan


def shadow_compare_enhanced_metrics(
    factor_panels: dict[str, pd.DataFrame],
    close_panel: pd.DataFrame,
    legacy_df: pd.DataFrame,
    *,
    min_dates: int = 10,
    min_stocks: int = 10,
    quantiles: int = 5,
) -> pd.DataFrame:
    """Run read-only in-memory factor-evaluation shadow comparison for enhanced_metrics."""
    if legacy_df.empty or close_panel.empty:
        return pd.DataFrame()

    fwd_returns = close_panel.pct_change(fill_method=None).shift(-1)
    legacy_by_factor = {
        str(row["factor"]): row for _, row in legacy_df.iterrows() if "factor" in row
    }

    rows: list[dict[str, object]] = []
    for fname, fp in factor_panels.items():
        if fname not in legacy_by_factor:
            continue
        leg = legacy_by_factor[fname]
        try:
            res = evaluate_panel_v1(
                fp,
                fwd_returns,
                entry_shift=1,
                horizon=1,
                method="rank",
                min_observations=min_stocks,
                min_dates=min_dates,
                groups=quantiles,
                nw_lags=0,
            )
            mapped = map_evaluation_to_legacy_fields(res)
        except Exception:
            continue

        leg_ic = float(leg.get("ic_mean", math.nan))
        new_ic = float(mapped["ic_mean"])
        leg_ir = float(leg.get("ic_ir", math.nan))
        new_ir = float(mapped["true_ir"])

        rows.append(
            {
                "factor": fname,
                "ic_mean_legacy": leg_ic,
                "ic_mean_v1": new_ic,
                "ic_mean_abs_diff": _abs_diff(leg_ic, new_ic),
                "ic_ir_legacy": leg_ir,
                "true_ir_v1": new_ir,
                "ir_abs_diff": _abs_diff(leg_ir, new_ir),
                "nw_p_v1": mapped["ic_nw_p_value"],
                "q1_ret_v1": mapped["q1_return"],
                "q5_ret_v1": mapped["q5_return"],
                "spread_v1": mapped["spread_return"],
                "coverage_v1": mapped["coverage"],
                "ic_reason": mapped["ic_reason"],
                "spread_reason": mapped["spread_reason"],
            }
        )

    return pd.DataFrame(rows)


def shadow_compare_factor_returns(
    factor_panels: dict[str, pd.DataFrame],
    close_panel: pd.DataFrame,
    legacy_returns_df: pd.DataFrame,
    *,
    n_quantiles: int = 5,
    min_dates: int = 10,
    min_members: int = 2,
) -> pd.DataFrame:
    """Run read-only canonical portfolio shadow comparison for Phase 2 factor_returns."""
    if close_panel.empty or not factor_panels:
        return pd.DataFrame()

    asset_returns = close_panel.pct_change(fill_method=None)
    legacy_by_factor: dict[str, Any] = {}
    if not legacy_returns_df.empty and "factor" in legacy_returns_df.columns:
        legacy_by_factor = {str(row["factor"]): row for _, row in legacy_returns_df.iterrows()}

    rows: list[dict[str, object]] = []
    for fname, fp in factor_panels.items():
        if len(fp) < min_dates:
            continue
        try:
            path, summ = run_canonical_portfolios(
                fp,
                asset_returns,
                entry_shift=1,
                groups=n_quantiles,
                min_members=min_members,
                direction="high",
                buy_cost_bps=0.0,
                sell_cost_bps=0.0,
                periods_per_year=252,
                risk_free_annual=0.0,
                min_periods=min_dates,
            )
        except Exception:
            continue

        top_row = summ.loc[n_quantiles]
        bot_row = summ.loc[1]
        top_net = path.groups.xs(n_quantiles, level="group")["net_return"]
        bot_net = path.groups.xs(1, level="group")["net_return"]
        spread_net = (top_net - bot_net).dropna()
        v1_spread_mean = float(spread_net.mean()) if len(spread_net) > 0 else math.nan

        leg = legacy_by_factor.get(fname)
        leg_spread = float(leg["spread_mean"]) if leg is not None else math.nan
        leg_ann = float(leg["annualized_spread"]) if leg is not None else math.nan

        rows.append(
            {
                "factor": fname,
                "spread_mean_legacy": leg_spread,
                "spread_mean_v1": v1_spread_mean,
                "spread_mean_abs_diff": _abs_diff(leg_spread, v1_spread_mean),
                "ann_spread_legacy": leg_ann,
                "top_cagr_v1": float(top_row["cagr"]),
                "bot_cagr_v1": float(bot_row["cagr"]),
                "top_sharpe_v1": float(top_row["sharpe"]),
                "top_max_dd_v1": float(top_row["max_drawdown"]),
                "top_path_reason": top_row["path_reason"],
                "n_spread_days_v1": len(spread_net),
            }
        )

    return pd.DataFrame(rows)


def shadow_compare_quality_gate(
    factor_panel: pd.DataFrame,
    primary_returns: pd.DataFrame,
    legacy_result: Any,
    *,
    factor_name: str = "factor",
    min_observations: int = 30,
    min_dates: int = 10,
    groups: int = 5,
    horizon: int = 1,
) -> dict[str, Any]:
    """Run read-only factor-evaluation shadow comparison for QualityAnalyzer / UnifiedEvaluator."""
    try:
        res = evaluate_panel_v1(
            factor_panel,
            primary_returns,
            entry_shift=1,
            horizon=horizon,
            method="rank",
            min_observations=min_observations,
            min_dates=min_dates,
            groups=groups,
            nw_lags=max(0, horizon - 1),
        )
        mapped = map_evaluation_to_legacy_fields(res)
    except Exception as exc:
        return {
            "factor": factor_name,
            "v1_summary": {},
            "diffs": {},
            "daily_ic_diff": pd.DataFrame(),
            "ic_diff_count": 0,
            "shadow_error": str(exc),
        }

    leg_ic = getattr(legacy_result, "ic_analysis", None)
    leg_grp = getattr(legacy_result, "group_analysis", None)

    leg_ic_mean = float(getattr(leg_ic, "ic_mean", math.nan))
    leg_ic_ir = float(getattr(leg_ic, "ic_ir", math.nan))
    leg_nw_t = float(getattr(leg_ic, "ic_nw_t_stat", math.nan))
    leg_nw_p = float(getattr(leg_ic, "ic_nw_p_value", math.nan))
    leg_q1 = float(getattr(leg_grp, "q1_return", math.nan))
    leg_q5 = float(getattr(leg_grp, "q5_return", math.nan))
    leg_spread = float(getattr(leg_grp, "spread_return", math.nan))

    rolling_ic = getattr(leg_ic, "rolling_ic", None)
    if isinstance(rolling_ic, pd.Series) and len(rolling_ic) > 0:
        daily_ic_diff = shadow_compare_ic(rolling_ic, res)
        diff_count = int((daily_ic_diff["status"] == "DIFF").sum())
    else:
        daily_ic_diff = pd.DataFrame()
        diff_count = 0

    return {
        "factor": factor_name,
        "v1_summary": mapped,
        "diffs": {
            "ic_mean_abs_diff": _abs_diff(leg_ic_mean, float(mapped["ic_mean"])),
            "ir_abs_diff": _abs_diff(leg_ic_ir, float(mapped["true_ir"])),
            "nw_t_abs_diff": _abs_diff(leg_nw_t, float(mapped["ic_nw_t_stat"])),
            "nw_p_abs_diff": _abs_diff(leg_nw_p, float(mapped["ic_nw_p_value"])),
            "q1_abs_diff": _abs_diff(leg_q1, float(mapped["q1_return"])),
            "q5_abs_diff": _abs_diff(leg_q5, float(mapped["q5_return"])),
            "spread_abs_diff": _abs_diff(leg_spread, float(mapped["spread_return"])),
        },
        "daily_ic_diff": daily_ic_diff,
        "ic_diff_count": diff_count,
    }


def shadow_batch_bhy(
    nw_pvalues: dict[str, float | None],
    *,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Apply BHY multiple-testing adjustment to batch raw NW p-values (docs/migration.md)."""
    if not nw_pvalues:
        return pd.DataFrame(columns=["factor", "p_value", "q_value", "rejected"])
    adj_df = adjust_pvalues(nw_pvalues, method="BY")
    q_vals = adj_df["adjusted_p"].to_numpy(dtype=np.float64)
    return pd.DataFrame(
        {
            "factor": adj_df["hypothesis_id"].astype(str).to_numpy(),
            "p_value": adj_df["raw_p"].to_numpy(dtype=np.float64),
            "q_value": q_vals,
            "rejected": (q_vals <= alpha),
        }
    )
