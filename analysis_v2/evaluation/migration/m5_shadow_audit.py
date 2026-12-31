"""M5 differential audit harness for analysis_v2 -> factor-evaluation v1.0.

Implements the exact differential schemas and reason taxonomy specified in
``factor-evaluation/docs/migration.md`` (§4.3):
- Daily differential table:
  ``case_id, date, n_pairs_old, n_pairs_new, ic_old, ic_new, spread_old, spread_new, reason``
- Group membership differential table:
  ``case_id, date, symbol, old_group, new_group``
- Reason taxonomy:
  ``MATCH, TIME_ALIGNMENT, TIE_RULE, GROUP_BOUNDARY, MISSING_LABEL,
  ICIR_SCALE, HAC_DENOMINATOR, WEIGHT_DRIFT, FEE_BASE, UNKNOWN``
- Cutover gate: ``unknown_count == 0``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from analysis_v2.core import ic_core
from analysis_v2.evaluation.migration._factor_eval_bridge import (
    _prepare_common_panels,
    evaluate_panel_v1,
    map_evaluation_to_legacy_fields,
    shadow_batch_bhy,
    shadow_compare_factor_returns,
)

DIFF_REASONS = (
    "MATCH",
    "TIME_ALIGNMENT",
    "TIE_RULE",
    "GROUP_BOUNDARY",
    "MISSING_LABEL",
    "ICIR_SCALE",
    "HAC_DENOMINATOR",
    "WEIGHT_DRIFT",
    "FEE_BASE",
    "UNKNOWN",
)


@dataclass(frozen=True)
class M5AuditReport:
    """Structured output of an M5 differential shadow audit."""

    daily_diff: pd.DataFrame
    member_diff: pd.DataFrame
    portfolio_diff: pd.DataFrame
    batch_bhy: pd.DataFrame
    summary_by_case: pd.DataFrame
    unknown_count: int
    ready_for_cutover: bool


def _legacy_groups_for_date(fv: pd.Series, groups: int) -> pd.Series:
    """Replicate legacy percentile/rank grouping (enhanced_metrics / quantize_factor)."""
    pct = fv.rank(pct=True)
    return (pct * groups).clip(0, groups - 1e-10).astype(int) + 1


def _canonical_groups_for_date(fv: pd.Series, groups: int) -> pd.Series:
    """Replicate factor-evaluation v1.0 tie-safe equal-frequency grouping."""
    n = len(fv)
    order = np.argsort(fv.to_numpy(dtype=np.float64), kind="mergesort")
    vals = fv.to_numpy(dtype=np.float64)[order]
    g_arr = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and vals[j] == vals[i]:
            j += 1
        mid_rank = 0.5 * (i + (j - 1))
        grp = math.floor(mid_rank * groups / n) + 1
        grp = min(max(grp, 1), groups)
        g_arr[i:j] = grp
        i = j
    out = np.empty(n, dtype=np.int64)
    out[order] = g_arr
    return pd.Series(out, index=fv.index, dtype=np.int64)


def run_m5_shadow_audit(
    factor_panels: dict[str, pd.DataFrame],
    close_panel: pd.DataFrame,
    *,
    eligible: pd.DataFrame | None = None,
    groups: int = 5,
    min_observations: int = 10,
    min_dates: int = 10,
    method: Literal["rank", "pearson"] = "rank",
    alpha: float = 0.05,
    atol: float = 1e-12,
    rtol: float = 1e-9,
) -> M5AuditReport:
    """Run full M5 read-only differential audit on user-supplied historical panels."""
    fwd1 = close_panel.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).shift(-1)

    daily_rows: list[dict[str, Any]] = []
    member_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    nw_pvalues: dict[str, float | None] = {}

    for case_id, fp in factor_panels.items():
        f_al, r_al, e_al = _prepare_common_panels(fp, fwd1, eligible=eligible)
        if f_al.empty or r_al.empty:
            summary_rows.append(
                {
                    "case_id": case_id,
                    "n_dates": 0,
                    "n_ic": 0,
                    "ic_mean_v1": math.nan,
                    "true_ir_v1": math.nan,
                    "nw_p_v1": math.nan,
                    "spread_v1": math.nan,
                    "coverage_v1": math.nan,
                    "unknown_count": 0,
                }
            )
            continue
        res = evaluate_panel_v1(
            f_al,
            r_al,
            eligible=e_al,
            entry_shift=1,
            horizon=1,
            method=method,
            min_observations=min_observations,
            min_dates=min_dates,
            groups=groups,
            nw_lags=0,
        )
        mapped = map_evaluation_to_legacy_fields(res)
        nw_pvalues[case_id] = (
            float(mapped["ic_nw_p_value"])
            if mapped["ic_nw_p_value"] is not None and pd.notna(mapped["ic_nw_p_value"])
            else None
        )

        # Legacy cross-sectional IC on the same eligible-masked panel
        f_masked = f_al.where(e_al)
        old_ic_s = ic_core.cross_sectional_ic(
            f_masked, r_al, method=method, min_stocks=min_observations
        )
        new_daily = res.daily

        case_unknown = 0
        for dt in f_al.index:
            f_row = f_masked.loc[dt].dropna()
            r_row = r_al.loc[dt].reindex(f_row.index)
            valid_pairs = r_row.dropna()
            n_pairs_old = len(valid_pairs)
            n_pairs_new = int(new_daily.loc[dt, "n_pairs"]) if dt in new_daily.index else 0

            ic_old = float(old_ic_s.get(dt, math.nan))
            ic_new = float(new_daily.loc[dt, "ic"]) if dt in new_daily.index else math.nan

            # Legacy spread vs canonical spread
            spread_old = math.nan
            has_ties = bool(f_row.duplicated().any())
            has_missing_label = bool(r_row.isna().any())
            member_mismatch = False

            if len(f_row) >= groups:
                old_g = _legacy_groups_for_date(f_row, groups)
                new_g = _canonical_groups_for_date(f_row, groups)
                diff_syms = old_g.index[old_g != new_g]
                if len(diff_syms) > 0:
                    member_mismatch = True
                    member_rows.extend(
                        {
                            "case_id": case_id,
                            "date": dt,
                            "symbol": str(sym),
                            "old_group": int(old_g.loc[sym]),
                            "new_group": int(new_g.loc[sym]),
                        }
                        for sym in diff_syms
                    )
                # Compute legacy spread skipping missing returns
                q1_r = r_row[old_g == 1].dropna()
                qg_r = r_row[old_g == groups].dropna()
                if len(q1_r) > 0 and len(qg_r) > 0:
                    spread_old = float(qg_r.mean() - q1_r.mean())

            spread_new = (
                float(new_daily.loc[dt, "spread"]) if dt in new_daily.index else math.nan
            )

            ic_match = (math.isnan(ic_old) and math.isnan(ic_new)) or (
                not math.isnan(ic_old)
                and not math.isnan(ic_new)
                and math.isclose(ic_old, ic_new, rel_tol=rtol, abs_tol=atol)
            )
            spread_match = (math.isnan(spread_old) and math.isnan(spread_new)) or (
                not math.isnan(spread_old)
                and not math.isnan(spread_new)
                and math.isclose(spread_old, spread_new, rel_tol=rtol, abs_tol=atol)
            )

            if ic_match and spread_match:
                reason = "MATCH"
            elif not ic_match:
                if dt not in new_daily.index:
                    reason = "TIME_ALIGNMENT"
                elif math.isnan(ic_old) != math.isnan(ic_new):
                    ic_reason = new_daily.loc[dt, "ic_reason"]
                    if pd.notna(ic_reason) and str(ic_reason) in {
                        "DEGENERATE_FACTOR",
                        "DEGENERATE_RETURN",
                    }:
                        reason = "TIE_RULE"
                    elif has_missing_label:
                        reason = "MISSING_LABEL"
                    else:
                        reason = "TIME_ALIGNMENT"
                elif has_ties:
                    reason = "TIE_RULE"
                else:
                    reason = "UNKNOWN"
            # IC matched; classify first spread difference
            elif math.isnan(spread_new) and not math.isnan(spread_old) and has_missing_label:
                reason = "MISSING_LABEL"
            elif has_ties and member_mismatch:
                reason = "TIE_RULE"
            elif member_mismatch:
                reason = "GROUP_BOUNDARY"
            else:
                reason = "UNKNOWN"

            if reason == "UNKNOWN":
                case_unknown += 1

            daily_rows.append(
                {
                    "case_id": case_id,
                    "date": dt,
                    "n_pairs_old": n_pairs_old,
                    "n_pairs_new": n_pairs_new,
                    "ic_old": ic_old,
                    "ic_new": ic_new,
                    "spread_old": spread_old,
                    "spread_new": spread_new,
                    "reason": reason,
                }
            )

        summary_rows.append(
            {
                "case_id": case_id,
                "n_dates": mapped["n_dates"],
                "n_ic": mapped["n_ic"],
                "ic_mean_v1": mapped["ic_mean"],
                "true_ir_v1": mapped["true_ir"],
                "nw_p_v1": mapped["ic_nw_p_value"],
                "spread_v1": mapped["spread_return"],
                "coverage_v1": mapped["coverage"],
                "unknown_count": case_unknown,
            }
        )

    daily_diff = pd.DataFrame(daily_rows)
    member_diff = pd.DataFrame(
        member_rows,
        columns=["case_id", "date", "symbol", "old_group", "new_group"],
    )
    portfolio_diff = shadow_compare_factor_returns(
        factor_panels,
        close_panel,
        pd.DataFrame(),
        n_quantiles=groups,
        min_dates=min_dates,
        min_members=max(1, min_observations // groups),
    )
    batch_bhy = shadow_batch_bhy(nw_pvalues, alpha=alpha)
    summary_by_case = pd.DataFrame(summary_rows)
    total_unknown = (
        int((daily_diff["reason"] == "UNKNOWN").sum()) if not daily_diff.empty else 0
    )

    return M5AuditReport(
        daily_diff=daily_diff,
        member_diff=member_diff,
        portfolio_diff=portfolio_diff,
        batch_bhy=batch_bhy,
        summary_by_case=summary_by_case,
        unknown_count=total_unknown,
        ready_for_cutover=(total_unknown == 0),
    )
