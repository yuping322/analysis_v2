"""
诊断脚本：评估全部 259 个基础因子的 A+ 评分分布。
跳过 matplotlib 依赖，内联评分函数。
"""

from __future__ import annotations

import json
import time
from collections import Counter

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic, ic_half_life, ic_ir, ic_mean
from analysis_v2.ml.platform.evaluators.config import APlusCriteria
from analysis_v2.ml.platform.data import load_factor_panel
from analysis_v2.ml.platform.evaluators.anti_overfit_wrap import run_anti_overfit
from analysis_v2.ml.platform.evaluators.multi_period import compute_period_stats
from analysis_v2.ml.platform.evaluators.pool_grader import evaluate_pools
from analysis_v2.ml.platform.evaluators.grade_thresholds import get_grade
from analysis_v2.ml.platform.primitives.expression_utils import count_expression_complexity


def _build_wide(panel_df, factor_col=None):
    if isinstance(panel_df, pd.Series):
        return panel_df.unstack(level=1)
    if factor_col and factor_col in panel_df.columns:
        return panel_df[factor_col].unstack(level=1)
    if panel_df.shape[1] == 1:
        return panel_df.iloc[:, 0].unstack(level=1)
    return panel_df


def _safe_half_life(factor_wide, returns_wide):
    try:
        ic_series = cross_sectional_ic(factor_wide, returns_wide).dropna()
        if len(ic_series) < 20:
            return 0.0
        return float(ic_half_life(ic_series))
    except Exception:
        return 0.0


def _compute_total_score(period_stats, pool_scores, anti_overfit, ic_half_life,
                         complexity, criteria):
    avg_ir = float(np.mean([abs(s.ic_ir) for s in period_stats.values()])) if period_stats else 0.0
    ir_score = min(100.0, avg_ir * 50.0)
    ic_mean_c = float(np.mean([abs(s.ic_mean) for s in period_stats.values()])) if period_stats else 0.0
    ic_score = min(100.0, ic_mean_c * 1000.0)
    pos_ratio = float(np.mean([s.ic_pos_ratio for s in period_stats.values()])) if period_stats else 0.0
    pos_score = pos_ratio * 100.0
    half_life_score = min(100.0, ic_half_life * 5.0)
    n_pools_passed = sum(1 for ps in pool_scores.values() if ps.passed)
    pool_score = (n_pools_passed / max(len(pool_scores), 1)) * 100.0
    ao_score = anti_overfit.score
    penalty = max(0.0, (complexity - 15) * 2.0)
    total = (0.20 * ir_score + 0.15 * ic_score + 0.10 * pos_score
             + 0.10 * half_life_score + 0.10 * pool_score + 0.35 * ao_score) - penalty
    return max(0.0, min(100.0, total))


t0 = time.time()
years = (2024, 2025, 2026)
criteria = APlusCriteria.from_preset("balanced")

print(f"Loading panel for years {years}...")
fp, rp, _ = load_factor_panel(years=years, min_coverage=0.6, cache_to_parquet=True)
print(f"Panel shape: {fp.shape}, dates={fp.index.get_level_values(0).nunique()}, symbols={fp.index.get_level_values(1).nunique()}")

factor_cols = [c for c in fp.columns if c not in {"future_return_1d", "returns", "market_cap", "close"}]
print(f"Total factor columns: {len(factor_cols)}")

returns_wide = _build_wide(rp, "future_return_1d")

results = []
for i, col in enumerate(factor_cols):
    if i % 50 == 0:
        print(f"  [{i}/{len(factor_cols)}] evaluating...")
    try:
        f_w = _build_wide(fp, col)
        common_dates = f_w.index.intersection(returns_wide.index)
        common_syms = f_w.columns.intersection(returns_wide.columns)
        f_w = f_w.loc[common_dates, common_syms]
        r_w = returns_wide.loc[common_dates, common_syms]
        if f_w.shape[0] < 20 or f_w.shape[1] < 30:
            continue

        period_stats = {}
        for y in years:
            period_stats[str(int(y))] = compute_period_stats(f_w, r_w, period=str(int(y)))

        ic_all = cross_sectional_ic(f_w, r_w).dropna()
        overall_ir = float(ic_ir(ic_all)) if len(ic_all) > 20 else 0.0
        overall_ic_mean = float(ic_mean(ic_all)) if len(ic_all) > 20 else 0.0

        pool_scores = evaluate_pools(
            factor_wide=f_w, returns_wide=r_w,
            pools=["HS300", "ZZ500", "ZZ1000", "ALL"],
            panel_for_universe=fp, min_ir=criteria.min_pool_ir,
        )
        ao = run_anti_overfit(f_w, r_w)
        hl = _safe_half_life(f_w, r_w)
        complexity = count_expression_complexity(col)
        total_score = _compute_total_score(period_stats, pool_scores, ao, hl, complexity, criteria)
        grade = get_grade(total_score)

        results.append({
            "name": col,
            "total_score": round(total_score, 1),
            "grade": grade,
            "overall_ir": round(overall_ir, 4),
            "overall_ic_mean": round(overall_ic_mean, 6),
            "half_life": round(hl, 1),
            "ao_score": round(ao.score, 0),
            "ao_passed": ao.passed_count,
            "n_pools_passed": sum(1 for ps in pool_scores.values() if ps.passed),
            "complexity": complexity,
            "period_irs": {p: round(s.ic_ir, 4) for p, s in period_stats.items()},
        })
    except Exception as e:
        pass

elapsed = time.time() - t0
print(f"\nEvaluated {len(results)} factors in {elapsed:.1f}s")

grade_counts = Counter(r["grade"] for r in results)
print(f"\nGrade distribution (preset={criteria.min_total_score}+):")
for g in sorted(grade_counts.keys()):
    print(f"  {g}: {grade_counts[g]}")

results.sort(key=lambda r: r["total_score"], reverse=True)
print(f"\nTop 20 factors by total_score:")
print(f"{'Rank':<5} {'Name':<35} {'Score':<8} {'Grade':<6} {'IR':<8} {'HL':<6} {'AO':<6} {'Pools':<6}")
for i, r in enumerate(results[:20]):
    print(f"{i+1:<5} {r['name'][:33]:<35} {r['total_score']:<8} {r['grade']:<6} {r['overall_ir']:<8} {r['half_life']:<6} {r['ao_score']:<6} {r['n_pools_passed']:<6}")

ao_dist = Counter(r["ao_passed"] for r in results)
print(f"\nAnti-overfit passed count distribution:")
for k in sorted(ao_dist.keys()):
    print(f"  {k}/4 passed: {ao_dist[k]} factors")

hl_vals = [r["half_life"] for r in results]
print(f"\nHalf-life distribution:")
print(f"  > 0: {sum(1 for v in hl_vals if v > 0)} factors")
print(f"  > 5: {sum(1 for v in hl_vals if v > 5)} factors")
print(f"  > 10: {sum(1 for v in hl_vals if v > 10)} factors")
print(f"  = 0: {sum(1 for v in hl_vals if v == 0)} factors")

pool_dist = Counter(r["n_pools_passed"] for r in results)
print(f"\nPool pass distribution (min_ir={criteria.min_pool_ir}):")
for k in sorted(pool_dist.keys()):
    print(f"  {k}/4 pools: {pool_dist[k]} factors")

print(f"\n=== SUMMARY ===")
print(f"Factors with grade A-+: {sum(1 for r in results if r['grade'] in ('A+', 'A', 'A-'))}")
print(f"Factors with grade B+ : {sum(1 for r in results if r['grade'] == 'B+')}")
print(f"Factors with grade B  : {sum(1 for r in results if r['grade'] == 'B')}")

# Save
output = {
    "n_factors": len(results),
    "elapsed_seconds": round(elapsed, 1),
    "grade_distribution": dict(grade_counts),
    "top_factors": results[:50],
}
with open("scripts/debug/base_factor_diagnosis.json", "w") as f:
    json.dump(output, f, indent=2, ensure_ascii=False)
print("\nSaved to scripts/debug/base_factor_diagnosis.json")
