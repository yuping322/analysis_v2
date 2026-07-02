"""
快速评估全部基础因子，筛选 top 因子并入库。
用法: uv run python scripts/debug/eval_base_factors.py
"""

from __future__ import annotations
import json, time, sys, logging
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic, ic_half_life, ic_ir, ic_mean
from analysis_v2.core.config import TEMP_ALPHA_LAB_CHAMPIONS_DIR
from analysis_v2.ml.platform.evaluators.config import AlphaLabConfig, APlusCriteria
from analysis_v2.ml.platform.data import load_factor_panel
from analysis_v2.ml.platform.evaluators.a_plus_grader import _build_wide, _safe_half_life, _compute_total_score
from analysis_v2.ml.platform.evaluators.multi_period import compute_period_stats
from analysis_v2.ml.platform.evaluators.pool_grader import evaluate_pools
from analysis_v2.ml.platform.evaluators.anti_overfit_wrap import run_anti_overfit
from analysis_v2.ml.platform.evaluators.grade_thresholds import get_grade
from analysis_v2.ml.platform.primitives.expression_utils import count_expression_complexity
from analysis_v2.ml.platform.registry.a_plus_registry import ALChampionRegistry

logging.basicConfig(level=logging.WARNING, format='%(levelname)s %(message)s')
logger = logging.getLogger(__name__)

cfg = AlphaLabConfig()
r_w = None

def quick_ir(fp, r_w, col):
    """快速计算 IC IR（~2s）。"""
    f_w = fp[col].unstack(level=1)
    cd = f_w.index.intersection(r_w.index)
    cs = f_w.columns.intersection(r_w.columns)
    f_w, r = f_w.loc[cd, cs], r_w.loc[cd, cs]
    ic = cross_sectional_ic(f_w, r).dropna()
    if len(ic) < 20:
        return 0.0
    return float(ic.mean() / (ic.std() + 1e-8))

def full_eval(fp, r_w, col, cfg):
    """完整评估一个因子（~15s）。"""
    f_w = fp[col].unstack(level=1)
    return _build_wide(fp, col)
    
t0 = time.time()
print("Loading panel...")
fp, rp, _ = load_factor_panel(years=cfg.years, min_coverage=cfg.min_coverage, cache_to_parquet=True)
r_w = rp['future_return_1d'].unstack(level=1)
factor_cols = [c for c in fp.columns if c not in {'future_return_1d','returns','market_cap','close'}]
print(f"Panel loaded: {fp.shape}, {len(factor_cols)} factors")

# ── Step 1: Quick IC IR screen ──
print(f"\nStep 1: Quick IC IR screen for {len(factor_cols)} factors...")
t1 = time.time()
ir_results = []
for i, col in enumerate(factor_cols):
    try:
        ir = quick_ir(fp, r_w, col)
        ir_results.append({'name': col, 'ir': abs(ir)})
    except Exception:
        pass
    if (i+1) % 50 == 0:
        print(f"  [{i+1}/{len(factor_cols)}] {time.time()-t1:.0f}s")

print(f"Screened {len(ir_results)} factors in {time.time()-t1:.0f}s")

# Show distribution
irs = sorted([r['ir'] for r in ir_results], reverse=True)
print(f"\nIC IR distribution:")
for pct, label in [(0.01, 'Top1'), (0.05, 'Top5'), (0.10, 'Top10'), (0.25, 'Top25'), (0.50, 'Med')]:
    idx = max(0, int(len(irs) * pct) - 1)
    print(f"  {label}: {irs[idx]:.3f}")

# ── Step 2: Full eval top-20 ──
top_n = 30
ir_results.sort(key=lambda r: -r['ir'])
top_names = [r['name'] for r in ir_results[:top_n]]
print(f"\nStep 2: Full evaluation of top {top_n} factors...")

full_results = []
reg = ALChampionRegistry(storage_path=str(TEMP_ALPHA_LAB_CHAMPIONS_DIR))
n_registered = 0

for i, col in enumerate(top_names):
    t2 = time.time()
    try:
        f_w = _build_wide(fp, col)
        cd = f_w.index.intersection(r_w.index)
        cs = f_w.columns.intersection(r_w.columns)
        f_w, r = f_w.loc[cd, cs], r_w.loc[cd, cs]
        
        ps = {str(y): compute_period_stats(f_w, r, period=str(y)) for y in cfg.years}
        pools = evaluate_pools(f_w, r, cfg.pools, fp, min_ir=cfg.a_plus.min_pool_ir)
        ao = run_anti_overfit(f_w, r)
        hl = _safe_half_life(f_w, r)
        cx = count_expression_complexity(col)
        score = _compute_total_score(ps, pools, ao, hl, cx, cfg.a_plus)
        grade = get_grade(score)
        a_plus = (score >= cfg.a_plus.min_total_score and
                  all(abs(s.ic_ir) >= cfg.a_plus.min_ir_per_year for s in ps.values()) and
                  ao.score >= cfg.a_plus.min_anti_overfit_score and
                  hl > cfg.a_plus.min_ic_half_life and
                  sum(1 for p in pools.values() if p.passed) >= cfg.a_plus.min_pools_passed and
                  cx <= cfg.a_plus.max_complexity)
        
        full_results.append({
            'name': col, 'score': round(score, 1), 'grade': grade,
            'ir': round(ao.score, 1), 'ao': ao.score, 'hl': hl,
            'pools': sum(1 for p in pools.values() if p.passed),
            'a_plus': a_plus,
            'period_irs': {p: round(s.ic_ir, 3) for p, s in ps.items()},
        })
        
        # Register
        reg.register_a_plus(
            name=f"base_{col}",
            expression=col,
            score=type('obj', (object,), {
                'total_score': score, 'is_a_plus': a_plus, 'grade': grade,
                'period_stats': ps, 'pool_scores': pools,
                'anti_overfit': ao, 'ic_half_life': hl, 'complexity': cx,
            })(),
            generation=0,
        )
        n_registered += 1
        
        print(f"  [{i+1}/{top_n}] {col:<30s} score={score:.1f} grade={grade:<3s} AO={ao.score:.0f} pools={sum(1 for p in pools.values() if p.passed)} ir={ps.get(str(cfg.years[0]), type('',(),{'ic_ir':0})()).ic_ir:.2f} ({time.time()-t2:.0f}s)")
    except Exception as e:
        print(f"  [{i+1}/{top_n}] {col:<30s} FAILED: {e}")

print(f"\nStep 3: Results")
print(f"Evaluated: {len(full_results)}, Registered: {n_registered}")

grade_dist = Counter(r['grade'] for r in full_results)
for g in sorted(grade_dist.keys()):
    print(f"  {g}: {grade_dist[g]}")

print(f"\nTop 10 by score:")
full_results.sort(key=lambda r: -r['score'])
for r in full_results[:10]:
    print(f"  {r['name'][:28]:<30s} score={r['score']:.1f} grade={r['grade']:<3s} AO={r['ao']:.0f} pools={r['pools']} a+={r['a_plus']}")

# Save top factors for GA seeding
top_seeds = [r['name'] for r in ir_results[:50]]
seed_path = Path("scripts/debug/top_factors.json")
seed_path.write_text(json.dumps({
    'top_50_by_ir': top_seeds,
    'top_20_full_scores': full_results[:20],
    'ir_distribution': {
        'p1': round(irs[0], 3),
        'p5': round(irs[max(0, len(irs)//20-1)], 3),
        'p10': round(irs[max(0, len(irs)//10-1)], 3),
        'p25': round(irs[max(0, len(irs)//4-1)], 3),
        'p50': round(irs[max(0, len(irs)//2-1)], 3),
    }
}, indent=2))
print(f"\nTop factors saved to {seed_path}")
print(f"Total time: {time.time()-t0:.0f}s")
