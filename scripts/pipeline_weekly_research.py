"""Weekly factor research pipeline orchestrator.

Calls fast_factor_pool and cluster_and_composite, then generates a
Markdown summary report comparing with the previous week's results.

Usage:
    python scripts/pipeline_weekly_research.py
    python scripts/pipeline_weekly_research.py --start 2025-05-01 --end 2026-04-30
"""
import sys, os, shutil, argparse, logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np

from scripts.fast_factor_pool import run_factor_pool
from scripts.cluster_and_composite import run_composite_research

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('pipeline_weekly')

OUT_BASE = os.path.join(os.path.dirname(__file__), '..', 'evaluation_results', 'factor_pool_scan')


def find_previous_week(today_str):
    """Find the most recent previous week directory name before today_str."""
    parent = os.path.join(OUT_BASE, 'weekly')
    if not os.path.exists(parent):
        return None
    dirs = sorted([d for d in os.listdir(parent)
                   if os.path.isdir(os.path.join(parent, d)) and d < today_str])
    return dirs[-1] if dirs else None


def generate_report(composites_df, factor_result, weekly_dir, today_str):
    """Generate weekly Markdown report with comparisons to previous week."""
    # Load previous week's results if available
    prev_week = find_previous_week(today_str)
    prev_composites = None
    prev_factors = None
    if prev_week:
        prev_dir = os.path.join(OUT_BASE, 'weekly', prev_week)
        prev_full = os.path.join(prev_dir, 'full_results.csv')
        prev_factors_csv = os.path.join(prev_dir, 'all_factors_ic.csv')
        if os.path.exists(prev_full):
            prev_composites = pd.read_csv(prev_full)
        if os.path.exists(prev_factors_csv):
            prev_factors = pd.read_csv(prev_factors_csv)

    # Compute current stats
    pos_icir = composites_df[composites_df.ic_ir > 0]
    best_icir = pos_icir.ic_ir.max() if len(pos_icir) > 0 else 0.0
    best_score = composites_df.score.max() if len(composites_df) > 0 else 0.0
    n_factors = len(factor_result)
    n_strong = (factor_result.ic_ir.abs() > 0.1).sum()
    n_positive = (composites_df.ic_ir > 0).sum()
    n_total = len(composites_df)

    # Previous stats
    prev_icir = None
    prev_score = None
    prev_n_factors = None
    prev_n_strong = None
    prev_n_positive = None
    prev_total = None

    if prev_composites is not None and len(prev_composites) > 0:
        prev_pos = prev_composites[prev_composites.ic_ir > 0]
        prev_icir = prev_pos.ic_ir.max() if len(prev_pos) > 0 else None
        prev_score = prev_composites.score.max()
        prev_n_positive = (prev_composites.ic_ir > 0).sum()
        prev_total = len(prev_composites)
    if prev_factors is not None:
        prev_n_factors = len(prev_factors)
        prev_n_strong = (prev_factors.ic_ir.abs() > 0.1).sum()

    def fmt_val(v):
        if isinstance(v, float):
            return f'{v:.4f}'
        return str(v) if v is not None else 'N/A'

    def fmt_delta(cur, prev_v):
        if prev_v is None:
            return 'N/A'
        if isinstance(cur, (int, float)) and isinstance(prev_v, (int, float)):
            return f'{cur - prev_v:+.4f}' if isinstance(cur, float) else f'{cur - prev_v:+d}'
        return 'N/A'

    lines = []
    lines.append(f'# Weekly Factor Research Report — {today_str}')
    lines.append('')

    # Summary table
    lines.append('## Summary')
    lines.append('| Metric | This Week | Last Week | Delta |')
    lines.append('|--------|-----------|-----------|-------|')
    lines.append(f'| Best IC_IR | {best_icir:.4f} | {fmt_val(prev_icir)} | {fmt_delta(best_icir, prev_icir)} |')
    lines.append(f'| Best Score | {best_score:.1f} | {fmt_val(prev_score)} | {fmt_delta(best_score, prev_score)} |')
    lines.append(f'| Total factors evaluated | {n_factors} | {fmt_val(prev_n_factors)} | {fmt_delta(n_factors, prev_n_factors)} |')
    lines.append(f'| Factors with \\|IC_IR\\|>0.1 | {n_strong} | {fmt_val(prev_n_strong)} | {fmt_delta(n_strong, prev_n_strong)} |')
    lines.append(f'| Positive IC_IR composites | {n_positive}/{n_total} | {fmt_val(prev_n_positive)}{("/"+str(prev_total) if prev_total is not None else "")} | - |')
    lines.append('')

    # Top 10 by IC_IR
    lines.append('## Top 10 Composites (by IC_IR)')
    lines.append('| Rank | Combination | k | Weight | IC | IC_IR | Spread t-stat | Score |')
    lines.append('|------|-------------|---|--------|----|-------|---------------|-------|')
    top10 = composites_df.nlargest(10, 'ic_ir')
    for i, row in enumerate(top10.itertuples(), 1):
        # row.combination can be very long; truncate if needed
        combo = getattr(row, 'combination', 'N/A')
        k_val = getattr(row, 'k', '')
        ws = getattr(row, 'weight_scheme', '')
        ic_m = getattr(row, 'ic_mean', 0.0)
        ic_ir = getattr(row, 'ic_ir', 0.0)
        sp_t = getattr(row, 'spread_t_stat', 0.0)
        sc = getattr(row, 'score', 0.0)
        lines.append(f'| {i} | {combo} | {k_val} | {ws} | {ic_m:.4f} | {ic_ir:.4f} | {sp_t:.1f} | {sc:.1f} |')
    lines.append('')

    # Factor importance ranking
    lines.append('## Factor Importance (appearances in top 100)')
    lines.append('| Factor | |IC_IR| | Appearances |')
    lines.append('|--------|---------|-------------|')
    top100 = composites_df.head(100)
    factor_counts = {}
    for combo in top100.combination:
        for f in combo.split('+'):
            factor_counts[f] = factor_counts.get(f, 0) + 1
    factor_icir = {}
    for _, row in factor_result.iterrows():
        factor_icir[row['factor']] = row['ic_ir']
    sorted_factors = sorted(factor_counts.items(), key=lambda x: x[1], reverse=True)
    for f, count in sorted_factors:
        icir = factor_icir.get(f, 0)
        lines.append(f'| {f} | {abs(icir):.3f} | {count} |')
    lines.append('')

    # IC_IR distribution
    lines.append('## IC_IR Distribution')
    icir = composites_df.ic_ir
    gt05 = (icir > 0.5).sum()
    g3_5 = ((icir > 0.3) & (icir <= 0.5)).sum()
    g1_3 = ((icir > 0.1) & (icir <= 0.3)).sum()
    g0_1 = ((icir > 0) & (icir <= 0.1)).sum()
    neg = (icir <= 0).sum()
    lines.append(f'- >0.5: {gt05} combos')
    lines.append(f'- 0.3-0.5: {g3_5} combos')
    lines.append(f'- 0.1-0.3: {g1_3} combos')
    lines.append(f'- 0-0.1: {g0_1} combos')
    lines.append(f'- Negative: {neg} combos')

    report_path = os.path.join(weekly_dir, 'report.md')
    with open(report_path, 'w') as f:
        f.write('\n'.join(lines))
    logger.info(f"Report saved to {report_path}")


def main():
    parser = argparse.ArgumentParser(description='Weekly factor research pipeline')
    parser.add_argument('--cache-dir', default='data_cache')
    parser.add_argument('--start', default='2025-05-01')
    parser.add_argument('--end', default='2026-04-30')
    args = parser.parse_args()

    from datetime import datetime
    today_str = datetime.now().strftime('%Y-%m-%d')
    weekly_dir = os.path.join(OUT_BASE, 'weekly', today_str)
    os.makedirs(weekly_dir, exist_ok=True)

    # Step 1: Factor pool evaluation
    logger.info("=== Step 1: Factor Pool Evaluation ===")
    factor_result = run_factor_pool(args.cache_dir, args.start, args.end)
    logger.info(f"Evaluated {len(factor_result)} factors")

    # Copy factor results to weekly dir
    for fname in ['all_factors_ic.csv', 'candidates_icir_0.05.csv']:
        src = os.path.join(OUT_BASE, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(weekly_dir, fname))

    # Step 2: Composite research
    logger.info("=== Step 2: Composite Research ===")
    composites_df, selected_df = run_composite_research(
        args.cache_dir, args.start, args.end
    )
    if composites_df is None or len(composites_df) == 0:
        logger.error("Composite research returned no results. Exiting.")
        return
    logger.info(f"Evaluated {len(composites_df)} composites, {len(selected_df)} selected factors")

    # Copy composite results to weekly dir
    for fname in ['expanded_composite_results.csv', 'expanded_composite_top100.csv',
                  'expanded_composite_best_by_k.csv', 'selected_factors.csv']:
        src = os.path.join(OUT_BASE, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(weekly_dir, fname))

    # Save additional CSVs in weekly dir
    composites_df.to_csv(os.path.join(weekly_dir, 'full_results.csv'), index=False)
    composites_df.head(100).to_csv(os.path.join(weekly_dir, 'top100.csv'), index=False)
    best_by_k = composites_df.loc[composites_df.groupby(['k', 'weight_scheme'])['score'].idxmax()]
    best_by_k.to_csv(os.path.join(weekly_dir, 'best_by_k.csv'), index=False)

    # Step 3: Generate report
    logger.info("=== Step 3: Generating Report ===")
    generate_report(composites_df, factor_result, weekly_dir, today_str)

    logger.info(f"Weekly research complete. Results in {weekly_dir}")


if __name__ == '__main__':
    main()
