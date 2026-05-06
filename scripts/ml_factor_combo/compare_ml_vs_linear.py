#!/usr/bin/env python3
"""
Compare LightGBM factor combination vs linear composite.

Loads the trained ML model, makes predictions on a test date range,
and compares against the best linear composite from
expanded_composite_results.csv.

Usage:
    python scripts/ml_factor_combo/compare_ml_vs_linear.py \\
        --test-start 2026-03-01 \\
        --test-end 2026-04-30
"""
import os, sys, pickle, argparse, warnings
from pathlib import Path

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

from analysis_v2.ml.factor_combo import (
    compute_rank_ic_metrics as _compute_metrics,
    build_features as _build_features,
    linear_composite as _linear,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
OUT_DIR = os.path.join(PROJECT_ROOT, 'evaluation_results', 'factor_pool_scan')

DATA_PATH = os.path.join(OUT_DIR, 'composite_data.pkl')
MODEL_PATH = os.path.join(OUT_DIR, 'ml_model.pkl')
LINEAR_CSV = os.path.join(OUT_DIR, 'expanded_composite_results.csv')


def load_data():
    from analysis_v2.ml.factor_combo import load_data as _ld
    df, weights, selected, rets, zscore_panels = _ld(DATA_PATH)
    return zscore_panels, weights, selected, rets


build_features = _build_features
compute_rank_ic_metrics = _compute_metrics
build_linear_composite = _linear


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test-start', type=str, default=None,
                        help='Start date for test period (e.g., 2026-03-01)')
    parser.add_argument('--test-end', type=str, default=None,
                        help='End date for test period (e.g., 2026-04-30)')
    args = parser.parse_args()

    print("=" * 70)
    print("ML vs Linear Factor Combination Comparison")
    print("=" * 70)

    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at {MODEL_PATH}")
        print("Run train_lightgbm.py first.")
        sys.exit(1)

    print("\n[1] Loading data and model...")
    zscore_panels, weights, selected_full, rets = load_data()
    saved = pickle.load(open(MODEL_PATH, 'rb'))
    if isinstance(saved, dict) and 'model' in saved:
        model = saved['model']
        selected = saved['selected']
    else:
        model = saved
        selected = selected_full

    all_dates = sorted(rets.index)
    all_symbols = sorted(rets.columns)

    if args.test_start:
        test_dates = [d for d in all_dates if d >= args.test_start]
    else:
        n_test = max(1, int(len(all_dates) * 0.2))
        test_dates = all_dates[-n_test:]

    if args.test_end:
        test_dates = [d for d in test_dates if d <= args.test_end]

    print(f"    Test period: {test_dates[0]} to {test_dates[-1]} "
          f"({len(test_dates)} dates)")

    print("\n[2] ML model predictions...")
    X_test = build_features(zscore_panels, selected, test_dates, all_symbols)
    X_test_flat = X_test.reset_index()

    preds = model.predict(X_test_flat[selected].values)
    X_test_flat['pred'] = preds
    ml_panel = X_test_flat.pivot_table(
        index='date', columns='symbol', values='pred'
    )

    ml_metrics = compute_rank_ic_metrics(ml_panel, rets)
    if ml_metrics is None:
        print("ERROR: Not enough data to compute ML metrics.")
        sys.exit(1)

    print(f"    ML IC_mean={ml_metrics['ic_mean']:.4f}, "
          f"IC_IR={ml_metrics['ic_ir']:.4f}, "
          f"IC_pos={ml_metrics['ic_pos_ratio']:.1%}, "
          f"t={ml_metrics['spread_t_stat']:.2f}")

    print("\n[3] Linear composite...")
    if not os.path.exists(LINEAR_CSV):
        print(f"WARNING: {LINEAR_CSV} not found, using EW of all factors.")
        linear_factors = selected
        linear_scheme = 'ew'
        print(f"    Using all {len(selected)} factors with EW weighting")
    else:
        linear_df = pd.read_csv(LINEAR_CSV)
        if 'score' in linear_df.columns:
            best = linear_df.nlargest(1, 'score').iloc[0]
        else:
            best = linear_df.nlargest(1, 'ic_ir').iloc[0]
        linear_factors = best['combination'].split('+')
        linear_scheme = best['weight_scheme']
        print(f"    Best combo: {best['combination']} "
                  f"(k={best['k']}, scheme={linear_scheme})")

    linear_panel = build_linear_composite(
        zscore_panels, linear_factors, weights, linear_scheme
    )
    linear_panel = linear_panel.reindex(
        index=test_dates, columns=ml_panel.columns
    )
    linear_metrics = compute_rank_ic_metrics(linear_panel, rets)

    if linear_metrics is None:
        print("ERROR: Not enough data to compute linear metrics.")
        sys.exit(1)

    print(f"    Linear IC_mean={linear_metrics['ic_mean']:.4f}, "
          f"IC_IR={linear_metrics['ic_ir']:.4f}, "
          f"IC_pos={linear_metrics['ic_pos_ratio']:.1%}, "
          f"t={linear_metrics['spread_t_stat']:.2f}")

    print("\n[4] Comparison table...")
    print()
    header = (f"{'Method':<30} {'IC_mean':>8} {'IC_IR':>8} "
              f"{'IC_pos':>8} {'Spread_t':>8}")
    print(header)
    print("-" * 70)

    print(f"{'Linear best (' + str(len(linear_factors)) + ' factors)':<30} "
          f"{linear_metrics['ic_mean']:>8.4f} "
          f"{linear_metrics['ic_ir']:>8.4f} "
          f"{linear_metrics['ic_pos_ratio']:>7.1%} "
          f"{linear_metrics['spread_t_stat']:>8.2f}")

    print(f"{'LightGBM (22 factors)':<30} "
          f"{ml_metrics['ic_mean']:>8.4f} "
          f"{ml_metrics['ic_ir']:>8.4f} "
          f"{ml_metrics['ic_pos_ratio']:>7.1%} "
          f"{ml_metrics['spread_t_stat']:>8.2f}")

    print("-" * 70)

    delta_ic = ml_metrics['ic_mean'] - linear_metrics['ic_mean']
    delta_ir = ml_metrics['ic_ir'] - linear_metrics['ic_ir']
    delta_pos = ml_metrics['ic_pos_ratio'] - linear_metrics['ic_pos_ratio']
    delta_t = ml_metrics['spread_t_stat'] - linear_metrics['spread_t_stat']

    print(f"{'Delta (ML - Linear)':<30} "
          f"{delta_ic:>+8.4f} "
          f"{delta_ir:>+8.4f} "
          f"{delta_pos:>+7.1%} "
          f"{delta_t:>+8.2f}")

    print("\nDone!")


if __name__ == '__main__':
    main()
