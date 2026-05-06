#!/usr/bin/env python3
"""
Train a LightGBM model for factor combination.

Uses 22 clustered factors (from cluster_and_composite.py) as features
to predict 1-day forward returns. Implements walk-forward time-series
cross-validation and compares against linear baselines.

Usage:
    python scripts/ml_factor_combo/train_lightgbm.py \\
        --train-end 2026-03-01 \\
        --test-end 2026-04-30 \\
        --n-estimators 200
"""
import os, sys, pickle, json, argparse, warnings
from pathlib import Path

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import TimeSeriesSplit

try:
    import lightgbm as lgb
except ImportError:
    print("lightgbm not installed. Install with: pip install lightgbm")
    sys.exit(1)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
OUT_DIR = os.path.join(PROJECT_ROOT, 'evaluation_results', 'factor_pool_scan')
DATA_PATH = os.path.join(OUT_DIR, 'composite_data.pkl')


def load_data():
    data = pickle.load(open(DATA_PATH, 'rb'))
    zscore_panels = data['zscore_panels']
    weights = data['weights']
    selected = data['selected']
    rets = data['rets']

    ranked = {}
    for name in selected:
        ranked[name] = zscore_panels[name].rank(axis=1, pct=True)

    X = pd.DataFrame(index=zscore_panels[selected[0]].stack().index)
    X.index.names = ['date', 'symbol']

    for name in selected:
        X[name] = ranked[name].stack()

    y_panel = rets.rank(axis=1, pct=True) - 0.5
    y_series = y_panel.stack()
    y_series.name = 'target'

    df = X.join(y_series).dropna()
    df = df.sort_index(level='date')

    return df, weights, selected, rets, zscore_panels


def compute_rank_ic_metrics(panel, returns, min_dates=10):
    common_d = panel.index.intersection(returns.index)
    common_s = panel.columns.intersection(returns.columns)
    p = panel.loc[common_d, common_s]
    r = returns.loc[common_d, common_s]

    if len(p) < min_dates or p.shape[1] < 30:
        return None

    rank_ic = p.rank(axis=1).corrwith(r.rank(axis=1), axis=1).dropna()

    if len(rank_ic) < min_dates:
        return None

    ic_mean = float(rank_ic.mean())
    ic_std = float(rank_ic.std(ddof=1))
    ic_ir = ic_mean / ic_std if ic_std > 1e-10 else 0.0
    ic_pos = float((rank_ic > 0).mean())

    q = p.rank(axis=1, pct=True)
    q1 = q.apply(lambda x: x <= 0.2).astype(float).replace(0, np.nan)
    q5 = q.apply(lambda x: x > 0.8).astype(float).replace(0, np.nan)
    q1r = (r * q1).sum(axis=1) / q1.sum(axis=1)
    q5r = (r * q5).sum(axis=1) / q5.sum(axis=1)
    spread = (q5r - q1r).dropna()
    spr_mean = float(spread.mean())
    spr_se = spread.std(ddof=1) / np.sqrt(len(spread)) if len(spread) > 1 else 1.0
    spr_t = float(spr_mean / spr_se) if spr_se > 1e-10 else 0.0

    return {
        'ic_mean': round(ic_mean, 6),
        'ic_std': round(ic_std, 6),
        'ic_ir': round(ic_ir, 6),
        'ic_pos_ratio': round(ic_pos, 4),
        'spread_t_stat': round(spr_t, 4),
        'daily_ic': rank_ic.values.tolist(),
        'n_dates': len(rank_ic),
        'n_stocks': p.shape[1],
    }


def linear_composite(zscore_panels, factor_names, weights, scheme='ew'):
    ws = [weights[n][scheme] for n in factor_names]
    total_w = sum(ws)
    result = None
    for name, w in zip(factor_names, ws):
        z = zscore_panels[name] * w
        result = z.copy() if result is None else result + z
    return result / total_w


def build_prediction_panel(model, X_df, feature_cols):
    predictions = model.predict(X_df[feature_cols].values)
    panel_df = X_df[['date', 'symbol']].copy()
    panel_df['pred'] = predictions
    return panel_df.pivot_table(index='date', columns='symbol', values='pred')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-end', type=str, default=None,
                        help='End date for training (e.g., 2026-03-01)')
    parser.add_argument('--test-end', type=str, default=None,
                        help='End date for test (e.g., 2026-04-30)')
    parser.add_argument('--n-estimators', type=int, default=200,
                        help='Number of boosting rounds')
    parser.add_argument('--learning-rate', type=float, default=0.05)
    parser.add_argument('--max-depth', type=int, default=6)
    args = parser.parse_args()

    print("=" * 70)
    print("LightGBM Factor Combination Training")
    print("=" * 70)

    print("\n[1] Loading composite data...")
    df, weights, selected, rets, zscore_panels = load_data()
    all_dates = sorted(df.index.get_level_values('date').unique())
    print(f"    Loaded: {len(df)} samples, {len(all_dates)} dates, "
          f"{len(selected)} factors")
    print(f"    Date range: {all_dates[0]} to {all_dates[-1]}")

    print("\n[2] Splitting data...")
    if args.test_end:
        df = df[df.index.get_level_values('date') <= args.test_end]
        all_dates = sorted(df.index.get_level_values('date').unique())

    n_dates = len(all_dates)

    if args.train_end:
        train_dates = [d for d in all_dates if d <= args.train_end]
        remaining = [d for d in all_dates if d > args.train_end]
        if len(remaining) >= 2:
            mid = len(remaining) // 2
            val_dates = remaining[:mid]
            test_dates = remaining[mid:]
        else:
            val_dates = []
            test_dates = remaining
    else:
        n_train = int(n_dates * 0.6)
        n_val = int(n_dates * 0.2)
        train_dates = all_dates[:n_train]
        val_dates = all_dates[n_train:n_train + n_val]
        test_dates = all_dates[n_train + n_val:]

    print(f"    Train: {train_dates[0]} to {train_dates[-1]} "
          f"({len(train_dates)} dates)")
    if val_dates:
        print(f"    Val:   {val_dates[0]} to {val_dates[-1]} "
              f"({len(val_dates)} dates)")
    else:
        print(f"    Val:   empty")
    print(f"    Test:  {test_dates[0]} to {test_dates[-1]} "
          f"({len(test_dates)} dates)" if test_dates else "    Test:  empty")

    train_mask = df.index.get_level_values('date').isin(train_dates)
    val_mask = df.index.get_level_values('date').isin(val_dates)
    test_mask = df.index.get_level_values('date').isin(test_dates)

    X_train = df.loc[train_mask].reset_index()
    X_val = df.loc[val_mask].reset_index() if val_dates else None
    X_test = df.loc[test_mask].reset_index() if test_dates else None

    y_train = X_train.pop('target')
    if X_val is not None:
        y_val = X_val.pop('target')
    if X_test is not None:
        y_test = X_test.pop('target')

    print(f"    Samples: train={len(X_train)}, "
          f"val={len(X_val) if X_val is not None else 0}, "
          f"test={len(X_test) if X_test is not None else 0}")

    feature_cols = selected

    print("\n[3] Training LightGBM...")
    model = lgb.LGBMRegressor(
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    eval_set = None
    if X_val is not None:
        eval_set = [(X_val[feature_cols].values, y_val.values)]

    model.fit(
        X_train[feature_cols].values, y_train.values,
        eval_set=eval_set,
    )
    print(f"    Training complete. "
          f"Best iteration: {model.booster_.current_iteration()}")

    print("\n[4] Evaluating on test set...")

    pred_panel = None
    ml_metrics = {}
    if X_test is not None:
        pred_panel = build_prediction_panel(model, X_test, feature_cols)
        pred_panel = pred_panel.reindex(index=test_dates)
        ml_metrics = compute_rank_ic_metrics(pred_panel, rets)
        if ml_metrics:
            print(f"    LightGBM IC_mean={ml_metrics['ic_mean']:.4f}, "
                  f"IC_IR={ml_metrics['ic_ir']:.4f}, "
                  f"IC_pos={ml_metrics['ic_pos_ratio']:.1%}, "
                  f"t={ml_metrics['spread_t_stat']:.2f}")

    print("\n[5] Linear baselines...")

    ew_panel = linear_composite(zscore_panels, selected, weights, 'ew')
    if test_dates:
        ew_panel = ew_panel.reindex(index=test_dates)
    ew_metrics = compute_rank_ic_metrics(ew_panel, rets) if test_dates else {}
    if ew_metrics:
        print(f"    EW  IC_mean={ew_metrics['ic_mean']:.4f}, "
              f"IC_IR={ew_metrics['ic_ir']:.4f}, "
              f"IC_pos={ew_metrics['ic_pos_ratio']:.1%}, "
              f"t={ew_metrics['spread_t_stat']:.2f}")

    icir_panel = linear_composite(zscore_panels, selected, weights, 'icir')
    if test_dates:
        icir_panel = icir_panel.reindex(index=test_dates)
    icir_metrics = compute_rank_ic_metrics(icir_panel, rets) if test_dates else {}
    if icir_metrics:
        print(f"    ICIR IC_mean={icir_metrics['ic_mean']:.4f}, "
              f"IC_IR={icir_metrics['ic_ir']:.4f}, "
              f"IC_pos={icir_metrics['ic_pos_ratio']:.1%}, "
              f"t={icir_metrics['spread_t_stat']:.2f}")

    print("\n[6] 5-fold expanding window CV...")
    cv_results = []

    X_full = df.reset_index()
    y_full = X_full.pop('target')

    tscv = TimeSeriesSplit(n_splits=5)
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X_full)):
        X_tr = X_full[feature_cols].values[train_idx]
        y_tr = y_full.values[train_idx]
        X_va = X_full[feature_cols].values[val_idx]
        y_va = y_full.values[val_idx]

        model_cv = lgb.LGBMRegressor(
            n_estimators=args.n_estimators,
            learning_rate=args.learning_rate,
            max_depth=args.max_depth,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        model_cv.fit(X_tr, y_tr)

        fold_df = X_full.iloc[val_idx].copy()
        fold_df['pred'] = model_cv.predict(X_va)
        fold_panel = fold_df.pivot_table(
            index='date', columns='symbol', values='pred'
        )

        cv_metrics = compute_rank_ic_metrics(fold_panel, rets)
        if cv_metrics:
            cv_results.append(cv_metrics)
            print(f"    Fold {fold + 1}: IC_mean={cv_metrics['ic_mean']:.4f}, "
                  f"IC_IR={cv_metrics['ic_ir']:.4f}")

    if cv_results:
        cv_mean_ic = np.mean([r['ic_mean'] for r in cv_results])
        cv_mean_ir = np.mean([r['ic_ir'] for r in cv_results])
        print(f"    CV Avg: IC_mean={cv_mean_ic:.4f}, "
              f"IC_IR={cv_mean_ir:.4f}")

    print("\n[7] Feature importance...")
    importance = pd.DataFrame({
        'factor': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    print(importance.head(10).to_string(index=False))

    print("\n[8] Saving results...")
    os.makedirs(OUT_DIR, exist_ok=True)

    model_path = os.path.join(OUT_DIR, 'ml_model.pkl')
    pickle.dump({'model': model, 'selected': selected}, open(model_path, 'wb'))
    print(f"    Model: {model_path}")

    imp_path = os.path.join(OUT_DIR, 'ml_feature_importance.csv')
    importance.to_csv(imp_path, index=False)
    print(f"    Feature importance: {imp_path}")

    X_all = df.reset_index()
    y_all = X_all.pop('target')
    all_preds = model.predict(X_all[feature_cols].values)
    X_all['pred'] = all_preds
    full_pred_panel = X_all.pivot_table(
        index='date', columns='symbol', values='pred'
    )
    full_metrics = compute_rank_ic_metrics(full_pred_panel, rets)

    results = {
        'train_end': str(train_dates[-1]) if train_dates else None,
        'test_end': str(test_dates[-1]) if test_dates else None,
        'n_train_dates': len(train_dates),
        'n_val_dates': len(val_dates),
        'n_test_dates': len(test_dates),
        'n_estimators': args.n_estimators,
        'learning_rate': args.learning_rate,
        'max_depth': args.max_depth,
        'ml': ml_metrics if ml_metrics else {},
        'linear_ew': ew_metrics if ew_metrics else {},
        'linear_icir': icir_metrics if icir_metrics else {},
        'cv_5fold': {
            'ic_mean_avg': float(np.mean([r['ic_mean']
                                         for r in cv_results])),
            'ic_ir_avg': float(np.mean([r['ic_ir']
                                       for r in cv_results])),
            'folds': [{k: v for k, v in r.items() if k != 'daily_ic'}
                      for r in cv_results],
        } if cv_results else {},
        'feature_importance': importance.to_dict('records'),
        'full_data_metrics': {
            'ic_mean': full_metrics['ic_mean'],
            'ic_ir': full_metrics['ic_ir'],
        } if full_metrics else {},
    }

    results_path = os.path.join(OUT_DIR, 'ml_results.json')
    json.dump(results, open(results_path, 'w'), indent=2, default=str)
    print(f"    Results: {results_path}")

    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    header = f"{'Method':<25} {'IC_mean':>8} {'IC_IR':>8} {'IC_pos':>8} {'t_stat':>8}"
    print(f"\n{header}")
    print("-" * 60)

    if ml_metrics:
        print(f"{'LightGBM (22 factors)':<25} {ml_metrics['ic_mean']:>8.4f} "
              f"{ml_metrics['ic_ir']:>8.4f} "
              f"{ml_metrics['ic_pos_ratio']:>7.1%} "
              f"{ml_metrics['spread_t_stat']:>8.2f}")
    if ew_metrics:
        print(f"{'EW Linear (22 factors)':<25} {ew_metrics['ic_mean']:>8.4f} "
              f"{ew_metrics['ic_ir']:>8.4f} "
              f"{ew_metrics['ic_pos_ratio']:>7.1%} "
              f"{ew_metrics['spread_t_stat']:>8.2f}")
    if icir_metrics:
        print(f"{'ICIR Linear (22 factors)':<25} {icir_metrics['ic_mean']:>8.4f} "
              f"{icir_metrics['ic_ir']:>8.4f} "
              f"{icir_metrics['ic_pos_ratio']:>7.1%} "
              f"{icir_metrics['spread_t_stat']:>8.2f}")

    print("\nDone!")


if __name__ == '__main__':
    main()
