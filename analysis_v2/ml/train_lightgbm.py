"""
Re-export shim — migrated to analysis_v2.ml.platform.ml.train_lightgbm.
"""
from __future__ import annotations

import warnings

warnings.warn(
    "analysis_v2.ml.train_lightgbm is deprecated. Use analysis_v2.ml.platform.ml.train_lightgbm instead.",
    DeprecationWarning,  # 截止 2026-08 迭代删除
    stacklevel=2,
)

"""
Train a LightGBM model for factor combination.

Uses 22 clustered factors (from cluster_and_composite.py) as features
to predict 1-day forward returns. Implements walk-forward time-series
cross-validation and compares against linear baselines.
"""

import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

_PERSIST_SAVE = joblib.dump
_PERSIST_LOAD = joblib.load

LIGHTGBM_AVAILABLE = False
try:
    import lightgbm as lgb

    LIGHTGBM_AVAILABLE = True
except ImportError:
    pass

from sklearn.ensemble import GradientBoostingRegressor


def _build_model(n_estimators, learning_rate, max_depth, min_samples_leaf):
    if LIGHTGBM_AVAILABLE:
        return lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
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
    return GradientBoostingRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_samples_leaf=max(50, min_samples_leaf or 50),
        subsample=0.7,
        max_features=0.7,
        random_state=42,
        validation_fraction=0.15,
        n_iter_no_change=30,
        tol=1e-4,
        verbose=0,
    )


from analysis_v2.ml.factor_combo import (
    build_prediction_panel as _build_panel,
)
from analysis_v2.ml.factor_combo import (
    compute_rank_ic_metrics as _compute_metrics,
)
from analysis_v2.ml.factor_combo import (
    linear_composite as _linear,
)
from analysis_v2.ml.factor_combo import (
    load_data as _load_data,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
OUT_DIR = os.path.join(
    PROJECT_ROOT, "data_cache", "temp", "evaluation", "factor_pool_scan"
)
DATA_PATH = os.path.join(OUT_DIR, "composite_data.pkl")

load_data = lambda: _load_data(DATA_PATH)
compute_rank_ic_metrics = _compute_metrics
linear_composite = _linear
build_prediction_panel = _build_panel


def train_lightgbm_model(
    train_end: str,
    test_end: str,
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    max_depth: int = 4,
    min_samples_leaf: int = 50,
) -> dict:
    """训练 LightGBM 模型并评估，返回结果 json 可序列化 dict"""

    warnings.filterwarnings("ignore")

    print("=" * 70)
    print("LightGBM Factor Combination Training")
    print("=" * 70)

    print("\n[1] Loading composite data...")
    df, weights, selected, rets, zscore_panels = load_data()
    all_dates = sorted(df.index.get_level_values("date").unique())
    print(
        f"    Loaded: {len(df)} samples, {len(all_dates)} dates, "
        f"{len(selected)} factors"
    )
    print(f"    Date range: {all_dates[0]} to {all_dates[-1]}")

    print("\n[2] Splitting data...")
    if test_end:
        df = df[df.index.get_level_values("date") <= test_end]
        all_dates = sorted(df.index.get_level_values("date").unique())

    n_dates = len(all_dates)

    if train_end:
        train_dates = [d for d in all_dates if d <= train_end]
        remaining = [d for d in all_dates if d > train_end]
        n_remaining = len(remaining)
        if n_remaining >= 4:
            n_val = n_remaining // 2
            val_dates = remaining[:n_val]
            test_dates = remaining[n_val:]
        elif n_remaining >= 2:
            val_dates = remaining[:1]
            test_dates = remaining[1:]
        else:
            val_dates = []
            test_dates = remaining
    else:
        n_train = int(n_dates * 0.5)
        n_val = int(n_dates * 0.25)
        train_dates = all_dates[:n_train]
        val_dates = all_dates[n_train : n_train + n_val]
        test_dates = all_dates[n_train + n_val :]

    print(
        f"    Train: {train_dates[0]} to {train_dates[-1]} ({len(train_dates)} dates)"
    )
    if val_dates:
        print(f"    Val:   {val_dates[0]} to {val_dates[-1]} ({len(val_dates)} dates)")
    else:
        print("    Val:   empty")
    print(
        f"    Test:  {test_dates[0]} to {test_dates[-1]} ({len(test_dates)} dates)"
        if test_dates
        else "    Test:  empty"
    )

    train_mask = df.index.get_level_values("date").isin(train_dates)
    val_mask = df.index.get_level_values("date").isin(val_dates)
    test_mask = df.index.get_level_values("date").isin(test_dates)

    X_train = df.loc[train_mask].reset_index()
    X_val = df.loc[val_mask].reset_index() if val_dates else None
    X_test = df.loc[test_mask].reset_index() if test_dates else None

    y_train = X_train.pop("target")
    if X_val is not None:
        y_val = X_val.pop("target")
    if X_test is not None:
        y_test = X_test.pop("target")

    print(
        f"    Samples: train={len(X_train)}, "
        f"val={len(X_val) if X_val is not None else 0}, "
        f"test={len(X_test) if X_test is not None else 0}"
    )

    feature_cols = selected

    model_type = "LightGBM" if LIGHTGBM_AVAILABLE else "sklearn GBR"
    print(f"\n[3] Training {model_type}...")
    model = _build_model(n_estimators, learning_rate, max_depth, min_samples_leaf)

    model.fit(X_train[feature_cols].values, y_train.values)

    if LIGHTGBM_AVAILABLE:
        print(
            f"    Training complete. "
            f"Best iteration: {model.booster_.current_iteration()}"
        )
    else:
        print("    Training complete.")

    print("\n[4] Evaluating on test set...")

    pred_panel = None
    ml_metrics = {}
    if X_test is not None:
        pred_panel = build_prediction_panel(model, X_test, feature_cols)
        pred_panel = pred_panel.reindex(index=test_dates)
        ml_metrics = compute_rank_ic_metrics(pred_panel, rets)
        if ml_metrics:
            print(
                f"    LightGBM IC_mean={ml_metrics['ic_mean']:.4f}, "
                f"IC_IR={ml_metrics['ic_ir']:.4f}, "
                f"IC_pos={ml_metrics['ic_pos_ratio']:.1%}, "
                f"t={ml_metrics['spread_t_stat']:.2f}"
            )

    print("\n[5] Linear baselines...")

    ew_panel = linear_composite(zscore_panels, selected, weights, "ew")
    if test_dates:
        ew_panel = ew_panel.reindex(index=test_dates)
    ew_metrics = compute_rank_ic_metrics(ew_panel, rets) if test_dates else {}
    if ew_metrics:
        print(
            f"    EW  IC_mean={ew_metrics['ic_mean']:.4f}, "
            f"IC_IR={ew_metrics['ic_ir']:.4f}, "
            f"IC_pos={ew_metrics['ic_pos_ratio']:.1%}, "
            f"t={ew_metrics['spread_t_stat']:.2f}"
        )

    icir_panel = linear_composite(zscore_panels, selected, weights, "icir")
    if test_dates:
        icir_panel = icir_panel.reindex(index=test_dates)
    icir_metrics = compute_rank_ic_metrics(icir_panel, rets) if test_dates else {}
    if icir_metrics:
        print(
            f"    ICIR IC_mean={icir_metrics['ic_mean']:.4f}, "
            f"IC_IR={icir_metrics['ic_ir']:.4f}, "
            f"IC_pos={icir_metrics['ic_pos_ratio']:.1%}, "
            f"t={icir_metrics['spread_t_stat']:.2f}"
        )

    print("\n[6] 5-fold expanding window CV...")
    cv_results = []

    dates = df.index.get_level_values("date").unique().sort_values()
    tscv = TimeSeriesSplit(n_splits=5)
    for fold, (train_idx, val_idx) in enumerate(tscv.split(dates)):
        train_dates = dates[train_idx]
        val_dates = dates[val_idx]
        train_mask = df.index.get_level_values("date").isin(train_dates)
        val_mask = df.index.get_level_values("date").isin(val_dates)
        X_tr = df.loc[train_mask, feature_cols].values
        y_tr = df.loc[train_mask, "target"].values
        X_va = df.loc[val_mask, feature_cols].values
        y_va = df.loc[val_mask, "target"].values

        model_cv = _build_model(
            n_estimators, learning_rate, max_depth, min_samples_leaf
        )
        model_cv.fit(X_tr, y_tr)

        fold_df = df.loc[val_mask].copy()
        fold_df["pred"] = model_cv.predict(X_va)
        fold_panel = fold_df.reset_index().pivot_table(index="date", columns="symbol", values="pred")

        cv_metrics = compute_rank_ic_metrics(fold_panel, rets)
        if cv_metrics:
            cv_results.append(cv_metrics)
            print(
                f"    Fold {fold + 1}: IC_mean={cv_metrics['ic_mean']:.4f}, "
                f"IC_IR={cv_metrics['ic_ir']:.4f}"
            )

    if cv_results:
        cv_mean_ic = np.mean([r["ic_mean"] for r in cv_results])
        cv_mean_ir = np.mean([r["ic_ir"] for r in cv_results])
        print(f"    CV Avg: IC_mean={cv_mean_ic:.4f}, IC_IR={cv_mean_ir:.4f}")

    print("\n[7] Feature importance...")
    importance = pd.DataFrame(
        {"factor": feature_cols, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)

    print(importance.head(10).to_string(index=False))

    print("\n[8] Saving results...")
    os.makedirs(OUT_DIR, exist_ok=True)

    model_path = os.path.join(OUT_DIR, "ml_model.pkl")
    with open(model_path, "wb") as f:
        _PERSIST_SAVE({"model": model, "selected": selected}, f)
    print(f"    Model: {model_path}")

    imp_path = os.path.join(OUT_DIR, "ml_feature_importance.csv")
    importance.to_csv(imp_path, index=False)
    print(f"    Feature importance: {imp_path}")

    X_all = df.reset_index()
    y_all = X_all.pop("target")
    all_preds = model.predict(X_all[feature_cols].values)
    X_all["pred"] = all_preds
    full_pred_panel = X_all.pivot_table(index="date", columns="symbol", values="pred")
    full_metrics = compute_rank_ic_metrics(full_pred_panel, rets)

    results = {
        "train_end": str(train_dates[-1]) if train_dates else None,
        "test_end": str(test_dates[-1]) if test_dates else None,
        "n_train_dates": len(train_dates),
        "n_val_dates": len(val_dates),
        "n_test_dates": len(test_dates),
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "ml": ml_metrics or {},
        "linear_ew": ew_metrics or {},
        "linear_icir": icir_metrics or {},
        "cv_5fold": {
            "ic_mean_avg": float(np.mean([r["ic_mean"] for r in cv_results])),
            "ic_ir_avg": float(np.mean([r["ic_ir"] for r in cv_results])),
            "folds": [
                {k: v for k, v in r.items() if k != "daily_ic"} for r in cv_results
            ],
        }
        if cv_results
        else {},
        "feature_importance": importance.to_dict("records"),
        "full_data_metrics": {
            "ic_mean": full_metrics["ic_mean"],
            "ic_ir": full_metrics["ic_ir"],
        }
        if full_metrics
        else {},
    }

    results_path = os.path.join(OUT_DIR, "ml_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"    Results: {results_path}")

    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    header = f"{'Method':<25} {'IC_mean':>8} {'IC_IR':>8} {'IC_pos':>8} {'t_stat':>8}"
    print(f"\n{header}")
    print("-" * 60)

    ml_label = f"{model_type} (22 factors)"
    if ml_metrics:
        print(
            f"{ml_label:<25} {ml_metrics['ic_mean']:>8.4f} "
            f"{ml_metrics['ic_ir']:>8.4f} "
            f"{ml_metrics['ic_pos_ratio']:>7.1%} "
            f"{ml_metrics['spread_t_stat']:>8.2f}"
        )
    if ew_metrics:
        print(
            f"{'EW Linear (22 factors)':<25} {ew_metrics['ic_mean']:>8.4f} "
            f"{ew_metrics['ic_ir']:>8.4f} "
            f"{ew_metrics['ic_pos_ratio']:>7.1%} "
            f"{ew_metrics['spread_t_stat']:>8.2f}"
        )
    if icir_metrics:
        print(
            f"{'ICIR Linear (22 factors)':<25} {icir_metrics['ic_mean']:>8.4f} "
            f"{icir_metrics['ic_ir']:>8.4f} "
            f"{icir_metrics['ic_pos_ratio']:>7.1%} "
            f"{icir_metrics['spread_t_stat']:>8.2f}"
        )

    print("\nDone!")

    return results
