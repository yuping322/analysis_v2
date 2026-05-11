"""
v3 ML 复合因子训练入口

从因子研究流水线加载 22 个正交因子，用 v3 的 ML 框架训练 LightGBM/GBR 模型。
复用:
  - common/preprocessing.py → 截面 rank 标准化
  - ml/model_training.py → LightGBM builder + walk-forward CV + 模型保存

用法:
    python -m analysis_v2.ml.v3.pipelines.train_composite_22
    python -m analysis_v2.ml.v3.pipelines.train_composite_22 --model-type linear
    python -m analysis_v2.ml.v3.pipelines.train_composite_22 --n-estimators 500 --learning-rate 0.01
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent.parent))
from analysis_v2.ml.v3.common.preprocessing import preprocess_for_training
from analysis_v2.ml.v3.ml.model_training import TrainingConfig, train_model

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("train_composite_22")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent.parent
COMPOSITE_DATA = (
    PROJECT_ROOT
    / "data_cache"
    / "temp"
    / "evaluation"
    / "factor_pool_scan"
    / "composite_data.pkl"
)
OUT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "evaluation" / "factor_pool_scan"
MODEL_DIR = PROJECT_ROOT / "data_cache" / "temp" / "v3" / "models" / "composite_22"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_composite_data():
    """从研究流水线加载 22 因子数据"""
    data = pickle.load(open(COMPOSITE_DATA, "rb"))
    zscore_panels = data["zscore_panels"]  # {name: date×symbol DataFrame}
    selected = data["selected"]  # [factor names]
    rets = data["rets"]  # date×symbol forward returns
    weights = data["weights"]
    return zscore_panels, selected, rets, weights


def build_training_data(zscore_panels, selected, rets):
    """拼成 v3 格式: (date, symbol, factor1, ..., factor22, future_return_1d)"""
    tick = datetime.now()
    factor_names = sorted(selected)
    dates = sorted(rets.index)
    symbols = list(rets.columns)

    records = []
    for date in dates:
        if date not in zscore_panels[factor_names[0]].index:
            continue
        r = rets.loc[date] if date in rets.index else None
        for sym in symbols:
            if r is None or pd.isna(r.get(sym)):
                continue
            row = {"trade_date": date, "instrument": sym}
            for fn in factor_names:
                val = (
                    zscore_panels[fn].loc[date, sym]
                    if date in zscore_panels[fn].index
                    and sym in zscore_panels[fn].columns
                    else np.nan
                )
                row[fn] = val
            row["future_return_1d"] = r[sym]
            records.append(row)

    df = pd.DataFrame(records)
    logger.info(
        f"Built training data: {len(df)} rows, {df['trade_date'].nunique()} dates, {df['instrument'].nunique()} stocks ({datetime.now() - tick})"
    )
    return df


def compute_linear_baseline(df, factor_names, label_col):
    """计算线性组合的 IC_IR 作为对比基准"""
    from scipy.stats import spearmanr

    # EW: equal weight
    ic_values = []
    for date, group in df.groupby("trade_date"):
        ew_score = group[factor_names].mean(axis=1)
        ic, _ = spearmanr(ew_score, group[label_col])
        ic_values.append(ic)
    ew_ic = np.mean(ic_values)
    ew_ic_ir = ew_ic / (np.std(ic_values, ddof=1) + 1e-10)
    ew_pos = np.mean([ic > 0 for ic in ic_values])

    return {
        "ic_mean": round(ew_ic, 4),
        "ic_ir": round(ew_ic_ir, 4),
        "ic_pos": round(ew_pos, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="v3 ML Composite 22 Training")
    parser.add_argument(
        "--model-type",
        default="linear",
        choices=["linear", "gbm", "lightgbm"],
        help="Model type (linear/ridge, gbm/GradientBoosting, or lightgbm)",
    )
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument(
        "--train-end",
        type=str,
        default="2026-01-31",
        help="End of training period (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--test-end",
        type=str,
        default="2026-04-30",
        help="End of test period (YYYY-MM-DD)",
    )
    args = parser.parse_args()

    # 1. Load data
    logger.info("Loading composite data...")
    zscore_panels, selected, rets, weights = load_composite_data()
    factor_names = sorted(selected)

    # 2. Build training DataFrame
    df = build_training_data(zscore_panels, selected, rets)
    all_dates = sorted(df["trade_date"].unique())

    # 3. Split
    train_dates = [d for d in all_dates if d <= args.train_end]
    test_dates = [d for d in all_dates if args.train_end < d <= args.test_end]

    train_df = df[df["trade_date"].isin(train_dates)].copy()
    test_df = df[df["trade_date"].isin(test_dates)].copy()

    logger.info(
        f"Train: {train_dates[0]}~{train_dates[-1]} ({len(train_dates)}d, {len(train_df)} samples)"
    )
    logger.info(
        f"Test:  {test_dates[0]}~{test_dates[-1]} ({len(test_dates)}d, {len(test_df)} samples)"
    )

    # 4. Build label: rank-standardize future_return_1d
    def rank_standardize(series):
        return series.rank(pct=True) - 0.5

    train_df["label_1d"] = train_df.groupby("trade_date")["future_return_1d"].transform(
        rank_standardize
    )
    test_df["label_1d"] = test_df.groupby("trade_date")["future_return_1d"].transform(
        rank_standardize
    )

    # 5. Preprocess features via v3 preprocessing
    logger.info("Preprocessing features (rank-standardize)...")
    train_preproc, schema = preprocess_for_training(train_df, factor_names)
    test_preproc = preprocess_for_training(
        test_df, factor_names, neg_factors=schema.neg_factors
    )[0]

    # Merge label back (preprocessing drops non-feature columns)
    train_preproc = train_preproc.merge(
        train_df[["trade_date", "instrument", "label_1d"]],
        on=["trade_date", "instrument"],
    )
    test_preproc = test_preproc.merge(
        test_df[["trade_date", "instrument", "label_1d"]],
        on=["trade_date", "instrument"],
    )

    # The preprocessed columns get _preprocessed suffix
    feature_cols_pp = [f"{f}_preprocessed" for f in factor_names]

    # 6. Train via v3 model_training
    model_type_map = {"linear": "linear", "gbm": "gbm", "lightgbm": "lightgbm"}
    config = TrainingConfig(
        model_type=model_type_map[args.model_type],
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth if args.model_type != "linear" else 6,
        n_splits=5,
        feature_cols=feature_cols_pp,
        label_col="label_1d",
    )

    logger.info(
        f"Training {args.model_type.upper()} with {len(factor_names)} features..."
    )
    result = train_model(
        train_preproc,
        feature_cols_pp,
        "label_1d",
        config,
        save_path=str(MODEL_DIR / f"model_{args.model_type}_{args.train_end}.pkl"),
    )

    # 7. Evaluate on test set
    logger.info("Evaluating on test set...")
    test_valid = test_preproc[feature_cols_pp + ["label_1d", "trade_date"]].dropna()
    model = result.model
    y_pred = model.predict(test_valid[feature_cols_pp].values)

    ic_values = []
    for date in test_valid["trade_date"].unique():
        mask = test_valid["trade_date"] == date
        yt = test_valid.loc[mask, "label_1d"].values
        yp_vals = y_pred[mask.values]
        if len(yt) > 10:
            from scipy.stats import spearmanr

            ic, _ = spearmanr(yt, yp_vals)
            ic_values.append(ic)

    test_ic_mean = float(np.mean(ic_values)) if ic_values else 0
    test_ic_std = float(np.std(ic_values, ddof=1)) if len(ic_values) > 1 else 0
    test_ic_ir = test_ic_mean / (test_ic_std + 1e-10)
    test_ic_pos = float(np.mean([ic > 0 for ic in ic_values])) if ic_values else 0

    # 8. Linear baseline
    baseline = compute_linear_baseline(test_df, factor_names, "label_1d")

    # 9. Print results
    print(f"\n{'=' * 70}")
    print(f"RESULTS — {args.model_type.upper()} on {len(test_dates)} test days")
    print(f"{'=' * 70}")
    print(f"{'Method':<30} {'IC_mean':>8} {'IC_IR':>8} {'IC_pos':>8}")
    print(f"{'-' * 60}")
    print(
        f"{f'v3 {args.model_type.upper()} (22 factors)':<30} {test_ic_mean:>8.4f} {test_ic_ir:>8.4f} {test_ic_pos:>7.1%}"
    )
    print(
        f"{'EW Linear (22 factors)':<30} {baseline['ic_mean']:>8.4f} {baseline['ic_ir']:>8.4f} {baseline['ic_pos']:>7.1%}"
    )

    # CV summary
    cv = result.cv_metrics
    if cv:
        cv_ics = [m["ic"] for m in cv]
        print(
            f"{'5-fold CV (avg)':<30} {np.mean(cv_ics):>8.4f} {np.mean(cv_ics) / np.std(cv_ics):>8.4f} {'':>8}"
        )

    print("\nFeature importance (top 10):")
    imp = sorted(result.feature_importance.items(), key=lambda x: -x[1])[:10]
    for name, val in imp:
        print(f"  {name.replace('_preprocessed', ''):20s} {val:.4f}")

    # 10. Save test results
    summary = {
        "model_type": args.model_type,
        "train_range": f"{train_dates[0]}~{train_dates[-1]}",
        "test_range": f"{test_dates[0]}~{test_dates[-1]}",
        "n_features": len(factor_names),
        "test_ic_mean": test_ic_mean,
        "test_ic_ir": test_ic_ir,
        "test_ic_pos_ratio": test_ic_pos,
        "linear_ew_ic_mean": baseline["ic_mean"],
        "linear_ew_ic_ir": baseline["ic_ir"],
        "cv_metrics": cv,
        "feature_importance": dict(
            sorted(result.feature_importance.items(), key=lambda x: -x[1])[:22]
        ),
    }
    json_path = OUT_DIR / f"ml_v3_{args.model_type}_results.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(str(json_path), "w"), indent=2, default=str)
    logger.info(f"Saved results to {json_path}")

    print(f"\nDone. Model: {result.model_path}")
    return summary


if __name__ == "__main__":
    main()
