#!/usr/bin/env python3
"""
Regime Prediction Experiment

核心假设：能否预测下一刻的 regime，并用预测结果改善因子策略的择时？

实验设计：
  A. 训练 Regime 预测模型（LightGBM）
  B. 回测对比：Reactive vs Predictive 择时
  C. 统计预测准确率、策略提升

输出:
  data_cache/temp/research/regime_prediction_<timestamp>/
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("regime_pred")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data_cache" / "temp" / "research" / "phase0_q3"
OUTPUT_BASE = PROJECT_ROOT / "data_cache" / "temp" / "research"

BASIC_FILE = DATA_DIR / "csi300_regime_data.csv"
ENRICHED_FILE = DATA_DIR / "csi300_with_transitions.csv"

RISK_FREE = 0.02
REGIME_ORDER = ["QUIET", "HIGH_VOL", "TRENDING_UP", "TRENDING_DOWN"]


def _run_id() -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = os.urandom(3).hex()
    return f"regime_prediction_{ts}_{suffix}"


def load_and_merge() -> pd.DataFrame:
    """Load basic + enriched regime data and merge into one DataFrame."""
    basic = pd.read_csv(BASIC_FILE)
    enriched = pd.read_csv(ENRICHED_FILE)

    # Enriched has extra features but no next_regime
    extra_cols = [
        c
        for c in enriched.columns
        if c not in basic.columns and c not in ["date", "regime", "close", "return"]
    ]
    extra = enriched[["date", *extra_cols]].copy()

    df = basic.merge(extra, on="date", how="left")
    df["date"] = pd.to_datetime(df["date"])

    # Encode regimes
    regime_map = {r: i for i, r in enumerate(REGIME_ORDER)}
    df["target"] = df["next_regime"].map(regime_map)
    df["current_regime_id"] = df["regime"].map(regime_map)

    logger.info(
        f"Loaded {len(df)} days, {df['regime'].nunique()} regimes, features={len(extra_cols) + 5}"
    )
    return df


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Prepare feature set and drop NaN rows."""
    feature_cols = [
        "ret_5d",
        "ret_10d",
        "ret_20d",
        "ret_60d",
        "vol_5d",
        "vol_10d",
        "vol_20d",
        "vol_60d",
        "skew_20d",
        "kurt_20d",
        "atr_ratio",
        "price_position",
    ]
    available = [c for c in feature_cols if c in df.columns]
    logger.info(f"Using {len(available)} features: {available}")

    before = len(df)
    df = df.dropna(subset=[*available, "target"])
    df = df.sort_values("date").reset_index(drop=True)
    after = len(df)
    logger.info(f"Dropped {before - after} NaN rows -> {after} valid rows")
    return df, available


def walk_forward_evaluate(
    df: pd.DataFrame,
    features: list[str],
    n_initial: int = 500,
    step: int = 20,
) -> dict[str, Any]:
    """Walk-forward regime prediction with expanding window."""
    n = len(df)
    all_true = []
    all_pred = []
    all_current = []
    all_dates = []

    for end in range(n_initial, n, step):
        train = df.iloc[:end]
        test = df.iloc[end : end + step]
        if len(test) == 0:
            break

        X_train = train[features].values
        y_train = train["target"].values
        X_test = test[features].values

        if np.isnan(X_train).any() or np.isnan(X_test).any():
            logger.warning(f"NaN in features at end={end}, skipping")
            continue

        # Standardize
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        model = lgb.LGBMClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.03,
            num_leaves=24,
            class_weight="balanced",
            min_child_samples=10,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=42,
            verbosity=-1,
        )
        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_test_s)

        all_true.extend(test["target"].tolist())
        all_pred.extend(y_pred.tolist())
        all_current.extend(test["current_regime_id"].tolist())
        all_dates.extend(test["date"].tolist())

        if (end - n_initial) % 100 == 0:
            logger.info(f"  Walk: {end}/{n} done")

    # Metrics
    y_true = np.array(all_true)
    y_pred_arr = np.array(all_pred)
    current_arr = np.array(all_current)

    overall_acc = accuracy_score(y_true, y_pred_arr)
    overall_f1 = f1_score(y_true, y_pred_arr, average="weighted")
    persistence_acc = accuracy_score(y_true, current_arr)
    macro_f1 = f1_score(y_true, y_pred_arr, average="macro")

    # Per regime
    per_regime = {}
    for i, name in enumerate(REGIME_ORDER):
        mask = y_true == i
        if mask.sum() > 0:
            acc = (y_pred_arr[mask] == i).mean()
            prec = ((y_pred_arr == i) & (y_true == i)).sum() / max(
                (y_pred_arr == i).sum(), 1
            )
            rec = (y_pred_arr[mask] == i).mean()
            f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0
            per_regime[name] = {
                "accuracy": float(acc),
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "n_true": int(mask.sum()),
            }

    # Transition accuracy
    transition_mask = y_true != current_arr
    trans_acc = (
        accuracy_score(y_true[transition_mask], y_pred_arr[transition_mask])
        if transition_mask.sum() > 0
        else 0.0
    )
    trans_n = int(transition_mask.sum())

    # Conditional (given current regime)
    conditional = {}
    for i, name in enumerate(REGIME_ORDER):
        mask = current_arr == i
        if mask.sum() > 0:
            cond_acc = accuracy_score(y_true[mask], y_pred_arr[mask])
            conditional[name] = {
                "accuracy": float(cond_acc),
                "n_samples": int(mask.sum()),
            }

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred_arr).tolist()

    # Feature importance
    importances = None

    return {
        "overall_accuracy": float(overall_acc),
        "overall_f1": float(overall_f1),
        "macro_f1": float(macro_f1),
        "persistence_accuracy": float(persistence_acc),
        "accuracy_over_persistence": float(overall_acc - persistence_acc),
        "transition_accuracy": float(trans_acc),
        "transition_n": trans_n,
        "n_predictions": len(y_true),
        "per_regime": per_regime,
        "confusion_matrix": cm,
        "conditional_prediction": conditional,
    }


def regime_timing(
    df: pd.DataFrame,
    features: list[str],
    n_initial: int = 500,
    transaction_cost: float = 0.0003,
) -> dict[str, Any]:
    """Daily timing backtest: Reactive vs Predictive.

    Position map:
      TRENDING_UP → 1.0 (full long)
      TRENDING_DOWN → 0.0 (cash)
      QUIET → 0.5 (half)
      HIGH_VOL → 0.5 (half)
    """
    n = len(df)
    reactive_positions = []
    predictive_positions = []
    returns_list = []
    dates_list = []

    def pos(regime_id):
        if regime_id == 2:
            return 1.0
        if regime_id == 3:
            return 0.0
        return 0.5

    scaler = StandardScaler()
    train_buffer = []

    for end in range(n_initial, n):
        train = df.iloc[:end]
        today = df.iloc[end]
        today_feat = today[features].values.reshape(1, -1)

        if np.isnan(today_feat).any():
            continue
        today_ret = today.get("return", 0)
        if np.isnan(today_ret):
            continue

        # Train model on expanding window
        X_train = train[features].values
        y_train = train["target"].values

        if np.isnan(X_train).any():
            continue

        X_train_s = scaler.fit_transform(X_train)
        X_today_s = scaler.transform(today_feat)

        model = lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.03,
            num_leaves=24,
            class_weight="balanced",
            min_child_samples=10,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=42,
            verbosity=-1,
        )
        model.fit(X_train_s, y_train)
        pred_regime = int(model.predict(X_today_s)[0])

        reactive_pos = pos(today["current_regime_id"])
        predictive_pos = pos(pred_regime)

        # Apply positions with transaction cost on position change
        if len(reactive_positions) > 0:
            tc_reactive = abs(reactive_pos - reactive_positions[-1]) * transaction_cost
            tc_predictive = (
                abs(predictive_pos - predictive_positions[-1]) * transaction_cost
            )
        else:
            tc_reactive = 0.0
            tc_predictive = 0.0

        reactive_ret = today_ret * reactive_pos - tc_reactive
        predictive_ret = today_ret * predictive_pos - tc_predictive

        reactive_positions.append(reactive_pos)
        predictive_positions.append(predictive_pos)
        returns_list.append(
            {
                "date": today["date"],
                "reactive": reactive_ret,
                "predictive": predictive_ret,
                "bh": today_ret,
            }
        )
        dates_list.append(today["date"])

        if (end - n_initial) % 250 == 0:
            logger.info(f"  Timing: {end - n_initial}/{n - n_initial} days done")

    # Compute metrics
    df_ret = pd.DataFrame(returns_list)
    results = {}
    for col in ["reactive", "predictive", "bh"]:
        arr = df_ret[col].values
        n_d = len(arr)
        total = float(np.prod(1 + arr) - 1)
        ann_r = float((1 + total) ** (252 / n_d) - 1) if n_d > 0 else 0.0
        ann_v = float(np.std(arr) * np.sqrt(252))
        sh = (ann_r - RISK_FREE) / ann_v if ann_v > 0 else 0.0
        eq = np.cumprod(1 + arr)
        dd = np.maximum.accumulate(eq) - eq
        mdd = float(np.min(dd)) if len(dd) > 0 else 0.0
        wr = float(np.mean(arr > 0))
        results[f"{col}_sharpe"] = sh
        results[f"{col}_ann_ret"] = ann_r
        results[f"{col}_ann_vol"] = ann_v
        results[f"{col}_max_dd"] = mdd
        results[f"{col}_win_rate"] = wr
        results[f"{col}_total_ret"] = total
        results[f"{col}_n_days"] = n_d

    return results


def run():
    run_id = _run_id()
    output_dir = OUTPUT_BASE / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Run ID: {run_id}")
    logger.info(f"Output: {output_dir}")

    # 1. Load & merge data
    df = load_and_merge()
    df, features = prepare_features(df)

    # 2. Walk-forward prediction evaluation
    logger.info("Step 1/2: Walk-forward prediction evaluation...")
    eval_res = walk_forward_evaluate(df, features, n_initial=500, step=20)

    # 3. Timing backtest
    logger.info("Step 2/2: Regime timing backtest...")
    timing_res = regime_timing(df, features, n_initial=500)

    # 4. Compile
    compiled = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "prediction": eval_res,
        "timing": timing_res,
        "config": {
            "n_initial": 500,
            "model": "LGBMClassifier(n_estimators=200-300, max_depth=5-6)",
            "features": features,
        },
    }

    # Save result.json
    result_path = output_dir / "result.json"
    with open(result_path, "w") as f:
        json.dump(compiled, f, default=str, indent=2)
    logger.info("Saved result.json")

    # Save predictions
    # 5. Report
    p = eval_res
    t = timing_res
    imp_p = p["accuracy_over_persistence"]
    sharpe_improvement = t["predictive_sharpe"] - t["reactive_sharpe"]

    report = f"""# Regime Prediction Experiment

> Run: {run_id} | {datetime.now().strftime("%Y-%m-%d %H:%M")}
> Data: {df["date"].min().date()} → {df["date"].max().date()} ({len(df)} days)

## 1. Regime Prediction Accuracy

| Metric | Value |
|--------|-------|
| Walk-forward Accuracy | {p["overall_accuracy"]:.4f} |
| Persistence Baseline | {p["persistence_accuracy"]:.4f} |
| Improvement | {imp_p:+.4f} |
| F1 (weighted) | {p["overall_f1"]:.4f} |
| Transition Accuracy | {p["transition_accuracy"]:.4f} |
| Transition N | {p["transition_n"]} |
| N Predictions | {p["n_predictions"]} |

### Per-Regime Performance
| Regime | Accuracy | Precision | Recall | F1 | N True |
|--------|---------|----------|-------|----|--------|
"""
    for name, m in p.get("per_regime", {}).items():
        report += f"| {name} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['n_true']} |\n"

    report += """
### Conditional Prediction (given current regime)
| Current Regime | Accuracy | N |
|---------------|---------|---|
"""
    for name, m in p.get("conditional_prediction", {}).items():
        report += f"| {name} | {m['accuracy']:.4f} | {m['n_samples']} |\n"

    report += f"""
## 2. Timing Strategy Comparison

| Metric | Reactive | Predictive | Buy-Hold |
|--------|----------|------------|----------|
| Sharpe | {t["reactive_sharpe"]:.4f} | {t["predictive_sharpe"]:.4f} | {t["bh_sharpe"]:.4f} |
| Ann Return | {t["reactive_ann_ret"] * 100:.2f}% | {t["predictive_ann_ret"] * 100:.2f}% | {t["bh_ann_ret"] * 100:.2f}% |
| Ann Vol | {t["reactive_ann_vol"] * 100:.2f}% | {t["predictive_ann_vol"] * 100:.2f}% | {t["bh_ann_vol"] * 100:.2f}% |
| Max DD | {t["reactive_max_dd"] * 100:.2f}% | {t["predictive_max_dd"] * 100:.2f}% | {t["bh_max_dd"] * 100:.2f}% |
| Win Rate | {t["reactive_win_rate"] * 100:.1f}% | {t["predictive_win_rate"] * 100:.1f}% | {t["bh_win_rate"] * 100:.1f}% |
| N Days | {t["reactive_n_days"]} | {t["predictive_n_days"]} | {t["bh_n_days"]} |

## 3. Key Findings

### Prediction
- Model {"beats" if imp_p > 0 else "trails"} persistence by {abs(imp_p) * 100:.2f}%
- Most predictable regime: {max(p.get("per_regime", {}).items(), key=lambda x: x[1]["accuracy"])[0] if p.get("per_regime") else "N/A"}
- Least predictable regime: {min(p.get("per_regime", {}).items(), key=lambda x: x[1]["accuracy"])[0] if p.get("per_regime") else "N/A"}
- Transition detection ({p["transition_n"]} days): {p["transition_accuracy"]:.2f} accuracy

### Timing
- Sharpe: Predictive {t["predictive_sharpe"]:.3f} vs Reactive {t["reactive_sharpe"]:.3f} ({sharpe_improvement:+.3f})
- {"Predictive timing wins" if sharpe_improvement > 0 else "Reactive timing still better"}

## 4. Confusion Matrix
```
{p["n_predictions"]} predictions
"""
    # Build confusion matrix text
    cm = p.get("confusion_matrix", [])
    if cm:
        labels = [r[:8] for r in REGIME_ORDER]
        header = "      " + " ".join(f"{l:>8}" for l in labels)
        report += header + "\n"
        for _i, (name, row) in enumerate(zip(REGIME_ORDER, cm, strict=False)):
            report += f"{name[:8]:>6} " + " ".join(f"{v:>8}" for v in row) + "\n"

    report += "```\n"

    report_path = output_dir / "report.md"
    with open(report_path, "w") as f:
        f.write(report)
    logger.info("Saved report.md")

    # Final stdout
    print("\n" + "=" * 65)
    print(" REGIME PREDICTION EXPERIMENT - RESULTS")
    print("=" * 65)
    print(f"  Accuracy:       {p['overall_accuracy']:.4f}")
    print(f"  Persistence:    {p['persistence_accuracy']:.4f}")
    print(f"  Improvement:    {imp_p:+.4f}")
    print(f"  Transition Acc: {p['transition_accuracy']:.4f}")
    print(f"  F1 (weighted):  {p['overall_f1']:.4f}")
    print("  ─────────────────────────────────────")
    print(f"  Reactive Sharpe:  {t['reactive_sharpe']:.4f}")
    print(f"  Predictive Sharpe: {t['predictive_sharpe']:.4f}")
    print(f"  Buy-Hold Sharpe:  {t['bh_sharpe']:.4f}")
    print(f"  Sharpe Delta:     {sharpe_improvement:+.4f}")
    print("  ─────────────────────────────────────")
    print(f"  Output: {output_dir}")
    print("=" * 65)


if __name__ == "__main__":
    run()
