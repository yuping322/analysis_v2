"""
仅运行 LightGBM 实验（Ridge 已完成）
"""
import sys
sys.argv = ["tmp_experiment_compare.py", "--lightgbm-only"]

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.ml.v3.common.factor_config import get_all_factors
from analysis_v2.ml.v3.train import load_panel, preprocess
from analysis_v2.core.config import ML_DATA_DIR, ML_MODELS_DIR

FACTORS_DIR = ML_DATA_DIR / "factors"
MODEL_DIR = ML_MODELS_DIR / "v3"

LIGHTGBM_EXPS = [
    ("2_LightGBM", "gbm", "2025-01-01", "2026-04-29", 0, "LightGBM 全周期"),
    ("5_LightGBM_ShortWin", "gbm", "2025-11-01", "2026-04-29", 0, "LightGBM 缩短窗口(6个月)"),
    ("6_LightGBM_Weighted", "gbm", "2025-01-01", "2026-04-29", 60, "LightGBM 近期加权(半衰期60天)"),
]


def load_single_day_factors(date_str: str) -> pd.DataFrame:
    return pd.read_csv(FACTORS_DIR / "2026" / f"factors_{date_str}.csv", low_memory=False)


def preprocess_single_day(df: pd.DataFrame, factor_cols: list[str]) -> pd.DataFrame:
    mask = (
        (df["is_suspended"].fillna(0) == 0)
        & (df["is_st"].fillna(0) == 0)
        & (df["is_limit"].fillna(0) == 0)
    )
    filt = df[mask].copy()
    for col in factor_cols:
        if col in filt.columns:
            s = filt[col].fillna(filt[col].median())
            filt[col] = s.rank(pct=True) - 0.5
    return filt


def spearman_ic(pred, actual):
    from scipy.stats import spearmanr
    r, _ = spearmanr(pred, actual)
    return r


def compute_decile_spread(df, score_col="score", ret_col="future_return_1d"):
    df = df.copy()
    df["decile"] = pd.qcut(df[score_col], 10, labels=False, duplicates="drop")
    decile_ret = df.groupby("decile")[ret_col].mean()
    if len(decile_ret) >= 2:
        return decile_ret.iloc[-1] - decile_ret.iloc[0]
    return 0.0


def train_model(name, model_type, train_start, train_end, half_life_days=0):
    print(f"\n>>> LightGBM: {name} ({train_start} ~ {train_end})")
    t0 = time.time()

    all_factors = get_all_factors()
    panel = load_panel(train_start, train_end, all_factors, factors_dir=str(FACTORS_DIR))
    df = preprocess(panel, all_factors, horizon=1)
    available_factors = [c for c in all_factors if c in df.columns]

    X = df[available_factors].fillna(0).values
    y = df["label"].values

    sample_weight = None
    if half_life_days > 0:
        days_diff = (df["trade_date"].max() - df["trade_date"]).dt.days.values
        sample_weight = np.exp(-np.log(2) * days_diff / half_life_days)

    import lightgbm as lgb
    model = lgb.LGBMRegressor(
        n_estimators=100, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.6, num_leaves=31,
        min_child_samples=50, random_state=42, verbosity=-1,
    )
    t1 = time.time()
    if sample_weight is not None:
        model.fit(X, y, sample_weight=sample_weight)
    else:
        model.fit(X, y)
    train_time = time.time() - t1
    print(f"  训练: {train_time:.1f}s  样本: {len(X):,}  因子: {len(available_factors)}")

    return {
        "name": name,
        "model_type": model_type,
        "model": model,
        "factor_cols": available_factors,
        "train_start": train_start,
        "train_end": train_end,
        "half_life_days": half_life_days,
        "n_samples": len(X),
        "n_factors": len(available_factors),
        "train_time": train_time,
    }


def validate_model(model_info, validate_date="20260506"):
    df = load_single_day_factors(validate_date)
    filt = preprocess_single_day(df, model_info["factor_cols"])
    X = filt[model_info["factor_cols"]].fillna(0).values
    filt["score"] = model_info["model"].predict(X)
    valid = filt[filt["future_return_1d"].notna()].copy()

    result = {"n_valid": len(valid)}
    if len(valid) >= 20:
        result["ic"] = spearman_ic(valid["score"], valid["future_return_1d"])
        result["spread"] = compute_decile_spread(valid)
    else:
        result["ic"] = np.nan
        result["spread"] = np.nan
    return result


results = []
for name, model_type, train_start, train_end, half_life, note in LIGHTGBM_EXPS:
    try:
        info = train_model(name, model_type, train_start, train_end, half_life)
        val = validate_model(info)
        info.update(val)

        # Save
        model_path = MODEL_DIR / f"exp_{name}.pkl"
        pickle.dump({
            "model": info["model"],
            "model_type": info["model_type"],
            "factor_cols": info["factor_cols"],
            "train_start": info["train_start"],
            "train_end": info["train_end"],
            "half_life_days": info["half_life_days"],
        }, open(model_path, "wb"))
        print(f"  验证 IC={val.get('ic', 'N/A'):+.4f}  收益差={val.get('spread', 0)*100:+.2f}%")
        print(f"  模型已保存: {model_path}")
        results.append(info)
    except Exception as e:
        import traceback
        print(f"  失败: {e}")
        traceback.print_exc()

# Print summary
print("\n" + "=" * 100)
print("LightGBM 实验结果")
print("=" * 100)
print(f"{'实验':<28} {'样本数':>10} {'因子数':>6} {'IC':>10} {'收益差':>10} {'耗时':>8}")
print("-" * 100)
for r in results:
    ic = f"{r.get('ic', 0):+.4f}" if not np.isnan(r.get('ic', np.nan)) else "N/A"
    sp = f"{r.get('spread', 0)*100:+.2f}%" if not np.isnan(r.get('spread', np.nan)) else "N/A"
    print(f"{r['name']:<28} {r['n_samples']:>10,} {r['n_factors']:>6} {ic:>10} {sp:>10} {r['train_time']:>7.1f}s")
print("-" * 100)
print()

# All results together
print("\n全部实验结果汇总：")
print(f"{'实验':<28} {'IC':>10} {'收益差':>10}")
print("-" * 50)
for r in [
    ("Ridge(→03-31)旧基线", -0.1780, -2.27),
    ("Ridge_Baseline(→04-29)", -0.1641, -2.21),
    ("Ridge_ShortWin", -0.1311, -0.92),
    ("Ridge_Weighted", -0.1026, -0.69),
] + [(r['name'], r.get('ic', 0), r.get('spread', 0)*100) for r in results]:
    print(f"{r[0]:<28} {r[1]:+10.4f} {r[2]:+10.2f}%")
