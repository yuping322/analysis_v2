"""
模型实验对比：LightGBM、缩短窗口、近期加权 vs Ridge 基线

统一训练到 2026-04-29，统一 OOS 验证在 2026-05-06→05-07。

用法：
    python3 tmp_experiment_compare.py
    python3 tmp_experiment_compare.py --no-lightgbm   # 跳过慢的 LightGBM
"""
from __future__ import annotations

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

EXPERIMENTS = [
    # (name, model_type, train_start, train_end, half_life_days, note)
    ("1_Ridge_Baseline", "ridge", "2025-01-01", "2026-04-29", 0, "基线：Ridge 全周期"),
    ("2_LightGBM", "gbm", "2025-01-01", "2026-04-29", 0, "LightGBM 全周期"),
    ("3_Ridge_ShortWin", "ridge", "2025-11-01", "2026-04-29", 0, "Ridge 缩短窗口(6个月)"),
    ("4_Ridge_Weighted", "ridge", "2025-01-01", "2026-04-29", 60, "Ridge 近期加权(半衰期60天)"),
    ("5_LightGBM_ShortWin", "gbm", "2025-11-01", "2026-04-29", 0, "LightGBM 缩短窗口(6个月)"),
    ("6_LightGBM_Weighted", "gbm", "2025-01-01", "2026-04-29", 60, "LightGBM 近期加权(半衰期60天)"),
]


def load_single_day_factors(date_str: str) -> pd.DataFrame:
    """加载单日因子CSV。"""
    return pd.read_csv(FACTORS_DIR / "2026" / f"factors_{date_str}.csv", low_memory=False)


def preprocess_single_day(df: pd.DataFrame, factor_cols: list[str]) -> pd.DataFrame:
    """单日截面 rank 标准化 + 过滤不可交易。"""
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


def spearman_ic(pred: np.ndarray, actual: np.ndarray) -> float:
    """计算 Spearman 秩相关系数。"""
    from scipy.stats import spearmanr
    r, _ = spearmanr(pred, actual)
    return r


def compute_decile_spread(df: pd.DataFrame, score_col: str = "score",
                          ret_col: str = "future_return_1d") -> float:
    """Top minus Bottom 十分位收益差。"""
    df = df.copy()
    df["decile"] = pd.qcut(df[score_col], 10, labels=False, duplicates="drop")
    decile_ret = df.groupby("decile")[ret_col].mean()
    if len(decile_ret) >= 2:
        return decile_ret.iloc[-1] - decile_ret.iloc[0]
    return 0.0


def train_model(
    name: str,
    model_type: str,
    train_start: str,
    train_end: str,
    half_life_days: int = 0,
    lightgbm_n_estimators: int = 100,
) -> dict:
    """训练一个模型，返回模型和数据。"""
    print(f"\n{'='*60}")
    print(f"训练: {name}")
    print(f"  区间: {train_start} ~ {train_end}")
    print(f"  模型: {'LightGBM' if model_type == 'gbm' else 'Ridge'}")
    print(f"  加权: {'指数衰减(半衰期{}天)'.format(half_life_days) if half_life_days > 0 else '均匀'}")
    print(f"{'='*60}")

    t0 = time.time()

    # 1. 加载因子列表
    all_factors = get_all_factors()

    # 2. 加载面板
    panel = load_panel(train_start, train_end, all_factors, factors_dir=str(FACTORS_DIR))

    # 3. 预处理
    df = preprocess(panel, all_factors, horizon=1)
    available_factors = [c for c in all_factors if c in df.columns]
    elapsed_data = time.time() - t0
    print(f"  数据加载+预处理: {elapsed_data:.1f}s  样本: {len(df):,}  因子: {len(available_factors)}")

    # 4. 构建特征/标签
    X = df[available_factors].fillna(0).values
    y = df["label"].values

    # 5. 样本权重
    sample_weight = None
    if half_life_days > 0:
        days_diff = (df["trade_date"].max() - df["trade_date"]).dt.days.values
        sample_weight = np.exp(-np.log(2) * days_diff / half_life_days)
        print(f"  权重范围: [{sample_weight.min():.4f}, {sample_weight.max():.4f}]"
              f"  半衰期: {half_life_days}天")

    # 6. 训练模型
    t1 = time.time()
    if model_type == "ridge":
        from sklearn.linear_model import Ridge
        model = Ridge(alpha=1.0)
        if sample_weight is not None:
            model.fit(X, y, sample_weight=sample_weight)
        else:
            model.fit(X, y)
    else:
        import lightgbm as lgb
        model = lgb.LGBMRegressor(
            n_estimators=lightgbm_n_estimators,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.6,
            num_leaves=31,
            min_child_samples=50,
            random_state=42,
            verbosity=-1,
        )
        if sample_weight is not None:
            model.fit(X, y, sample_weight=sample_weight)
        else:
            model.fit(X, y)

    elapsed_train = time.time() - t1
    print(f"  训练耗时: {elapsed_train:.1f}s")

    elapsed_total = time.time() - t0
    print(f"  总耗时: {elapsed_total:.1f}s")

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
        "train_time": elapsed_train,
    }


def validate_model(
    model_info: dict,
    validate_date: str = "20260506",
) -> dict:
    """验证模型在指定日期的 OOS 表现。"""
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


def save_model(model_info: dict):
    """保存模型到标准目录。"""
    suffix = model_info["name"]
    model_path = MODEL_DIR / f"exp_{suffix}.pkl"

    save_obj = {
        "model": model_info["model"],
        "model_type": model_info["model_type"],
        "label_horizon": 1,
        "factor_cols": model_info["factor_cols"],
        "neg_factors": [],
        "train_start": model_info["train_start"],
        "train_end": model_info["train_end"],
        "half_life_days": model_info["half_life_days"],
        "n_samples": model_info["n_samples"],
    }
    with open(model_path, "wb") as f:
        pickle.dump(save_obj, f)
    print(f"  模型已保存: {model_path}")


def print_results_table(all_results: list[dict]):
    """打印对比表格。"""
    print("\n" + "=" * 120)
    print("模型实验对比结果")
    print(f"统一训练截止: 2026-04-29  |  统一 OOS 验证: 2026-05-06 → 05-07")
    print("=" * 120)

    print(f"\n{'实验':<25} {'模型':<12} {'窗口':<14} {'加权':<12}"
          f" {'样本数':>8} {'因子数':>6} {'Spearman IC':>12} {'收益差':>8} {'耗时':>8}")
    print("-" * 120)

    for r in all_results:
        ic_str = f"{r['ic']:+.4f}" if not np.isnan(r.get("ic", np.nan)) else "N/A"
        spread_str = f"{r['spread']*100:+.2f}%" if not np.isnan(r.get("spread", np.nan)) else "N/A"
        weight_str = f"decay(d={r['half_life_days']})" if r["half_life_days"] > 0 else "uniform"

        window = f"{r['train_start']} ~ {r['train_end']}"

        print(f"{r['name']:<25} {r['model_type']:<12} {window:<14} {weight_str:<12}"
              f" {r['n_samples']:>8,} {r['n_factors']:>6} {ic_str:>12} {spread_str:>8}"
              f" {r['train_time']:>7.1f}s")

    print("-" * 120)

    # Find best model by IC
    valid_results = [r for r in all_results if not np.isnan(r.get("ic", np.nan))]
    if valid_results:
        best = max(valid_results, key=lambda r: r["ic"])
        prev_best_known = -0.117  # Ridge retrained to 05-07
        print(f"\n最佳: {best['name']} (IC={best['ic']:+.4f}, 收益差={best['spread']*100:+.2f}%)")
        print(f"此前 Ridge(→05-07) IC={prev_best_known:+.4f}")
        print(f"提升幅度: {best['ic'] - prev_best_known:+.4f}")
    print()


def main():
    parser = argparse.ArgumentParser(description="模型实验对比")
    parser.add_argument("--no-lightgbm", action="store_true", help="跳过慢的 LightGBM")
    parser.add_argument("--validate-date", default="20260506", help="验证日期")
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    experiments = EXPERIMENTS
    if args.no_lightgbm:
        experiments = [e for e in experiments if "LightGBM" not in e[0]]

    all_results = []

    for name, model_type, train_start, train_end, half_life, note in experiments:
        print(f"\n>>> {note}")

        try:
            model_info = train_model(name, model_type, train_start, train_end, half_life)
            val_result = validate_model(model_info, args.validate_date)
            model_info.update(val_result)

            all_results.append(model_info)
            save_model(model_info)

            print(f"  验证 IC = {model_info.get('ic', 'N/A'):+.4f}"
                  f"  收益差 = {model_info.get('spread', 0)*100:+.2f}%")

        except Exception as e:
            import traceback
            print(f"  失败: {e}")
            traceback.print_exc()

    # 打印对比
    print_results_table(all_results)

    # 对比说明
    print("说明：")
    print("  1. 所有模型训练至 2026-04-29，05-06→05-07 为统一 OOS 验证")
    print("  2. Ridge(→03-31) 此前测得 IC=-0.178 → 基线很差")
    print("  3. 只要能接近或超过 0 就是重大改进")
    print("  4. 验证窗口仅 1 天，噪声较大，但这是目前最新的可用验证")


if __name__ == "__main__":
    main()
