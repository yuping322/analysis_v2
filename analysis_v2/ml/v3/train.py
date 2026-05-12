"""
v3 天级 ML 模型训练脚本（纯训练，不含回测）

数据：data/factors/{year}/factors_YYYYMMDD.csv（天级面板）
模型：Ridge（快速基线）+ GradientBoosting（非线性）
标签：future_return_Nd（T+N 日收益率，截面 rank 标准化）
特征：260 个因子列（去极值 + 截面 rank 标准化）
因子配置：v3/common/factor_config.py（独立配置，不依赖 v2 snapshot）
验证：时序 Walk-Forward（训练集 → 验证集，无未来信息）

用法：
    cd autoresearch_ml_joinquant_factor_v2
    python3 v3/train.py
    python3 v3/train.py --model ridge --train-end 2025-06-30
    python3 v3/train.py --model gbm --n-estimators 200
    python3 v3/train.py --label-horizon 5  # 使用 5 日标签
    python3 v3/train.py --multi-horizons 1,3,5  # 同时训练 3 个周期
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.config import (
    DEFAULT_BACKTEST_END,
    DEFAULT_EARLIEST_DATE,
    ML_DATA_DIR,
    ML_MODELS_DIR,
    TEMP_ML_V3_DIR,
)
from analysis_v2.core.ic_core import cross_sectional_ic_long

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("train_daily_model")

FACTORS_DIR = str(ML_DATA_DIR / "factors")
MODEL_DIR = str(ML_MODELS_DIR / "v3")


# ── CLI ───────────────────────────────────────────────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(
        description="v3 天级 ML 模型训练脚本（纯训练，不含回测）"
    )
    p.add_argument(
        "--model", default="ridge", choices=["ridge", "gbm"], help="模型类型"
    )
    p.add_argument(
        "--train-start", default=DEFAULT_EARLIEST_DATE, help="训练集起始日期"
    )
    p.add_argument("--train-end", default=DEFAULT_BACKTEST_END, help="训练集截止日期")
    p.add_argument("--n-estimators", type=int, default=100, help="GBM 树数量")
    p.add_argument("--n-splits", type=int, default=4, help="Walk-Forward 折数")
    p.add_argument(
        "--label-horizon",
        type=int,
        default=1,
        choices=[1, 3, 5, 10],
        help="标签周期（天），默认 1",
    )
    p.add_argument(
        "--multi-horizons",
        type=str,
        default=None,
        help="多周期训练，逗号分隔，如 '1,3,5'",
    )
    return p.parse_args()


# ── 数据加载 ──────────────────────────────────────────────────────────────────


def load_panel(
    start: str,
    end: str,
    factor_cols: list[str],
    factors_dir: str = FACTORS_DIR,
) -> pd.DataFrame:
    """加载天级 CSV 面板，只读需要的列。"""
    start_c, end_c = start.replace("-", ""), end.replace("-", "")
    files = sorted(Path(factors_dir).rglob("factors_*.csv"))
    files = [
        f
        for f in files
        if start_c <= f.stem.replace("factors_", "") <= end_c
        and f.stat().st_size > 1000
    ]

    if not files:
        raise FileNotFoundError(f"无 CSV 文件：{factors_dir} ({start} ~ {end})")

    logger.info("加载 %d 个文件（%s ~ %s）", len(files), files[0].stem, files[-1].stem)

    # 先读一个文件确认列名，避免 usecols 报错
    sample_file = files[0]
    sample = pd.read_csv(sample_file, nrows=0)
    available_cols = set(sample.columns.tolist())

    base_cols = [
        "instrument",
        "trade_date",
        "is_suspended",
        "is_st",
        "is_limit",
        "future_return_1d",
    ]
    # 多周期收益列（仅加载存在的）
    for h in [3, 5, 10]:
        col = f"future_return_{h}d"
        if col in available_cols:
            base_cols.append(col)
    dfs = []
    for f in files:
        try:
            header = pd.read_csv(f, nrows=0).columns.tolist()
            load_cols = base_cols + [c for c in factor_cols if c in header]
            df = pd.read_csv(f, usecols=load_cols, low_memory=False)
            dfs.append(df)
        except Exception as e:
            logger.warning("跳过 %s: %s", f.name, e)

    panel = pd.concat(dfs, ignore_index=True)
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    panel = panel.sort_values(["trade_date", "instrument"]).reset_index(drop=True)
    logger.info(
        "面板 shape=%s，交易日=%d，股票=%d",
        panel.shape,
        panel["trade_date"].nunique(),
        panel["instrument"].nunique(),
    )
    return panel


# ── 特征预处理 ────────────────────────────────────────────────────────────────


def preprocess(
    df: pd.DataFrame, factor_cols: list[str], horizon: int = 1
) -> pd.DataFrame:
    """截面去极值（MAD）+ rank 标准化，过滤不可交易行。

    Args:
        df: 原始数据
        factor_cols: 因子列列表
        horizon: 标签周期（天），默认 1
    """
    # 过滤停牌/ST/涨跌停
    mask = (df["is_suspended"] == 0) & (df["is_st"] == 0) & (df["is_limit"] == 0)
    df = df[mask].copy()

    # 截面 rank 标准化（每个交易日独立）
    for col in factor_cols:
        if col in df.columns:
            df[col] = df.groupby("trade_date")[col].transform(
                lambda s: s.fillna(s.median()).rank(pct=True) - 0.5
            )

    # 标签：使用指定周期的 future_return_Nd（如果存在的话）
    return_col = f"future_return_{horizon}d"
    if return_col in df.columns:
        df["label"] = df.groupby("trade_date")[return_col].transform(
            lambda s: s.rank(pct=True) - 0.5
        )
    else:
        # fallback: 用 1d（数据可能不完整，仅用于运行）
        logger.warning("缺少 %s 列，fallback 到 future_return_1d", return_col)
        df["label"] = df.groupby("trade_date")["future_return_1d"].transform(
            lambda s: s.rank(pct=True) - 0.5
        )
    df["label_horizon"] = horizon  # 记录标签周期

    return df.dropna(subset=["label"])


# ── 时序 Walk-Forward 验证 ────────────────────────────────────────────────────


def walk_forward_cv(
    df: pd.DataFrame,
    factor_cols: list[str],
    model_fn,
    n_splits: int = 5,
) -> list[dict]:
    """时序 Walk-Forward 交叉验证，返回每折的 IC 指标。"""
    dates = sorted(df["trade_date"].unique())
    fold_size = len(dates) // (n_splits + 1)
    results = []

    for fold in range(n_splits):
        train_end_idx = fold_size * (fold + 1)
        val_start_idx = train_end_idx + 1
        val_end_idx = min(val_start_idx + fold_size, len(dates))

        if val_start_idx >= len(dates):
            break

        train_dates = dates[:train_end_idx]
        val_dates = dates[val_start_idx:val_end_idx]

        train_df = df[df["trade_date"].isin(train_dates)]
        val_df = df[df["trade_date"].isin(val_dates)]

        X_train = train_df[factor_cols].fillna(0).values
        y_train = train_df["label"].values
        X_val = val_df[factor_cols].fillna(0).values
        y_val = val_df["label"].values

        if len(X_train) < 500 or len(X_val) < 100:
            continue

        model = model_fn()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        # 使用 daily-mean IC（与 evaluate 口径一致，而非 pooled spearmanr）
        val_pred = val_df.copy()
        val_pred["y_pred"] = y_pred
        daily_ic = cross_sectional_ic_long(
            val_pred,
            factor_col="y_pred",
            label_col="label",
            date_col="trade_date",
            min_stocks=5,
        )
        ic = float(daily_ic.dropna().mean()) if len(daily_ic.dropna()) > 0 else 0.0

        results.append(
            {
                "fold": fold,
                "train_days": len(train_dates),
                "val_days": len(val_dates),
                "train_samples": len(X_train),
                "val_samples": len(X_val),
                "ic": ic,
                "train_end": str(train_dates[-1].date()),
                "val_end": str(val_dates[-1].date()),
            }
        )
        logger.info(
            "Fold %d: IC=%.4f (daily-mean)  train=%d天  val=%d天",
            fold,
            results[-1]["ic"],
            len(train_dates),
            len(val_dates),
        )

    return results


# ── 主训练流程 ────────────────────────────────────────────────────────────────


def main():
    args = parse_args()

    # 加载因子列表（从 v3 自己的配置文件读取，不依赖 v2 snapshot）
    from analysis_v2.ml.v3.common.factor_config import get_all_factors

    all_factors = get_all_factors()
    logger.info("因子数量：%d（来源：v3/common/factor_config.py）", len(all_factors))

    # 加载已知的 AI-Gen 负向因子（即使无 IC 文件也需预取反）
    from analysis_v2.factors.ai_gen_factors import AI_GEN_NEG_FACTORS

    # 加载数据
    print(f"\n[1/4] 加载天级面板（{args.train_start} ~ {args.train_end}）...")
    panel = load_panel(args.train_start, args.train_end, all_factors)

    # 特征筛选：用 QualityGate 多维度评估（替代旧版单一 ICIR 筛选）
    qg_cache = TEMP_ML_V3_DIR / "factor_quality_gate.csv"
    neg_factors = []
    if qg_cache.exists():
        qg_df = pd.read_csv(qg_cache)
        good_factors = [
            f
            for f in qg_df[qg_df["score"] >= 40.0]["factor"].tolist()
            if f in panel.columns
        ]
        neg_factors = [
            f
            for f in qg_df[qg_df["is_neg"] == True]["factor"].tolist()
            if f in panel.columns
        ]
        logger.info(
            "特征筛选（QualityGate）：%d → %d 个因子通过，其中 %d 个负向（取反）",
            len(all_factors),
            len(good_factors),
            len(neg_factors),
        )
        for col in neg_factors:
            panel[col] = -panel[col]
        all_factors = good_factors
    else:
        # fallback: 旧版 ICIR 筛选
        ic_path = TEMP_ML_V3_DIR / "factor_ic_2024.csv"
        if ic_path.exists():
            ic_df_sel = pd.read_csv(ic_path, index_col=0)
            good_factors = [
                f
                for f in ic_df_sel[ic_df_sel["ic_ir"].abs() > 0.05].index
                if f in panel.columns
            ]
            neg_factors = [
                f
                for f in ic_df_sel[ic_df_sel["ic_ir"] < -0.05].index
                if f in panel.columns
            ]
            logger.info(
                "特征筛选：%d → %d 个因子（|ICIR|>0.05），其中 %d 个负向（取反）",
                len(all_factors),
                len(good_factors),
                len(neg_factors),
            )
            for col in neg_factors:
                panel[col] = -panel[col]
            all_factors = good_factors
        else:
            logger.warning(
                "未找到 QualityGate 或 ICIR 筛选文件，使用全量 %d 个因子",
                len(all_factors),
            )
            # 已知负向因子预取反，即使 IC 文件不存在也能正确处理
            known_neg = [c for c in AI_GEN_NEG_FACTORS if c in panel.columns]
            if known_neg:
                neg_factors = list(known_neg)
                for col in known_neg:
                    panel[col] = -panel[col]
                logger.info("预取反 %d 个 AI-Gen 已知负向因子", len(known_neg))

    # 预处理
    print("\n[2/4] 预处理（截面 rank 标准化，过滤停牌/ST/涨跌停）...")
    print(f"    标签周期：{args.label_horizon} 日")
    t0 = time.time()
    df = preprocess(panel, all_factors, horizon=args.label_horizon)
    available_factors = [c for c in all_factors if c in df.columns]
    print(
        f"    有效样本：{len(df):,}  因子列：{len(available_factors)}  耗时：{time.time() - t0:.1f}s"
    )
    print(f"    标签统计：mean={df['label'].mean():.4f}  std={df['label'].std():.4f}")

    # 模型定义
    if args.model == "ridge":
        from sklearn.linear_model import Ridge

        model_fn = lambda: Ridge(alpha=1.0)
        model_name = "Ridge"
    else:
        # 使用 lightgbm 库（比 sklearn GradientBoostingRegressor 快 10x+）
        import lightgbm as lgb

        model_fn = lambda: lgb.LGBMRegressor(
            n_estimators=args.n_estimators,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.6,
            num_leaves=31,
            min_child_samples=50,
            random_state=42,
            verbosity=-1,
        )
        model_name = f"LightGBM(n={args.n_estimators})"

    # Walk-Forward 验证
    print(f"\n[3/4] Walk-Forward 验证（{args.n_splits} 折，模型={model_name}）...")
    cv_results = walk_forward_cv(
        df, available_factors, model_fn, n_splits=args.n_splits
    )

    if cv_results:
        ic_vals = [r["ic"] for r in cv_results]
        print("\n    CV 结果：")
        for r in cv_results:
            print(
                f"      Fold {r['fold']}: IC={r['ic']:+.4f}  "
                f"train={r['train_days']}天  val={r['val_days']}天  "
                f"({r['train_end']} → {r['val_end']})"
            )
        print(
            f"    均值 IC: {np.mean(ic_vals):.4f}  std: {np.std(ic_vals):.4f}  "
            f"正比率: {(np.array(ic_vals) > 0).mean():.0%}"
        )

    # 全量训练
    print(f"\n[4/4] 全量训练（{args.train_start} ~ {args.train_end}）...")
    X_all = df[available_factors].fillna(0).values
    y_all = df["label"].values

    final_model = model_fn()
    t1 = time.time()
    final_model.fit(X_all, y_all)
    print(f"    训练完成，样本数={len(X_all):,}，耗时={time.time() - t1:.1f}s")

    # 特征重要性（Ridge 用系数，GBM 用 feature_importances_）
    if hasattr(final_model, "feature_importances_"):
        importances = final_model.feature_importances_
        top_idx = np.argsort(importances)[::-1][:15]
        print("\n    Top 15 特征重要性：")
        for i in top_idx:
            print(f"      {available_factors[i]:40s} {importances[i]:.4f}")
    elif hasattr(final_model, "coef_"):
        coefs = np.abs(final_model.coef_)
        top_idx = np.argsort(coefs)[::-1][:15]
        print("\n    Top 15 特征系数（绝对值）：")
        for i in top_idx:
            print(f"      {available_factors[i]:40s} {final_model.coef_[i]:+.4f}")

    # 保存模型（.pkl + .json sidecar）
    out_dir = Path(MODEL_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = (
        out_dir
        / f"model_{args.model}_h{args.label_horizon}_{args.train_end.replace('-', '')}.pkl"
    )

    save_obj = {
        "model": final_model,
        "model_type": args.model,
        "label_horizon": args.label_horizon,
        "factor_cols": available_factors,
        "neg_factors": neg_factors,
        "train_start": args.train_start,
        "train_end": args.train_end,
        "cv_results": cv_results,
        "mean_ic": float(np.mean([r["ic"] for r in cv_results]))
        if cv_results
        else None,
    }
    with open(model_path, "wb") as f:
        pickle.dump(save_obj, f)

    # 保存 .json sidecar（确保包含 train_end 字段，OOS 模型选择依赖此字段）
    summary = {k: v for k, v in save_obj.items() if k != "model"}
    with open(model_path.with_suffix(".json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n    模型已保存：{model_path}")
    print(f"    摘要已保存：{model_path.with_suffix('.json')}")
    print("    ✓ .json sidecar 包含 train_end 和 label_horizon 字段")
    return str(model_path)


if __name__ == "__main__":
    main()
