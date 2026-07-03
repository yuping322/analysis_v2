"""
Phase 0-Q1: v3 模型预测 IC 分解

核心问题：v3 ML 模型的预测能力来自选股（stock selection）还是择时（market timing）？

分解方法：
  1. 对每个交易日 t，取截面预测均值 = market_bias(t)
  2. 残差 = pred - market_bias(t) = stock_selection_pred(t)
  3. 计算三组 IC：
     - total_ic: IC(raw_pred, future_return_hd)
     - selection_ic: IC(residual, future_return_hd)
     - direction_corr: time-series corre of (market_bias_prev, market_return_hd)
  4. 对 1d / 3d / 5d 分别计算
"""

from __future__ import annotations

import logging
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("phase0_q1")

FACTORS_DIR = Path("data_cache/ml_data/factors")
MODEL_DIR = Path("data_cache/ml_models/v3")


def load_model(model_path: Path) -> tuple:
    with open(model_path, "rb") as f:
        obj = pickle.load(f)
    model = obj["model"]
    factor_cols = obj["factor_cols"]
    logger.info(
        "模型加载完成：type=%s, factor_cols=%d, train=%s~%s",
        obj.get("model_type", "?"),
        len(factor_cols),
        obj.get("train_start", "?"),
        obj.get("train_end", "?"),
    )
    return model, factor_cols


def load_panel(start_ymd: str, end_ymd: str, factor_cols: list[str]) -> pd.DataFrame:
    files = sorted(FACTORS_DIR.rglob("factors_*.csv"))
    files = [f for f in files if start_ymd <= f.stem.replace("factors_", "") <= end_ymd and f.stat().st_size > 1000]
    logger.info("加载 %d 个文件（%s ~ %s）", len(files), start_ymd, end_ymd)
    base_cols = ["instrument", "trade_date", "close", "is_suspended", "is_st", "is_limit", "future_return_1d"]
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
    logger.info("面板 shape=%s, 交易日=%d", panel.shape, panel["trade_date"].nunique())
    return panel


def filter_tradable(df: pd.DataFrame) -> pd.DataFrame:
    mask = (df["is_suspended"] == 0) & (df["is_st"] == 0) & (df["is_limit"] == 0)
    return df[mask].copy()


def compute_multi_returns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["instrument", "trade_date"]).copy()
    for h in [1, 3, 5]:
        col = f"future_return_{h}d"
        if col not in df.columns:
            df[col] = df.groupby("instrument")["close"].transform(lambda s: s.shift(-h) / s - 1)
    return df


def run_inference(df: pd.DataFrame, model, factor_cols: list[str], model_type: str = "ridge") -> pd.DataFrame:
    available = [c for c in factor_cols if c in df.columns]
    logger.info("推理可用因子：%d/%d", len(available), len(factor_cols))
    X = df[available].values.astype(float)
    if model_type == "ridge":
        col_means = np.nanmean(X, axis=0)
        nan_mask = np.isnan(X)
        if nan_mask.any():
            rows, cols = np.where(nan_mask)
            X[rows, cols] = col_means[cols]
    df = df.copy()
    df["ml_score"] = model.predict(X)
    logger.info("推理完成，样本数=%d", len(df))
    return df


def decompose_predictions(df: pd.DataFrame, score_col: str = "ml_score", date_col: str = "trade_date") -> pd.DataFrame:
    df = df.copy()
    daily_stats = df.groupby(date_col)[score_col].agg(["mean", "std"]).rename(
        columns={"mean": "market_bias", "std": "cross_sectional_spread"}
    )
    df = df.merge(daily_stats, on=date_col)
    df["selection_score"] = df[score_col] - df["market_bias"]
    return df


def daily_cross_sectional_ic(df, score_col, label_col, date_col="trade_date", min_stocks=10):
    dates = sorted(df[date_col].unique())
    ic_vals, ic_dates = [], []
    for date in dates:
        day = df[df[date_col] == date]
        s = day[score_col].dropna()
        l = day[label_col].reindex(s.index).dropna()
        common = s.index.intersection(l.index)
        s, l = s[common], l[common]
        if len(s) >= min_stocks and s.std() > 1e-15 and l.std() > 1e-15:
            corr, _ = spearmanr(s, l)
            ic_vals.append(corr)
            ic_dates.append(date)
    return pd.Series(ic_vals, index=pd.to_datetime(ic_dates))


def daily_time_series_corr(df, score_col, label_col="future_return_1d", date_col="trade_date"):
    daily = df.groupby(date_col).agg({score_col: "mean", label_col: "mean", "instrument": "count"}).rename(columns={"instrument": "n_stocks"})
    daily = daily.dropna()
    valid = daily[daily["n_stocks"] >= 20]
    if len(valid) < 10:
        return {"corr": None, "p_value": None, "n_days": len(valid), "hit_rate": None}
    x, y = valid[score_col].values, valid[label_col].values
    if x.std() < 1e-15 or y.std() < 1e-15:
        return {"corr": None, "p_value": None, "n_days": len(valid), "hit_rate": None}
    corr, p = spearmanr(x, y)
    hit_rate = ((x > 0) == (y > 0)).mean()
    return {"corr": float(corr), "p_value": float(p), "n_days": len(valid), "hit_rate": float(hit_rate)}


def main():
    model_paths = [
        MODEL_DIR / "model_ridge_h1_20251231.pkl",
    ]
    test_start, test_end = "20260101", "20260604"
    horizons = [1, 3, 5]
    all_results = []

    for model_path in model_paths:
        if not model_path.exists():
            logger.warning("模型不存在：%s", model_path)
            continue
        logger.info("\n\n%s", "=" * 80)
        logger.info("分析模型：%s", model_path.name)
        logger.info("测试区间：%s ~ %s", test_start, test_end)
        logger.info("=" * 80)
        model, factor_cols = load_model(model_path)
        model_type = model_path.stem.replace("model_", "").split("_")[0]
        panel = load_panel(test_start, test_end, factor_cols)
        panel = filter_tradable(panel)
        panel = compute_multi_returns(panel)
        logger.info("有效样本：%s", panel.shape)
        panel = run_inference(panel, model, factor_cols, model_type)
        panel = decompose_predictions(panel)

        for h in horizons:
            label = f"future_return_{h}d"
            total_ic_series = daily_cross_sectional_ic(panel, "ml_score", label, min_stocks=10)
            selection_ic_series = daily_cross_sectional_ic(panel, "selection_score", label, min_stocks=10)
            direction = daily_time_series_corr(panel, "ml_score", label)
            result = {
                "model": model_path.name,
                "horizon": h,
                "n_days": len(total_ic_series),
                "total_ic_mean": total_ic_series.mean() if len(total_ic_series) > 0 else None,
                "total_ic_std": total_ic_series.std() if len(total_ic_series) > 0 else None,
                "total_ic_ir": total_ic_series.mean() / total_ic_series.std() if len(total_ic_series) > 0 and total_ic_series.std() > 0 else None,
                "total_hit_rate": (total_ic_series > 0).mean() if len(total_ic_series) > 0 else None,
                "selection_ic_mean": selection_ic_series.mean() if len(selection_ic_series) > 0 else None,
                "selection_ic_std": selection_ic_series.std() if len(selection_ic_series) > 0 else None,
                "selection_ic_ir": selection_ic_series.mean() / selection_ic_series.std() if len(selection_ic_series) > 0 and selection_ic_series.std() > 0 else None,
                "direction_corr": direction["corr"],
                "direction_p_value": direction["p_value"],
                "direction_hit_rate": direction["hit_rate"],
                "direction_n_days": direction["n_days"],
                "market_bias_mean": panel["market_bias"].mean(),
                "market_bias_std": panel["market_bias"].std(),
            }
            all_results.append(result)
            print(f"\n--- {h}d 期长（{model_path.name}）---")
            print(f"  Total IC: mean={result['total_ic_mean']:+.4f}  std={result['total_ic_std']:.4f}  IR={result['total_ic_ir']:+.3f}  hit={result['total_hit_rate']:.0%}")
            print(f"  Selection IC: mean={result['selection_ic_mean']:+.4f}  std={result['selection_ic_std']:.4f}  IR={result['selection_ic_ir']:+.3f}")
            print(f"  Direction: corr={result['direction_corr']}  p={result['direction_p_value']}  hit={result['direction_hit_rate']}  days={result['direction_n_days']}")
            print(f"  Market bias: mean={result['market_bias_mean']:+.6f}  std={result['market_bias_std']:.6f}")

        # 保存逐日 IC 序列
        out_dir = Path("data_cache/temp/research/phase0_q1")
        out_dir.mkdir(parents=True, exist_ok=True)
        model_out = model_path.stem.replace("model_", "")
        ic_daily_list = []
        for h in horizons:
            label = f"future_return_{h}d"
            total_ic = daily_cross_sectional_ic(panel, "ml_score", label, min_stocks=10)
            sel_ic = daily_cross_sectional_ic(panel, "selection_score", label, min_stocks=10)
            ic_df = pd.DataFrame({"total_ic": total_ic, "selection_ic": sel_ic})
            ic_df["horizon"] = h
            ic_df["trade_date"] = ic_df.index
            ic_daily_list.append(ic_df)
        ic_daily_all = pd.concat(ic_daily_list, ignore_index=True)
        ic_daily_all.to_csv(out_dir / f"ic_daily_{model_out}.csv", index=False)

    print("\n\n" + "=" * 90)
    print("Q1 - v3 模型预测分解汇总")
    print("=" * 90)
    summary_df = pd.DataFrame(all_results)
    print(summary_df.to_string())
    out_dir = Path("data_cache/temp/research/phase0_q1")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_dir / "q1_model_decomposition.csv", index=False)

    print("\n\n=== 关键发现 ===")
    for _, r in summary_df.iterrows():
        print(f"{r['model']:40s}  {r['horizon']}d  Total IC={r['total_ic_mean']:+.4f}  Selection IC={r['selection_ic_mean']:+.4f}  Direction corr={r['direction_corr']}")
    return summary_df


if __name__ == "__main__":
    main()
