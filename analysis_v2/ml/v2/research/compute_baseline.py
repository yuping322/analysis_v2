"""跑 Baseline: 在新数据上评估现有 Pipeline 的收益表现

数据源: /Users/fengzhi/Downloads/git2/QuantGPT/output/v2_factors_weekly (20个因子)
Pipeline: winsorize → impute → rank → walk-forward ridge OOF

注意: 这20个因子是QuantGPT生成的中文命名体系，不在 v2 FAMILY_MAP 中，
所以跳过 L2 家族映射和 L3 组内合成，直接做 L4 跨因子合成。

输出:
  - OOF rank IC (Spearman, 逐日平均)
  - 多头/空头分位收益
  - Top-50/Top-20 多头累计收益曲线
  - 全部保存到 output/research/baseline/
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# 数据路径 — QuantGPT 生成的 20因子周频数据
NEW_DATA_DIR = Path("/Users/fengzhi/Downloads/git2/QuantGPT/output/v2_factors_weekly")
OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent.parent / "output" / "research" / "baseline"

from analysis_v2.ml.v2.data.pit_panel import build_pit_panel
from analysis_v2.ml.v2.preprocessing.factor_preprocessor import (
    impute_factors,
    standardize_factors,
    winsorize_cross_section,
)
from analysis_v2.ml.v2.synthesis.cross_family import CrossFamilyModel
from analysis_v2.ml.v2.synthesis.intra_family import equal_rank_score


# 数据中的20个因子（加上一些变体共30个）
FACTOR_NAMES = [
    "资金流质量_h20", "跨资产信号_h20", "量价换手_h5", "RSI反转_h60",
    "基本面防御_h60", "低波防御_h20", "OBV能量潮_h20", "低波动60日_LowVol60",
    "低波防御_h5", "量能动力学_h60", "对抗市场_h20", "量价波动_VwapVol",
    "技术趋势_h20", "价格结构_h5", "行业中性波动_IndCross",
    "成交额自相关_h5", "价量相关10日_CorrCV10", "质量组合_h20",
    "对抗市场_h5", "偏度反转_h5", "布林带_h20", "成交量波动_AmountStd",
    "长期动量_Mom60", "收益量相关性_VolCorr", "动量趋势_h20", "动量趋势_h5",
    "反转事件_h5", "均价信号_h5", "自相关反转_h5", "动量10日_Mom10",
]


def compute_oof_rank_ic(alpha: pd.Series, label: pd.Series) -> tuple[float, list[float], list]:
    common_idx = alpha.index.intersection(label.index)
    if len(common_idx) < 10:
        return float("nan"), [], []

    a = alpha.loc[common_idx].dropna()
    l = label.loc[common_idx].dropna()
    common = a.index.intersection(l.index)
    if len(common) < 10:
        return float("nan"), [], []

    dates = common.get_level_values("date").unique()
    ic_list = []
    date_list = []
    for date in dates:
        try:
            a_d = a.xs(date, level="date")
            l_d = l.xs(date, level="date")
            both = a_d.index.intersection(l_d.index)
            if len(both) < 5:
                continue
            corr, _ = stats.spearmanr(a_d.loc[both], l_d.loc[both])
            if not np.isnan(corr):
                ic_list.append(corr)
                date_list.append(date)
        except Exception:
            continue
    if not ic_list:
        return float("nan"), [], []
    return float(np.mean(ic_list)), ic_list, date_list


def compute_quintile_returns(alpha: pd.Series, label: pd.Series) -> pd.DataFrame:
    common_idx = alpha.index.intersection(label.index)
    a = alpha.loc[common_idx]
    l = label.loc[common_idx]

    dates = l.index.get_level_values("date").unique()
    records = []
    for date in dates:
        try:
            a_d = a.xs(date, level="date").dropna()
            l_d = l.xs(date, level="date")
            both = a_d.index.intersection(l_d.index)
            if len(both) < 10:
                continue
            a_both = a_d.loc[both]
            l_both = l_d.loc[both]

            quintiles = pd.qcut(a_both.rank(), 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"], duplicates="drop")
            grouped = l_both.groupby(quintiles, observed=False).mean()
            rec = {"date": date}
            for q in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
                rec[q] = grouped.get(q, np.nan)
            rec["long_short"] = grouped.get("Q5", 0) - grouped.get("Q1", 0)
            records.append(rec)
        except Exception:
            continue

    result = pd.DataFrame(records).set_index("date")
    result.index = pd.to_datetime(result.index)
    return result.sort_index()


def compute_top_n_returns(alpha: pd.Series, label: pd.Series, top_n: int = 50) -> pd.Series:
    common_idx = alpha.index.intersection(label.index)
    a = alpha.loc[common_idx]
    l = label.loc[common_idx]

    dates = l.index.get_level_values("date").unique()
    returns = {}
    for date in dates:
        try:
            a_d = a.xs(date, level="date").dropna()
            l_d = l.xs(date, level="date")
            both = a_d.index.intersection(l_d.index)
            if len(both) < 5:
                continue
            a_both = a_d.loc[both].sort_values(ascending=False)
            top_stocks = a_both.head(min(top_n, len(a_both))).index
            returns[date] = l_d.loc[top_stocks].mean()
        except Exception:
            continue
    result = pd.Series(returns, name=f"top{top_n}_return")
    result.index = pd.to_datetime(result.index)
    return result.sort_index()


def compute_cumulative_equity(returns: pd.Series) -> pd.Series:
    return (1 + returns.fillna(0)).cumprod()


def run_baseline() -> dict:
    logger.info("=" * 70)
    logger.info("Baseline Pipeline 评估（20因子数据: %s）", NEW_DATA_DIR)
    logger.info("=" * 70)

    # ---- L0: 加载数据 ----
    logger.info("[L0] 加载数据...")
    panel = build_pit_panel(NEW_DATA_DIR)
    df = panel.df
    tradable_mask = panel.tradable_mask
    logger.info("[L0] 完成: %s", panel)

    # 应用可交易掩码
    if not tradable_mask.empty:
        tradable_mask = tradable_mask.reindex(df.index, fill_value=False)
        df = df.loc[tradable_mask].copy()
        logger.info("[L0] 应用可交易掩码后: %d 行", len(df))

    # 实际存在的因子列 (数据里有的)
    all_factor_cols = [c for c in FACTOR_NAMES if c in df.columns]
    logger.info("[L1] 可用因子: %d / %d", len(all_factor_cols), len(FACTOR_NAMES))

    # ---- L1: 预处理 ----
    logger.info("[L1] 因子预处理 (winsorize → impute → rank)...")
    df_winsor = winsorize_cross_section(df, all_factor_cols, mad_multiplier=5.0)
    logger.info("[L1] Winsorize 完成")

    # 缺失率阈值调到 0.50，因为 跨资产信号_h20 缺失 99%
    df_imputed, factor_weights = impute_factors(
        df_winsor, all_factor_cols, missing_rate_threshold=0.50,
    )
    logger.info("[L1] Impute 完成, 降权因子: %d 个",
                sum(1 for w in factor_weights.values() if w < 1.0))

    df_rank, _ = standardize_factors(df_imputed, all_factor_cols)
    logger.info("[L1] Rank 标准化完成")

    # ---- 跳过 L2/L3 (因子不在 FAMILY_MAP 中) ----
    # 直接把 20 个因子当家族分数矩阵，走 L4 walk-forward ridge
    logger.info("[L4] 直接跨因子合成 (walk-forward ridge OOF)...")

    S = df_rank.set_index(["date", "stock_id"])[all_factor_cols]
    y = df_rank.set_index(["date", "stock_id"])["pchg"]
    # 将 pchg 前移一周: t 周的因子预测 t+1 周的收益
    y = y.groupby(level="stock_id", group_keys=False).shift(-1)
    common_idx = S.index.intersection(y.index)
    S = S.loc[common_idx]
    y = y.loc[common_idx]

    all_dates = sorted(y.index.get_level_values("date").unique())
    n_dates = len(all_dates)
    logger.info("[L4] 总截面数: %d", n_dates)

    # Walk-forward 参数
    min_train = min(200, int(n_dates * 0.6))
    test_block = max(10, int(n_dates * 0.05))
    step = max(4, test_block // 3)
    embargo = 1

    logger.info("[L4] WF 参数: min_train=%d, test_block=%d, step=%d, embargo=%d",
                min_train, test_block, step, embargo)

    oof_preds: dict = {}
    train_end = min_train - 1
    n_folds = 0

    while True:
        test_start = train_end + embargo + 1
        test_end = test_start + test_block - 1
        if test_end >= n_dates:
            break

        train_dates = all_dates[: train_end + 1]
        test_dates = all_dates[test_start: test_end + 1]

        train_mask = S.index.get_level_values("date").isin(train_dates)
        test_mask = S.index.get_level_values("date").isin(test_dates)

        S_train = S[train_mask]
        y_train = y[y_idx := y.index.isin(S_train.index)]
        S_test = S[test_mask]

        if len(S_train) < 50:
            train_end += step
            continue

        try:
            model = CrossFamilyModel()
            model.fit(S_train, y_train, best_alpha=1.0, best_l1_ratio=0.0)
            preds = model.predict(S_test)
            for key, val in preds.items():
                if key not in oof_preds:
                    oof_preds[key] = val
            n_folds += 1
            if n_folds % 30 == 0:
                logger.info("[L4] Fold %d done (train=%d, test=%d)",
                           n_folds, len(S_train), len(S_test))
        except Exception as e:
            logger.warning("[L4] Fold failed: %s", e)

        train_end += step

    logger.info("[L4] 完成: %d folds, %d OOF predictions", n_folds, len(oof_preds))

    if not oof_preds:
        logger.error("无 OOF 预测!")
        return {"error": "无 OOF 预测"}

    keys = list(oof_preds.keys())
    vals = list(oof_preds.values())
    idx = pd.MultiIndex.from_tuples(keys, names=["date", "stock_id"])
    oof_series = pd.Series(vals, index=idx, name="oof_prediction")

    # ---- 评估 ----
    logger.info("[评估] 计算指标...")

    mean_ic, ic_list, ic_dates = compute_oof_rank_ic(oof_series, y)
    logger.info("OOF rank IC = %.4f (mean), %.4f (std), %d dates",
                mean_ic, np.std(ic_list) if ic_list else 0, len(ic_list))

    ic_series = pd.Series(ic_list, index=pd.to_datetime(ic_dates), name="rank_ic").sort_index()

    quintile_returns = compute_quintile_returns(oof_series, y)
    logger.info("Quintile returns (%d weeks):", len(quintile_returns))
    for q in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
        if q in quintile_returns.columns:
            logger.info("  %s: mean=%.4f, std=%.4f, SR=%.2f",
                       q, quintile_returns[q].mean(), quintile_returns[q].std(),
                       quintile_returns[q].mean() / quintile_returns[q].std()
                       if quintile_returns[q].std() > 0 else 0)
    if "long_short" in quintile_returns.columns:
        ls = quintile_returns["long_short"]
        logger.info("  Long-Short: mean=%.4f, std=%.4f, SR=%.2f",
                   ls.mean(), ls.std(), ls.mean() / ls.std() if ls.std() > 0 else 0)

    top50_returns = compute_top_n_returns(oof_series, y, top_n=50)
    top50_eq = compute_cumulative_equity(top50_returns)
    logger.info("Top-50: mean=%.4f, std=%.4f, cum=%.4f",
               top50_returns.mean(), top50_returns.std(), top50_eq.iloc[-1] if len(top50_eq) > 0 else 1.0)

    top20_returns = compute_top_n_returns(oof_series, y, top_n=20)
    top20_eq = compute_cumulative_equity(top20_returns)
    logger.info("Top-20: mean=%.4f, std=%.4f, cum=%.4f",
               top20_returns.mean(), top20_returns.std(), top20_eq.iloc[-1] if len(top20_eq) > 0 else 1.0)

    baseline_returns = y.groupby(level="date").mean()
    baseline_eq = compute_cumulative_equity(baseline_returns)
    logger.info("基准(等权): mean=%.4f, std=%.4f, cum=%.4f",
               baseline_returns.mean(), baseline_returns.std(), baseline_eq.iloc[-1] if len(baseline_eq) > 0 else 1.0)

    # ---- 保存 ----
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("[保存] 输出到: %s", OUTPUT_DIR)

    oof_df = oof_series.reset_index()
    oof_df.columns = ["date", "stock_id", "oof_prediction"]
    oof_df.to_csv(OUTPUT_DIR / "oof_predictions.csv", index=False)
    ic_series.to_csv(OUTPUT_DIR / "rank_ic_timeseries.csv")
    quintile_returns.to_csv(OUTPUT_DIR / "quintile_returns.csv")

    eq_df = pd.DataFrame({
        "top50_return": top50_returns,
        "top50_equity": top50_eq.reindex(top50_returns.index, method="ffill"),
        "top20_return": top20_returns,
        "top20_equity": top20_eq.reindex(top20_returns.index, method="ffill"),
        "baseline_return": baseline_returns.reindex(top50_returns.index, method=None),
        "baseline_equity": baseline_eq.reindex(top50_returns.index, method="ffill"),
    })
    eq_df.to_csv(OUTPUT_DIR / "top_n_returns.csv")

    summary = {
        "data_source": str(NEW_DATA_DIR),
        "n_stocks": panel.n_stocks,
        "n_dates": panel.n_dates,
        "n_factors": len(all_factor_cols),
        "n_wf_folds": n_folds,
        "n_oof_predictions": len(oof_series),
        "oof_rank_ic_mean": round(float(mean_ic), 6),
        "oof_rank_ic_std": round(float(np.std(ic_list)), 6) if ic_list else 0,
        "oof_rank_ic_n_dates": len(ic_list),
        "q1_mean_return": round(float(quintile_returns["Q1"].mean()), 6) if "Q1" in quintile_returns.columns else 0,
        "q5_mean_return": round(float(quintile_returns["Q5"].mean()), 6) if "Q5" in quintile_returns.columns else 0,
        "long_short_mean": round(float(quintile_returns["long_short"].mean()), 6) if "long_short" in quintile_returns.columns else 0,
        "long_short_sharpe": round(float(quintile_returns["long_short"].mean() / quintile_returns["long_short"].std()), 4) if "long_short" in quintile_returns.columns and quintile_returns["long_short"].std() > 0 else 0,
        "top50_mean_return": round(float(top50_returns.mean()), 6),
        "top50_sharpe": round(float(top50_returns.mean() / top50_returns.std()), 4) if top50_returns.std() > 0 else 0,
        "top50_cumulative": round(float(top50_eq.iloc[-1]), 4) if len(top50_eq) > 0 else 1.0,
        "top20_mean_return": round(float(top20_returns.mean()), 6),
        "top20_sharpe": round(float(top20_returns.mean() / top20_returns.std()), 4) if top20_returns.std() > 0 else 0,
        "top20_cumulative": round(float(top20_eq.iloc[-1]), 4) if len(top20_eq) > 0 else 1.0,
        "baseline_mean_return": round(float(baseline_returns.mean()), 6),
    }
    summary["excess_return_vs_baseline"] = round(summary["top50_mean_return"] - summary["baseline_mean_return"], 6)

    with open(OUTPUT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("=" * 70)
    logger.info("Baseline 完成!")
    logger.info("  OOF rank IC: %.4f", mean_ic)
    logger.info("  Long-Short:  %.4f (mean), SR=%.2f",
               summary["long_short_mean"], summary["long_short_sharpe"])
    logger.info("  Top-50:       %.4f (mean), SR=%.2f, cum=%.4f",
               summary["top50_mean_return"], summary["top50_sharpe"], summary["top50_cumulative"])
    logger.info("  Top-20:       %.4f (mean), SR=%.2f, cum=%.4f",
               summary["top20_mean_return"], summary["top20_sharpe"], summary["top20_cumulative"])
    logger.info("  基准(等权):    %.4f (mean)", summary["baseline_mean_return"])
    logger.info("  超额(Top50):   %.4f", summary["excess_return_vs_baseline"])
    logger.info("=" * 70)
    logger.info("结果已保存到: %s", OUTPUT_DIR)

    return summary


if __name__ == "__main__":
    run_baseline()
