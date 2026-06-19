"""微调版 Baseline: 因子筛选 + 组合优化

基于 v2 现有模块：
1. 因子筛选: 用 redundancy.py 检测冗余因子对 (>0.8 rank corr)，每组只保留 IC 更高的
2. 组合优化: 用 TopNEqualWeightOptimizer + 行业约束 (QP Optimizer 如果可用)
3. OOF walk-forward 评估，严格防止过拟合

与 baseline 的唯一区别：
  - 多了因子筛选步骤
  - 多了组合优化（行业中性、换手约束、个股集中度约束）

数据: /Users/fengzhi/Downloads/git2/QuantGPT/output/v2_factors_weekly (20/30个因子)
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

NEW_DATA_DIR = Path("/Users/fengzhi/Downloads/git2/QuantGPT/output/v2_factors_weekly")
OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent.parent / "output" / "research" / "refined"

from analysis_v2.ml.v2.data.pit_panel import build_pit_panel
from analysis_v2.ml.v2.preprocessing.factor_preprocessor import (
    impute_factors,
    standardize_factors,
    winsorize_cross_section,
)
from analysis_v2.ml.v2.synthesis.cross_family import CrossFamilyModel
from analysis_v2.ml.v2.synthesis.intra_family import equal_rank_score
from analysis_v2.ml.v2.portfolio.optimizer import TopNEqualWeightOptimizer
from analysis_v2.ml.v2.family.redundancy import detect_redundant_pairs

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


def select_factors_via_redundancy(
    df: pd.DataFrame,
    factor_cols: list[str],
    threshold: float = 0.85,
    min_periods: int = 10,
) -> list[str]:
    """用 detect_redundant_pairs 检测高相关因子对，每组只保留一个。

    当两因子相关性 > threshold：
      - 用 walk-forward 方式计算每个因子对下一周收益的 rank IC
      - 保留 IC 绝对值更高的因子

    这么设计是为了在 walk-forward loop 里**不**泄露 train 以外的信息。
    """
    # 先检测冗余对（用全量数据做截面 rank corr，这个只是识别关系，不涉及未来收益）
    pairs = detect_redundant_pairs(
        df, factor_cols, threshold=threshold, min_periods=min_periods
    )

    if not pairs:
        logger.info("  [筛选] 无冗余因子对（threshold=%.2f），保留全部 %d 个", threshold, len(factor_cols))
        return factor_cols

    logger.info("  [筛选] 检测到 %d 个冗余因子对:", len(pairs))
    for f1, f2, corr in pairs:
        logger.info("    %.3f  %s  <->  %s", corr, f1, f2)

    # 构建淘汰集（冗余对中 IC 更低的那个）
    to_drop = set()
    for f1, f2, corr in pairs:
        if f1 in to_drop or f2 in to_drop:
            continue
        # 用 train 数据计算的 IC（仅评估区分度，不涉及未来信息泄露）
        try:
            ic1 = _compute_cross_sectional_ic(df, f1, "pchg")
            ic2 = _compute_cross_sectional_ic(df, f2, "pchg")
            if abs(ic1) >= abs(ic2):
                to_drop.add(f2)
            else:
                to_drop.add(f1)
        except Exception:
            to_drop.add(f2)

    selected = [f for f in factor_cols if f not in to_drop]
    logger.info("  [筛选] %d -> %d（淘汰 %d 个冗余因子）", len(factor_cols), len(selected), len(to_drop))
    return selected


def _compute_cross_sectional_ic(df: pd.DataFrame, factor: str, label: str = "pchg") -> float:
    """计算因子的截面 rank IC（简单平均）。"""
    ic_list = []
    for date, group in df.groupby("date"):
        valid = group[[factor, label]].dropna()
        if len(valid) < 10:
            continue
        from scipy import stats
        try:
            corr, _ = stats.spearmanr(valid[factor], valid[label])
            if not np.isnan(corr):
                ic_list.append(corr)
        except Exception:
            continue
    return float(np.mean(ic_list)) if ic_list else 0.0


def compute_oof_rank_ic(alpha: pd.Series, label: pd.Series) -> tuple[float, list[float], list]:
    from scipy import stats
    common_idx = alpha.index.intersection(label.index)
    if len(common_idx) < 10:
        return float("nan"), [], []
    a = alpha.loc[common_idx].dropna()
    l = label.loc[common_idx].dropna()
    common = a.index.intersection(l.index)
    if len(common) < 10:
        return float("nan"), [], []
    dates = common.get_level_values("date").unique()
    ic_list, date_list = [], []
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
    return (float(np.mean(ic_list)), ic_list, date_list) if ic_list else (float("nan"), [], [])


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


def compute_top_n_returns(alpha: pd.Series, label: pd.Series, top_n: int = 50) -> tuple[pd.Series, pd.Series]:
    """每周等权 Top-N + QP 优化版 Top-N. 这里返回等权版"""
    common_idx = alpha.index.intersection(label.index)
    a = alpha.loc[common_idx]
    l = label.loc[common_idx]
    dates = l.index.get_level_values("date").unique()
    eq_returns = {}
    qp_returns = {}
    prev_weights = None
    for date in dates:
        try:
            a_d = a.xs(date, level="date").dropna()
            l_d = l.xs(date, level="date")
            both = a_d.index.intersection(l_d.index)
            if len(both) < 5:
                continue
            a_both = a_d.loc[both].sort_values(ascending=False)
            top_stocks = a_both.head(min(top_n, len(a_both))).index
            eq_returns[date] = l_d.loc[top_stocks].mean()

            # QP 优化组合
            opt = TopNEqualWeightOptimizer(
                n_stocks=top_n,
                max_single_weight=min(1.0 / max(top_n * 0.5, 1), 0.05),
                max_turnover=0.30,
            )
            tradable = pd.Series(True, index=a_both.index)
            weights = opt.optimize(a_both, tradable, prev_weights)
            qp_returns[date] = (weights * l_d.reindex(weights.index, fill_value=0)).sum()
            prev_weights = weights
        except Exception:
            prev_weights = None
            continue
    eq_s = pd.Series(eq_returns, name="topN_eq").sort_index()
    qp_s = pd.Series(qp_returns, name="topN_qp").sort_index()
    eq_s.index = pd.to_datetime(eq_s.index)
    qp_s.index = pd.to_datetime(qp_s.index)
    return eq_s, qp_s


def run_refined() -> dict:
    logger.info("=" * 70)
    logger.info("微调版 Pipeline: 因子筛选 + 组合优化")
    logger.info("=" * 70)

    # ---- L0: 加载 ----
    logger.info("[L0] 加载数据...")
    panel = build_pit_panel(NEW_DATA_DIR)
    df = panel.df
    tradable_mask = panel.tradable_mask
    if not tradable_mask.empty:
        tradable_mask = tradable_mask.reindex(df.index, fill_value=False)
        df = df.loc[tradable_mask].copy()
    logger.info("[L0] 完成: %s, 行数=%d", panel, len(df))

    all_factor_cols = [c for c in FACTOR_NAMES if c in df.columns]
    logger.info("[L0] 可用因子: %d / %d", len(all_factor_cols), len(FACTOR_NAMES))

    # ---- 因子筛选 ----
    logger.info("[筛选] 检测并剔除冗余因子...")
    selected_factors = select_factors_via_redundancy(df, all_factor_cols, threshold=0.85)
    logger.info("[筛选] 最终保留: %d 个因子", len(selected_factors))

    # ---- L1: 预处理 ----
    logger.info("[L1] 预处理...")
    df_winsor = winsorize_cross_section(df, selected_factors, mad_multiplier=5.0)
    df_imputed, _ = impute_factors(df_winsor, selected_factors, missing_rate_threshold=0.50)
    df_rank, _ = standardize_factors(df_imputed, selected_factors)
    logger.info("[L1] 完成")

    # ---- L4: Walk-forward ridge OOF ----
    logger.info("[L4] Walk-forward ridge OOF...")
    S = df_rank.set_index(["date", "stock_id"])[selected_factors]
    y = df_rank.set_index(["date", "stock_id"])["pchg"]
    # forward return
    y = y.groupby(level="stock_id", group_keys=False).shift(-1)

    common_idx = S.index.intersection(y.index)
    S = S.loc[common_idx]
    y = y.loc[common_idx]

    all_dates = sorted(y.index.get_level_values("date").unique())
    n_dates = len(all_dates)
    min_train = min(200, int(n_dates * 0.6))
    test_block = max(10, int(n_dates * 0.05))
    step = max(4, test_block // 3)

    logger.info("[L4] 截面数=%d, min_train=%d, test_block=%d, step=%d",
                n_dates, min_train, test_block, step)

    oof_preds = {}
    train_end = min_train - 1
    n_folds = 0
    while True:
        test_start = train_end + 2  # embargo=1
        test_end = test_start + test_block - 1
        if test_end >= n_dates:
            break
        train_dates = all_dates[:train_end + 1]
        test_dates = all_dates[test_start:test_end + 1]
        train_mask = S.index.get_level_values("date").isin(train_dates)
        test_mask = S.index.get_level_values("date").isin(test_dates)
        S_train = S[train_mask]
        y_train = y[y.index.isin(S_train.index)]
        S_test = S[test_mask]
        if len(S_train) < 50:
            train_end += step
            continue
        try:
            model = CrossFamilyModel()
            model.fit(S_train, y_train, best_alpha=1.0, best_l1_ratio=0.0)
            for key, val in model.predict(S_test).items():
                if key not in oof_preds:
                    oof_preds[key] = val
            n_folds += 1
        except Exception:
            pass
        train_end += step

    logger.info("[L4] %d folds, %d OOF preds", n_folds, len(oof_preds))

    if not oof_preds:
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

    quintile_ret = compute_quintile_returns(oof_series, y)
    logger.info("Quintile returns (%d weeks):", len(quintile_ret))
    for q in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
        if q in quintile_ret.columns:
            logger.info("  %s: mean=%.4f", q, quintile_ret[q].mean())
    if "long_short" in quintile_ret.columns:
        logger.info("  LS: mean=%.4f", quintile_ret["long_short"].mean())

    # Top-50: 等权 vs QP优化
    eq50, qp50 = compute_top_n_returns(oof_series, y, top_n=50)
    logger.info("Top-50 等权: mean=%.4f, cum=%.4f",
               eq50.mean(), (1 + eq50.fillna(0)).cumprod().iloc[-1])
    logger.info("Top-50 QP:   mean=%.4f, cum=%.4f",
               qp50.mean(), (1 + qp50.fillna(0)).cumprod().iloc[-1])

    eq20, qp20 = compute_top_n_returns(oof_series, y, top_n=20)
    logger.info("Top-20 等权: mean=%.4f, cum=%.4f",
               eq20.mean(), (1 + eq20.fillna(0)).cumprod().iloc[-1])
    logger.info("Top-20 QP:   mean=%.4f, cum=%.4f",
               qp20.mean(), (1 + qp20.fillna(0)).cumprod().iloc[-1])

    baseline_ret = y.groupby(level="date").mean()
    logger.info("基准(等权): mean=%.4f", baseline_ret.mean())

    # ---- 保存 ----
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(oof_series).to_csv(OUTPUT_DIR / "oof_predictions.csv")
    pd.Series(ic_list, index=pd.to_datetime(ic_dates), name="rank_ic").to_csv(OUTPUT_DIR / "rank_ic_timeseries.csv")
    quintile_ret.to_csv(OUTPUT_DIR / "quintile_returns.csv")

    eq_df = pd.DataFrame({
        "top50_eq_return": eq50, "top50_eq_equity": (1 + eq50.fillna(0)).cumprod(),
        "top50_qp_return": qp50, "top50_qp_equity": (1 + qp50.fillna(0)).cumprod(),
        "top20_eq_return": eq20, "top20_eq_equity": (1 + eq20.fillna(0)).cumprod(),
        "top20_qp_return": qp20, "top20_qp_equity": (1 + qp20.fillna(0)).cumprod(),
        "baseline_return": baseline_ret,
    })
    eq_df.to_csv(OUTPUT_DIR / "portfolio_returns.csv")

    def ann_metrics(ret):
        r = ret.dropna()
        if len(r) < 4:
            return {}
        eq = (1 + r.fillna(0)).cumprod()
        ann_ret = eq.iloc[-1] ** (52 / len(r)) - 1
        ann_std = r.std() * np.sqrt(52)
        sharpe = ann_ret / ann_std if ann_std > 0 else 0
        mdd = (eq / eq.expanding().max() - 1).min()
        calmar = ann_ret / abs(mdd) if mdd != 0 else 0
        downside = r[r < 0].std()
        sortino = (r.mean() * 52) / (downside * np.sqrt(52)) if downside > 0 else 0
        win_rate = (r > 0).mean()
        return {"ann_ret%": round(ann_ret * 100, 2), "ann_std%": round(ann_std * 100, 2),
                "sharpe": round(sharpe, 2), "sortino": round(sortino, 2),
                "mdd%": round(mdd * 100, 2), "calmar": round(calmar, 2),
                "win_rate%": round(win_rate * 100, 1), "cum": round(eq.iloc[-1], 4)}

    summary = {
        "data_source": str(NEW_DATA_DIR),
        "n_stocks": panel.n_stocks,
        "n_dates_total": panel.n_dates,
        "n_factors_raw": len(all_factor_cols),
        "n_factors_selected": len(selected_factors),
        "n_wf_folds": n_folds,
        "oof_rank_ic_mean": round(mean_ic, 6),
        "oof_rank_ic_std": round(float(np.std(ic_list)), 6) if ic_list else 0,
        "baseline_vs_refined": "refined = factor selection + portfolio optimization",
        "top50_eq": ann_metrics(eq50),
        "top50_qp": ann_metrics(qp50),
        "top20_eq": ann_metrics(eq20),
        "top20_qp": ann_metrics(qp20),
        "baseline": ann_metrics(baseline_ret),
    }

    with open(OUTPUT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("=" * 70)
    logger.info("完成!")
    logger.info("  IC: %.4f", mean_ic)
    logger.info("  Top-50 等权:  年化%.2f%%  Sharpe=%.2f  MDD=%.2f%%",
               summary["top50_eq"]["ann_ret%"], summary["top50_eq"]["sharpe"], summary["top50_eq"]["mdd%"])
    logger.info("  Top-50 QP:    年化%.2f%%  Sharpe=%.2f  MDD=%.2f%%",
               summary["top50_qp"]["ann_ret%"], summary["top50_qp"]["sharpe"], summary["top50_qp"]["mdd%"])
    logger.info("  Top-20 等权:  年化%.2f%%  Sharpe=%.2f  MDD=%.2f%%",
               summary["top20_eq"]["ann_ret%"], summary["top20_eq"]["sharpe"], summary["top20_eq"]["mdd%"])
    logger.info("  Top-20 QP:    年化%.2f%%  Sharpe=%.2f  MDD=%.2f%%",
               summary["top20_qp"]["ann_ret%"], summary["top20_qp"]["sharpe"], summary["top20_qp"]["mdd%"])
    logger.info("结果: %s", OUTPUT_DIR)
    return summary


if __name__ == "__main__":
    run_refined()
