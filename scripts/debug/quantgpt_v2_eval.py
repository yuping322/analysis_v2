"""QuantGPT 因子全流程评估: Baseline → FAMILY_MAP → 跨池评估 → 因子分析报告

4-in-1 脚本，在 v2 项目内运行，不需要安装 QuantGPT 依赖。

用法 (从 analysis_v2 项目根目录):
    uv run python scripts/debug/quantgpt_v2_eval.py \\
        --pools csi500 hs300 csi1000 \\
        --output output/research/quantgpt_eval

输出:
    每个池子: oof_predictions.csv, rank_ic_timeseries.csv, quintile_returns.csv
    全池汇总: summary_table.csv, factor_ic_report.csv, factor_correlation.csv
"""

from __future__ import annotations

import argparse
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

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# QuantGPT 数据路径 (硬编码，因为这来自外部项目)
# ---------------------------------------------------------------------------
QUANTGPT_OUTPUT = Path("/Users/fengzhi/Downloads/git2/QuantGPT/output")

# ---------------------------------------------------------------------------
# 所有池子的完整因子列表（从 CSV sample 提取，按经济含义归类）
# ---------------------------------------------------------------------------
# FAMILY_MAP: 把 QuantGPT 中文因子名映射到 v2 的 9 个经济家族
QUANTGPT_FAMILY_MAP = {
    "momentum": [
        "动量10日_Mom10",
        "动量趋势_h20",
        "动量趋势_h5",
        "长期动量_Mom60",
        "动量_300_20d",
        "反转_300_20d",
        "均价信号_h5",
        "均价信号_300_60d",
        "均价信号_500_60d",
        "增长价值_500_60d",
        "反转事件_h5",
        "自相关反转_h5",
        "自相关_300_20d",
        "价量相关10日_CorrCV10",
    ],
    "quality": [
        "质量组合_h20",
        "质量组合_300_5d",
        "质量防御_300_5d",
        "质量防御_300_20d",
        "质量防御_500_5d",
        "基本面防御_h60",
        "技术趋势_h20",
        "行业中性波动_IndCross",
    ],
    "risk": [
        "低波防御_h20",
        "低波防御_h5",
        "低波动60日_LowVol60",
        "低波_300_5d",
        "低波_1000_5d",
        "低波_2000_5d",
        "对抗市场_h20",
        "对抗市场_h5",
        "对抗Beta_1000_20d",
        "布林带_h20",
        "布林带_300_5d",
        "布林带_300_20d",
        "偏度反转_h5",
        "偏度峰度_300_60d",
        "跨资产信号_h20",
        "跨资产_300_5d",
        "收益量相关性_VolCorr",
    ],
    "emotion": [
        "资金流质量_h20",
        "资金流_500_20d",
        "资金流_500_60d",
        "资金流_300_60d",
        "资金流_1000_20d",
        "资金流_2000_20d",
        "OBV能量潮_h20",
        "换手质量_300_20d",
        "换手质量_500_60d",
        "量价换手_h5",
        "量价_300_20d",
        "量价_500_5d",
        "量价_500_20d",
        "成交量波动_AmountStd",
        "成交额自相关_h5",
        "量价波动_VwapVol",
        "量能动力学_h60",
        "量能_500_60d",
        "量能_300_60d",
        "RSI反转_h60",
        "RSI反转_500_60d",
        "MACD趋势_300_5d",
        "价格结构_h5",
        "价格结构_1000_5d",
        "价格结构_2000_5d",
        "速度线_300_20d",  # placeholder
    ],
    "growth": [
        "growth_value_factor",
        "增长价值_500_60d",  # 已经算在上面的 momentum 里，这里去重由 script 处理
    ],
    "style": [],
    "technical": [
        "v4i3_mcap_argmax60",
        "v4e9_roe_pb_corr",
        "v4f1_roe_rank",
        "v7_close_amount_neut",
        "v7_corr_ret_mcap",
        "v7_mcap_amount_neut",
        "v7_mcap_hl_neut",
        "v8r2_ku_ret_neg_20",
        "eps_ttm_ind_neut",
        "analyst_coverage_signal",
        "L7_eps_corr_60h",
    ],
    "basics": [
        "goodwill_np_yoy",
    ],
    "pershare": [],
}

# 平铺列表 (去重)
ALL_QUANTGPT_FACTORS = list(dict.fromkeys(
    f for factors in QUANTGPT_FAMILY_MAP.values() for f in factors
))


def get_pool_factor_names(pool: str) -> list[str]:
    """从 CSV sample 读取该池子实际存在的因子列。"""
    d = QUANTGPT_OUTPUT / f"v2_factors_weekly_{pool}"
    if not d.exists():
        return []
    files = sorted(d.iterdir())
    if not files:
        return []
    # 用第一个 CSV 确定列
    df = pd.read_csv(files[0])
    meta = {"stock_id", "date", "pchg", "open", "high", "low", "close", "volume", "amount", "Unnamed: 0"}
    return sorted(set(df.columns) - meta)


def build_pool_family_map(pool: str) -> dict[str, list[str]]:
    """为该池子构建 FAMILY_MAP（只包含池子里实际存在的因子）。"""
    available = set(get_pool_factor_names(pool))
    family_map = {}
    for family, factors in QUANTGPT_FAMILY_MAP.items():
        intersection = [f for f in factors if f in available]
        if intersection:
            family_map[family] = intersection
    return family_map


# ---------------------------------------------------------------------------
# L0: 数据加载
# ---------------------------------------------------------------------------
def load_pool_data(pool: str) -> pd.DataFrame:
    """加载一个池子的全部周频因子数据。"""
    d = QUANTGPT_OUTPUT / f"v2_factors_weekly_{pool}"
    if not d.exists():
        raise FileNotFoundError(f"数据目录不存在: {d}")

    chunks = []
    files = sorted(d.iterdir())
    for f in files:
        if not f.name.endswith(".csv") or "manifest" in f.name:
            continue
        df = pd.read_csv(f)
        # 统一列名规范: stock_id, date
        if "stock_id" not in df.columns and "Unnamed: 0" in df.columns:
            df = df.rename(columns={"Unnamed: 0": "stock_id"})
        df["stock_id"] = df["stock_id"].astype(str)
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        chunks.append(df)

    full = pd.concat(chunks, ignore_index=True)
    full = full.drop_duplicates(subset=["stock_id", "date"], keep="last")
    full = full.sort_values(["date", "stock_id"]).reset_index(drop=True)
    logger.info("  [L0] %s: %d rows, %d stocks, %d dates, %d factor cols",
                pool, len(full), full["stock_id"].nunique(),
                full["date"].nunique(),
                len([c for c in full.columns if c not in {"stock_id", "date", "pchg", "open", "high", "low", "close", "volume", "amount"}]))
    return full


# ---------------------------------------------------------------------------
# L1: 因子预处理
# ---------------------------------------------------------------------------
def preprocess_factors(df: pd.DataFrame, factor_cols: list[str],
                       mad_multiplier: float = 5.0,
                       missing_rate_threshold: float = 0.30) -> pd.DataFrame:
    """winsorize → impute → rank standardize。"""
    from analysis_v2.ml.v2.preprocessing.factor_preprocessor import (
        impute_factors, standardize_factors, winsorize_cross_section,
    )

    df = winsorize_cross_section(df, factor_cols, mad_multiplier=mad_multiplier)
    df, _ = impute_factors(df, factor_cols, missing_rate_threshold=missing_rate_threshold)
    df, _ = standardize_factors(df, factor_cols)
    return df


# ---------------------------------------------------------------------------
# L3: 家族内合成 (equal rank score)
# ---------------------------------------------------------------------------
def synthesize_family_scores(df: pd.DataFrame, family_map: dict[str, list[str]]) -> pd.DataFrame:
    """对每个家族做 equal_rank_score 合成。"""
    df = df.copy()
    df_rank = df.set_index(["date", "stock_id"])
    scores = {}
    for family, factors in family_map.items():
        available = [f for f in factors if f in df_rank.columns]
        if len(available) == 0:
            continue
        # equal_rank_score: 截面 rank 后等权平均
        family_ranks = df_rank[available].rank(pct=True)
        scores[family] = family_ranks.mean(axis=1)
    if not scores:
        return pd.DataFrame(index=df_rank.index)
    return pd.DataFrame(scores)


# ---------------------------------------------------------------------------
# L4: Walk-forward ridge OOF
# ---------------------------------------------------------------------------
def walk_forward_ridge(S: pd.DataFrame, y: pd.Series,
                       min_train: int = 200, test_block: int = 10,
                       step: int = 4, embargo: int = 1) -> pd.Series:
    """Walk-forward ridge regression producing OOF predictions。"""
    from analysis_v2.ml.v2.synthesis.cross_family import CrossFamilyModel

    all_dates = sorted(S.index.get_level_values("date").unique())
    n_dates = len(all_dates)

    # 自适应参数
    if n_dates > 600:
        min_train = min(400, int(n_dates * 0.6))
        test_block = max(20, int(n_dates * 0.04))
        step = max(8, test_block // 3)
    elif n_dates > 300:
        min_train = min(300, int(n_dates * 0.7))
        test_block = max(15, int(n_dates * 0.05))
        step = max(5, test_block // 3)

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
        y_train = y[y.index.isin(S_train.index)]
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
        except Exception as e:
            logger.warning("    [L4] fold 训练失败: %s", e)

        train_end += step

    if not oof_preds:
        logger.error("    [L4] 无 OOF 预测生成!")
        return pd.Series(dtype=float)

    keys = list(oof_preds.keys())
    vals = list(oof_preds.values())
    idx = pd.MultiIndex.from_tuples(keys, names=["date", "stock_id"])
    return pd.Series(vals, index=idx, name="oof_prediction")


# ---------------------------------------------------------------------------
# 指标计算
# ---------------------------------------------------------------------------
def compute_oof_rank_ic(alpha: pd.Series, label: pd.Series) -> tuple[float, list[float], list]:
    common = alpha.index.intersection(label.index)
    if len(common) < 10:
        return float("nan"), [], []
    a = alpha.loc[common].dropna()
    l = label.loc[common].dropna()
    common2 = a.index.intersection(l.index)
    if len(common2) < 10:
        return float("nan"), [], []
    dates = common2.get_level_values("date").unique()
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
    common = alpha.index.intersection(label.index)
    a = alpha.loc[common]
    l = label.loc[common]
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
    common = alpha.index.intersection(label.index)
    a = alpha.loc[common]
    l = label.loc[common]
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


# ---------------------------------------------------------------------------
# 因子级 IC 分析
# ---------------------------------------------------------------------------
def compute_factor_ic(df: pd.DataFrame, factor_cols: list[str]) -> pd.DataFrame:
    """计算每个因子的截面 rank IC 均值 + IR + 覆盖率。"""
    results = []
    for fc in factor_cols:
        s = df.set_index(["date", "stock_id"])[[fc, "pchg"]].dropna()
        if len(s) < 50:
            results.append({"factor": fc, "ic_mean": None, "ic_std": None, "ic_ir": None, "coverage": 0})
            continue
        dates = s.index.get_level_values("date").unique()
        ic_list = []
        for date in dates:
            try:
                cross = s.xs(date, level="date")
                if len(cross) < 5:
                    continue
                corr, _ = stats.spearmanr(cross[fc], cross["pchg"])
                if not np.isnan(corr):
                    ic_list.append(corr)
            except Exception:
                continue
        if not ic_list:
            results.append({"factor": fc, "ic_mean": None, "ic_std": None, "ic_ir": None, "coverage": 0})
            continue
        coverage = len(ic_list) / len(dates) * 100
        ic_mean = float(np.mean(ic_list))
        ic_std = float(np.std(ic_list))
        ic_ir = ic_mean / ic_std if ic_std > 1e-8 else 0.0
        results.append({"factor": fc, "ic_mean": ic_mean, "ic_std": ic_std, "ic_ir": ic_ir, "coverage": coverage})
    return pd.DataFrame(results)


def compute_factor_correlation(df: pd.DataFrame, factor_cols: list[str]) -> pd.DataFrame:
    """计算因子间的截面平均相关系数。"""
    daily_corrs = []
    for date, group in df.groupby("date", sort=True):
        available = [c for c in factor_cols if c in group.columns]
        if len(group) < 10 or len(available) < 2:
            continue
        corr = group[available].corr(method="spearman")
        daily_corrs.append(corr)
    if not daily_corrs:
        return pd.DataFrame(index=factor_cols, columns=factor_cols, dtype=float)
    mean_corr = sum(daily_corrs) / len(daily_corrs)
    return mean_corr


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def evaluate_pool(pool: str, use_family_map: bool = True,
                  output_dir: Path | None = None) -> dict:
    """评估一个池子的完整 pipeline。"""
    logger.info("")
    logger.info("=" * 70)
    logger.info("开始评估: %s (use_family_map=%s)", pool, use_family_map)
    logger.info("=" * 70)

    # L0
    df = load_pool_data(pool)
    meta = {"stock_id", "date", "pchg", "open", "high", "low", "close", "volume", "amount"}
    factor_cols = sorted(set(df.columns) - meta)
    logger.info("  [L0] 因子列: %d 个", len(factor_cols))

    if len(df) < 100:
        logger.warning("  [SKIP] 数据不足: %d 行", len(df))
        return {"pool": pool, "status": "skip", "reason": "insufficient_data"}

    # 确保 pchg 存在
    if "pchg" not in df.columns:
        logger.warning("  [SKIP] 无 pchg 列")
        return {"pool": pool, "status": "skip", "reason": "no_pchg"}

    # L1 预处理（跳过缺失率 > 50% 的因子）
    low_missing = []
    for fc in factor_cols:
        missing_pct = df[fc].isna().mean()
        if missing_pct < 0.50:
            low_missing.append(fc)
    logger.info("  [L1] 有效因子 (missing<50%%): %d / %d", len(low_missing), len(factor_cols))

    df = preprocess_factors(df, low_missing, mad_multiplier=5.0, missing_rate_threshold=0.50)

    if use_family_map:
        # L2 + L3
        family_map = build_pool_family_map(pool)
        active_families = {k: v for k, v in family_map.items() if v}
        logger.info("  [L2+L3] 活跃家族: %s", {k: len(v) for k, v in active_families.items()})

        if active_families:
            family_scores = synthesize_family_scores(df, active_families)
            S = family_scores
            if S.empty or len(S.columns) < 2:
                logger.warning("  [L3] 家族分数不足，回退到 L4 直接因子合成")
                S = df.set_index(["date", "stock_id"])[low_missing]
        else:
            logger.info("  [L3] 无家族匹配，回退到 L4 直接因子合成")
            S = df.set_index(["date", "stock_id"])[low_missing]
    else:
        # 直接因子级 L4
        S = df.set_index(["date", "stock_id"])[low_missing]

    # pchg 前移一周 -> 预测未来一周收益
    y = df.set_index(["date", "stock_id"])["pchg"]
    y = y.groupby(level="stock_id", group_keys=False).shift(-1)

    # 对齐
    common = S.index.intersection(y.index)
    S = S.loc[common]
    y = y.loc[common]

    if len(S) < 100 or S.shape[1] < 2:
        logger.warning("  [SKIP] 有效特征不足: S=%s, y=%d", S.shape, len(y))
        return {"pool": pool, "status": "skip", "reason": "insufficient_features"}

    # L4 Walk-forward
    logger.info("  [L4] Walk-forward ridge OOF (S: %s, y: %d)", S.shape, len(y))
    oof = walk_forward_ridge(S, y)

    if len(oof) < 10:
        logger.warning("  [SKIP] OOF 预测不足: %d", len(oof))
        return {"pool": pool, "status": "skip", "reason": "insufficient_oof"}

    # 指标
    mean_ic, ic_list, ic_dates = compute_oof_rank_ic(oof, y)
    logger.info("  [指标] OOF rank IC = %.4f (n=%d)", mean_ic, len(ic_list))

    q_ret = compute_quintile_returns(oof, y)
    ls_mean = q_ret["long_short"].mean() if "long_short" in q_ret.columns else 0
    ls_sr = ls_mean / q_ret["long_short"].std() if "long_short" in q_ret.columns and q_ret["long_short"].std() > 0 else 0

    top50 = compute_top_n_returns(oof, y, top_n=50)
    t50_mean = top50.mean()
    t50_cum = (1 + top50.fillna(0)).cumprod().iloc[-1] if len(top50) > 0 else 1.0

    top20 = compute_top_n_returns(oof, y, top_n=20)
    t20_mean = top20.mean()
    t20_cum = (1 + top20.fillna(0)).cumprod().iloc[-1] if len(top20) > 0 else 1.0

    baseline = y.groupby(level="date").mean()
    b_mean = baseline.mean()

    # 单因子 IC 分析
    factor_ic = compute_factor_ic(df, low_missing)
    factor_ic["pool"] = pool

    # 因子相关性矩阵
    # 取最新的 50 个截面以加速
    recent_dates = sorted(df["date"].unique())[-50:]
    df_recent = df[df["date"].isin(recent_dates)]
    corr_matrix = compute_factor_correlation(df_recent, low_missing)

    summary = {
        "pool": pool,
        "status": "ok",
        "n_stocks": int(df["stock_id"].nunique()),
        "n_dates": int(df["date"].nunique()),
        "n_factors_raw": len(factor_cols),
        "n_factors_used": len(low_missing),
        "n_families_used": S.shape[1] if use_family_map else len(low_missing),
        "use_family_map": use_family_map,
        "n_oof": len(oof),
        "oof_rank_ic_mean": round(float(mean_ic), 6),
        "oof_rank_ic_std": round(float(np.std(ic_list)), 6) if ic_list else 0,
        "oof_rank_ic_n_dates": len(ic_list),
        "q1_mean": round(float(q_ret["Q1"].mean() if "Q1" in q_ret.columns else 0), 6),
        "q5_mean": round(float(q_ret["Q5"].mean() if "Q5" in q_ret.columns else 0), 6),
        "long_short_mean": round(float(ls_mean), 6),
        "long_short_sharpe": round(float(ls_sr), 4),
        "top50_mean_w_return": round(float(t50_mean), 6),
        "top50_cumulative": round(float(t50_cum), 4),
        "top20_mean_w_return": round(float(t20_mean), 6),
        "top20_cumulative": round(float(t20_cum), 4),
        "baseline_mean_w_return": round(float(b_mean), 6),
        "excess_vs_baseline": round(float(t50_mean - b_mean), 6),
    }

    logger.info("  ======== %s 结果 ========", pool)
    logger.info("  IC=%.4f, LS=%.4f (SR=%.2f), Top50=%.4f(cum=%.2f)",
                mean_ic, ls_mean, ls_sr, t50_mean, t50_cum)
    logger.info("  Top20=%.4f(cum=%.2f), 基准=%.4f, 超额=%.4f",
                t20_mean, t20_cum, b_mean, t50_mean - b_mean)

    # 保存
    if output_dir:
        pool_dir = output_dir / pool
        pool_dir.mkdir(parents=True, exist_ok=True)

        oof_df = oof.reset_index()
        oof_df.to_csv(pool_dir / "oof_predictions.csv", index=False)
        pd.Series(ic_list, index=ic_dates, name="rank_ic").to_csv(pool_dir / "rank_ic_timeseries.csv")
        q_ret.to_csv(pool_dir / "quintile_returns.csv")

        top_df = pd.DataFrame({
            "top50": top50, "top20": top20, "baseline": baseline.reindex(top50.index, method=None),
        })
        top_df.to_csv(pool_dir / "top_n_returns.csv")

        with open(pool_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        factor_ic.to_csv(pool_dir / "factor_ic.csv", index=False)
        if not corr_matrix.empty:
            corr_matrix.to_csv(pool_dir / "factor_correlation.csv")

    return summary


def main():
    parser = argparse.ArgumentParser(description="QuantGPT 因子全流程评估")
    parser.add_argument("--pools", nargs="+", default=["csi500", "hs300", "csi1000"],
                        help="股票池列表")
    parser.add_argument("--output", default="output/research/quantgpt_eval",
                        help="输出目录 (relative to project root)")
    parser.add_argument("--no-family-map", action="store_true",
                        help="跳过 FAMILY_MAP，直接做 L4 因子级合成")
    args = parser.parse_args()

    output_dir = PROJECT_ROOT / args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    all_summaries = []
    all_factor_ic = []

    for pool in args.pools:
        try:
            summary = evaluate_pool(pool, use_family_map=not args.no_family_map,
                                    output_dir=output_dir)
            all_summaries.append(summary)
            if summary.get("status") == "ok":
                ic_path = output_dir / pool / "factor_ic.csv"
                if ic_path.exists():
                    all_factor_ic.append(pd.read_csv(ic_path))
        except Exception as e:
            logger.exception("评估 %s 失败: %s", pool, e)
            all_summaries.append({"pool": pool, "status": "error", "error": str(e)})

    # 汇总表
    summary_df = pd.DataFrame(all_summaries)
    summary_path = output_dir / "summary_table.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info("")
    logger.info("=" * 70)
    logger.info("全池汇总")
    logger.info("=" * 70)
    print(summary_df.to_string(index=False))

    # 汇总因子 IC 报告
    if all_factor_ic:
        all_ic = pd.concat(all_factor_ic, ignore_index=True)
        all_ic.to_csv(output_dir / "factor_ic_report.csv", index=False)
        # 按 IC 均值排序
        top_factors = (
            all_ic.groupby("factor")["ic_mean"].mean()
            .sort_values(ascending=False)
            .reset_index()
        )
        top_factors.columns = ["factor", "avg_ic_mean"]
        top_factors.to_csv(output_dir / "top_factors_by_ic.csv", index=False)
        logger.info("")
        logger.info("Top 20 因子 (按 IC 排序):")
        print(top_factors.head(20).to_string(index=False))

    logger.info("")
    logger.info("全流程完成，结果保存至: %s", output_dir)


if __name__ == "__main__":
    main()
