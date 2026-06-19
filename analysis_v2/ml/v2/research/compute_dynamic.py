"""动态因子权重方案

基于现有 walk-forward ridge 框架，加两个增强：

方案A: IC 衰减跟踪 (IC Decay Weighting)
  - 在每个 walk-forward fold 的 train set 末尾，计算每个因子最近 N 周的 rank IC
  - 用指数衰减权重(最近 IC 权重更高)加权平均得到因子"时效性评分"
  - 在 ridge 回归前，对因子值乘上这个评分（或做阈值截断：IC<0 的因子权重设为 0）

方案B: 滚动因子筛选 (Rolling Window Selection)
  - 在每个 walk-forward fold 的 train set 末尾，取最近 M 周数据
  - 只保留最近 M 周内 rank IC > 0 的因子
  - 用筛选后的子集训练 ridge

核心原则：
  - 所有操作在 walk-forward 的 train set 内完成，不泄露 test 信息
  - 对比 baseline（使用全部因子无衰减） vs 方案A vs 方案B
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
OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent.parent / "output" / "research" / "dynamic"

from analysis_v2.ml.v2.data.pit_panel import build_pit_panel
from analysis_v2.ml.v2.preprocessing.factor_preprocessor import (
    impute_factors,
    standardize_factors,
    winsorize_cross_section,
)
from analysis_v2.ml.v2.synthesis.cross_family import CrossFamilyModel
from scipy import stats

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


def compute_factor_ic_decay(
    df: pd.DataFrame,
    factors: list[str],
    train_dates: list,
    lookback: int = 26,     # 看最近多少周的 IC
    halflife: int = 8,      # 衰减半衰期（周）
) -> pd.Series:
    """计算每个因子的 IC 衰减权重。

    在 train_dates 尾部取最近 lookback 周，计算每因子每周 rank IC，
    然后用指数衰减加权平均得到最终评分。

    Returns: Series indexed by factor_name, value = 衰减加权 IC
    """
    # 取训练集尾部数据
    cutoff = pd.Timestamp(str(max(train_dates)))
    # train_dates 是 Timestamp 列表
    train_dates_sorted = sorted(train_dates)
    recent_dates = train_dates_sorted[-lookback:] if len(train_dates_sorted) > lookback else train_dates_sorted

    recent_df = df[df['date'].isin(recent_dates)].copy()

    # 衰减权重
    n = len(recent_dates)
    if n == 0:
        return pd.Series(0.0, index=factors)
    weights = np.array([2 ** (-i / halflife) for i in range(n - 1, -1, -1)])
    weights = weights / weights.sum()  # 归一化

    # 计算每个因子每周的 IC
    factor_ics = {}
    for f in factors:
        ics = []
        for i, date in enumerate(recent_dates):
            grp = recent_df[recent_df['date'] == date].dropna(subset=[f])
            if len(grp) < 10:
                continue
            corr, _ = stats.spearmanr(grp[f], grp['pchg'])
            if not np.isnan(corr):
                ics.append((i, corr))
        if ics:
            idx = np.array([i for i, _ in ics])
            vals = np.array([v for _, v in ics])
            # 取对应位置的权重
            w = weights[idx]
            factor_ics[f] = float(np.average(vals, weights=w))
        else:
            factor_ics[f] = 0.0

    return pd.Series(factor_ics)


def compute_recent_ic(
    df: pd.DataFrame,
    factors: list[str],
    train_dates: list,
    lookback: int = 12,
) -> dict[str, float]:
    """计算每个因子最近 lookback 周的 rank IC 均值。"""
    train_sorted = sorted(train_dates)
    recent = train_sorted[-lookback:] if len(train_sorted) > lookback else train_sorted

    recent_df = df[df['date'].isin(recent)]
    result = {}
    for f in factors:
        ics = []
        for date, grp in recent_df.groupby('date'):
            valid = grp[[f]].dropna()
            if len(valid) < 10:
                continue
            corr, _ = stats.spearmanr(grp[f], grp['pchg'])
            if not np.isnan(corr):
                ics.append(corr)
        result[f] = float(np.mean(ics)) if ics else 0.0
    return result


def walk_forward_with_strategy(
    df_rank: pd.DataFrame,
    factors: list[str],
    strategy: str = "baseline",
    ic_lookback: int = 26,
    ic_halflife: int = 8,
    min_train: int = 200,
    test_block: int = 20,
    step: int = 6,
    embargo: int = 1,
) -> dict:
    """Run walk-forward ridge with optional dynamic weighting.

    strategy:
      - "baseline": 全部因子等权 ridge
      - "ic_decay":  用 IC 衰减权重对因子缩放的 ridge
      - "rolling_select": 只保留最近 lookback 周内 IC>0 的因子
    """
    # 构建 y (forward return)
    y = df_rank.set_index(["date", "stock_id"])["pchg"]
    y = y.groupby(level="stock_id", group_keys=False).shift(-1)

    # 构建 S (因子矩阵)
    S = df_rank.set_index(["date", "stock_id"])[factors]

    common = S.index.intersection(y.index)
    S = S.loc[common]
    y = y.loc[common]

    all_dates = sorted(y.index.get_level_values("date").unique())
    n_dates = len(all_dates)

    oof_preds: dict = {}
    weight_log = []  # 记录每 fold 的因子权重变化

    train_end = min_train - 1
    n_folds = 0

    while True:
        test_start = train_end + embargo + 1
        test_end = test_start + test_block - 1
        if test_end >= n_dates:
            break

        train_dates = all_dates[:train_end + 1]
        test_dates = all_dates[test_start:test_end + 1]

        train_mask = S.index.get_level_values("date").isin(train_dates)
        test_mask = S.index.get_level_values("date").isin(test_dates)

        S_train_raw = S[train_mask]
        y_train = y[y.index.isin(S_train_raw.index)]
        S_test = S[test_mask]

        if len(S_train_raw) < 50:
            train_end += step
            continue

        # ---- 策略应用 ----
        train_df = df_rank[df_rank['date'].isin(train_dates)]

        if strategy == "baseline":
            active_factors = factors
            scale = pd.Series(1.0, index=factors)

        elif strategy == "ic_decay":
            # 计算衰减 IC 作为因子缩放权重
            decay_ic = compute_factor_ic_decay(train_df, factors, train_dates, lookback=ic_lookback, halflife=ic_halflife)
            # 做 soft scaling: clip IC 到 [-1, 1] 然后线性映射到 [0, 1.5]
            raw = decay_ic.clip(-0.15, 0.15)
            scale = (raw + 0.15) / 0.30  # [-0.15, 0.15] → [0, 1]
            scale = scale.clip(0.1, 1.5)  # 最低 0.1 倍，最高 1.5 倍
            active_factors = factors
            weight_log.append({
                "fold": n_folds, "train_end": train_dates[-1],
                "weights": scale.to_dict()
            })

        elif strategy == "rolling_select":
            # 取最近 ic_lookback 周内 IC>0 的因子
            recent_ic = compute_recent_ic(train_df, factors, train_dates, lookback=ic_lookback)
            active_factors = [f for f in factors if recent_ic.get(f, 0) > 0]
            scale = pd.Series(1.0, index=active_factors)
            # 如果没因子剩下，用全部
            if not active_factors:
                active_factors = factors
            weight_log.append({
                "fold": n_folds, "train_end": train_dates[-1],
                "selected": active_factors, "n_selected": len(active_factors)
            })

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # 应用缩放
        if strategy == "ic_decay":
            S_train = S_train_raw[active_factors].multiply(scale, axis=1)
            S_test_scaled = S_test[active_factors].multiply(scale, axis=1)
        else:
            S_train = S_train_raw[active_factors]
            S_test_scaled = S_test[active_factors]

        try:
            model = CrossFamilyModel()
            model.fit(S_train, y_train, best_alpha=1.0, best_l1_ratio=0.0)
            preds = model.predict(S_test_scaled)
            for key, val in preds.items():
                if key not in oof_preds:
                    oof_preds[key] = val
            n_folds += 1
        except Exception:
            pass

        train_end += step

    logger.info("  [%s] %d folds, %d OOF preds", strategy, n_folds, len(oof_preds))
    return {"oof_preds": oof_preds, "weight_log": weight_log, "n_folds": n_folds}


def compute_oof_rank_ic(alpha: pd.Series, label: pd.Series):
    common = alpha.index.intersection(label.index)
    a = alpha.loc[common].dropna()
    l = label.loc[common].dropna()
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


def compute_quintile_returns(alpha, label):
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
            quintiles = pd.qcut(a_d.loc[both].rank(), 5, labels=["Q1","Q2","Q3","Q4","Q5"], duplicates="drop")
            grouped = l_d.loc[both].groupby(quintiles, observed=False).mean()
            rec = {"date": date, "Q5": grouped.get("Q5", np.nan), "Q1": grouped.get("Q1", np.nan),
                   "long_short": grouped.get("Q5", 0) - grouped.get("Q1", 0)}
            records.append(rec)
        except Exception:
            continue
    result = pd.DataFrame(records).set_index("date")
    result.index = pd.to_datetime(result.index)
    return result.sort_index()


def compute_top_n(alpha, label, top_n=50):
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
            top = a_d.loc[both].sort_values(ascending=False).head(min(top_n, len(both))).index
            returns[date] = l_d.loc[top].mean()
        except Exception:
            continue
    s = pd.Series(returns, name=f"top{top_n}").sort_index()
    s.index = pd.to_datetime(s.index)
    return s


def ann_metrics(ret):
    r = ret.dropna()
    if len(r) < 4:
        return {}
    eq = (1 + r.fillna(0)).cumprod()
    ann_ret = eq.iloc[-1] ** (52 / len(r)) - 1
    ann_std = r.std() * np.sqrt(52)
    sharpe = ann_ret / ann_std if ann_std > 0 else 0
    mdd = (eq / eq.expanding().max() - 1).min()
    downside = r[r < 0].std()
    sortino = (r.mean() * 52) / (downside * np.sqrt(52)) if downside > 0 else 0
    return {"ann_ret%": round(ann_ret*100,2), "ann_std%": round(ann_std*100,2),
            "sharpe": round(sharpe,2), "sortino": round(sortino,2),
            "mdd%": round(mdd*100,2), "cum": round(eq.iloc[-1],4)}


def run():
    logger.info("=" * 70)
    logger.info("动态因子权重对比: baseline vs ic_decay vs rolling_select")
    logger.info("=" * 70)

    # 加载
    logger.info("[L0] 加载数据...")
    panel = build_pit_panel(NEW_DATA_DIR)
    df = panel.df
    tradable_mask = panel.tradable_mask
    if not tradable_mask.empty:
        tradable_mask = tradable_mask.reindex(df.index, fill_value=False)
        df = df.loc[tradable_mask].copy()

    all_factors = [c for c in FACTOR_NAMES if c in df.columns]
    logger.info("[L0] 因子: %d, 股票: %d, 行: %d", len(all_factors), panel.n_stocks, len(df))

    # 预处理
    logger.info("[L1] 预处理...")
    df_w = winsorize_cross_section(df, all_factors, mad_multiplier=5.0)
    df_i, _ = impute_factors(df_w, all_factors, missing_rate_threshold=0.50)
    df_r, _ = standardize_factors(df_i, all_factors)
    logger.info("[L1] 完成")

    # 三个方案
    strategies = [
        ("baseline",      {"strategy": "baseline"}),
        ("ic_decay",      {"strategy": "ic_decay", "ic_lookback": 26, "ic_halflife": 8}),
        ("rolling_select",{"strategy": "rolling_select", "ic_lookback": 12}),
    ]

    results = {}
    for name, params in strategies:
        logger.info("[%s] 运行 %s...", name, name)
        out = walk_forward_with_strategy(df_r, all_factors, **params)

        if not out["oof_preds"]:
            logger.warning("  [%s] 无 OOF 预测，跳过", name)
            continue

        keys = list(out["oof_preds"].keys())
        vals = list(out["oof_preds"].values())
        idx = pd.MultiIndex.from_tuples(keys, names=["date", "stock_id"])
        oof = pd.Series(vals, index=idx, name="oof")

        # 构建 y
        y = df_r.set_index(["date", "stock_id"])["pchg"]
        y = y.groupby(level="stock_id", group_keys=False).shift(-1)

        mean_ic, ic_list, ic_dates = compute_oof_rank_ic(oof, y)
        quintile = compute_quintile_returns(oof, y)
        top50 = compute_top_n(oof, y, 50)
        top20 = compute_top_n(oof, y, 20)
        baseline_ret = y.groupby(level="date").mean()

        logger.info("  IC=%.4f, Top50=%.2f%%(ann), Top20=%.2f%%(ann)",
                   mean_ic,
                   ann_metrics(top50).get("ann_ret%", 0),
                   ann_metrics(top20).get("ann_ret%", 0))

        results[name] = {
            "oof_preds": oof,
            "mean_ic": mean_ic,
            "ic_list": ic_list,
            "ic_dates": ic_dates,
            "quintile": quintile,
            "top50": top50,
            "top20": top20,
            "baseline_ret": baseline_ret,
            "weight_log": out["weight_log"],
        }

    # 保存 + 打印对比
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("结果对比")
    print("=" * 70)

    comparison = {}
    for name, r in results.items():
        metrics = {}
        for label, series in [("Top50", r["top50"]), ("Top20", r["top20"])]:
            m = ann_metrics(series)
            metrics[label] = m

        # 最近 4 周（2026-05）
        recent_weeks = [d for d in r["ic_dates"] if str(d).startswith("2026-05")]
        recent_ic = [ic for ic, d in zip(r["ic_list"], r["ic_dates"]) if str(d).startswith("2026-05")]

        print(f"\n--- {name} ---")
        print(f"  OOF IC:          {r['mean_ic']:.4f}")
        print(f"  Top-50 年化:     {metrics['Top50'].get('ann_ret%', 0):.1f}%  Sharpe={metrics['Top50'].get('sharpe', 0):.2f}  MDD={metrics['Top50'].get('mdd%', 0):.1f}%")
        print(f"  Top-20 年化:     {metrics['Top20'].get('ann_ret%', 0):.1f}%  Sharpe={metrics['Top20'].get('sharpe', 0):.2f}  MDD={metrics['Top20'].get('mdd%', 0):.1f}%")
        print(f"  2026-05 IC均值:  {np.mean(recent_ic):.4f}" if recent_ic else "  2026-05: 无数据")

        comparison[name] = {
            "ic": round(r["mean_ic"], 4),
            "top50": metrics["Top50"],
            "top20": metrics["Top20"],
            "recent_ic_mean": round(float(np.mean(recent_ic)), 4) if recent_ic else None,
        }

        # 保存每个方案的详细数据
        pd.DataFrame({
            "top50_return": r["top50"],
            "top20_return": r["top20"],
            "baseline_return": r["baseline_ret"],
        }).to_csv(OUTPUT_DIR / f"{name}_returns.csv")

    with open(OUTPUT_DIR / "comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)

    print(f"\n结果保存到: {OUTPUT_DIR}")


if __name__ == "__main__":
    run()
