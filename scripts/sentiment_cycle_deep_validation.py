#!/usr/bin/env python3
"""
情绪周期深度验证实验 — 多维度机会验证 (S1+S2 核心假设链)

解决现有实验的核心问题:
  1. Regime 定义过于简单（只靠 prem_ma20 一个维度）
  2. 没有兑现链检验（封板质量 → 溢价率 → 打板资金）
  3. 缺少多方法 regime 分类对比
  4. 没有成本调整后的信号评估

验证目标:
  H0: 溢价率动量存在（Lag-1 自相关显著）—— 已有实验确认
  H1: 复合 regime 分类优于单维度分类
  H2: 兑现链完整（封板质量 → 溢价率 → 打板资金 → 溢价率）
  H3: 事件研究（regime 切换前后）存在显著异常收益
  H4: 成本调整后信号仍然有统计显著性

数据源: stock_daily (2018-01 ~ 2026-06)
输出: data_cache/temp/research/sentiment_deep_validation_{timestamp}/
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.mixture import GaussianMixture

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("sentiment_deep_validation")

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SD_DIR = PROJECT_ROOT / "data_cache/market_data/daily/stock_daily"
OUTPUT_BASE = PROJECT_ROOT / "data_cache/temp/research"
RUN_DOMAIN = "research"
MIN_UP10 = 9.5
MIN_STOCKS = 5
START_YEAR = 2018


def _run_id() -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = os.urandom(3).hex()
    return f"sentiment_deep_val_{ts}_{suffix}"


# ====================================================================
# 数据层
# ====================================================================


def load_premium_series(
    con: duckdb.DuckDBPyConnection, start_year: int = 2018
) -> pd.DataFrame:
    """加载 stock_daily 并计算每日溢价率序列。

    返回: DataFrame[date, prem, prem_std, n_up, n_down (次日跌停), prem_max5, prem_min5]
    """
    logger.info(f"Loading data since {start_year}...")
    df = con.execute(f"""
        SELECT symbol, date::VARCHAR as d, change_pct
        FROM read_parquet('{SD_DIR}/*/data.parquet', union_by_name=True)
        WHERE date >= DATE '{start_year}-01-01'
          AND change_pct IS NOT NULL
          AND change_pct > -20 AND change_pct < 30
        ORDER BY symbol, date
    """).fetchdf()
    df["date"] = pd.to_datetime(df["d"])
    df = df.sort_values(["symbol", "date"])

    # 次日收益 = 溢价率
    df["next_pct"] = df.groupby("symbol")["change_pct"].shift(-1)

    # 涨停 = change_pct >= MIN_UP10
    up = df[(df["change_pct"] >= MIN_UP10) & (df["next_pct"].between(-20, 30))].copy()

    daily = (
        up.groupby("date")
        .agg(
            prem=("next_pct", "mean"),
            prem_median=("next_pct", "median"),
            prem_std=("next_pct", "std"),
            n_up=("next_pct", "count"),
            # 头部和尾部溢价率
            prem_q75=("next_pct", lambda x: x.quantile(0.75)),
            prem_q25=("next_pct", lambda x: x.quantile(0.25)),
        )
        .reset_index()
    )

    # 跌停计数
    down = df[
        (df["change_pct"] <= -MIN_UP10) & (df["next_pct"].between(-30, 20))
    ].copy()
    down_count = down.groupby("date").size().rename("n_down").reset_index()
    daily = daily.merge(down_count, on="date", how="left")
    daily["n_down"] = daily["n_down"].fillna(0).astype(int)

    # 过滤低样本日
    daily = (
        daily[daily["n_up"] >= MIN_STOCKS].sort_values("date").reset_index(drop=True)
    )

    logger.info(
        f"  => {len(daily)} days, avg {daily['n_up'].mean():.0f} up/day, "
        f"prem {daily['prem'].mean():.2f}%"
    )
    return daily


# ====================================================================
# 复合情绪评分 (Composite Sentiment Score)
# ====================================================================


def compute_composite_sentiment(daily: pd.DataFrame) -> pd.DataFrame:
    """计算复合情绪分数，用于改进的 regime 分类。

    维度:
      - prem_z: 溢价率的滚动 Z-score (20日)
      - n_up_z: 涨停数的滚动 Z-score (20日)
      - spread_z: 溢价率 spread (q75-q25) 的 Z-score → 分歧度
      - prem_accel: 溢价率加速度（一阶差分）

    复合分 = prem_z * w1 + n_up_z * w2 - spread_z * w3 + prem_accel * w4
    """
    df = daily.copy()

    # 20日滚动统计
    w = 20
    df["prem_z"] = (df["prem"] - df["prem"].rolling(w).mean()) / df["prem"].rolling(
        w
    ).std().clip(0.01)
    df["n_up_z"] = (df["n_up"] - df["n_up"].rolling(w).mean()) / df["n_up"].rolling(
        w
    ).std().clip(0.01)
    df["spread"] = df["prem_q75"] - df["prem_q25"]
    df["spread_z"] = (df["spread"] - df["spread"].rolling(w).mean()) / df[
        "spread"
    ].rolling(w).std().clip(0.01)
    df["prem_accel"] = df["prem"].diff()  # 加速度

    # 复合分: 温暖时溢价率高+涨停多+分歧小+加速 → 正分
    df["sentiment_composite"] = (
        0.35 * df["prem_z"].fillna(0)
        + 0.25 * df["n_up_z"].fillna(0)
        - 0.15 * df["spread_z"].fillna(0)
        + 0.25
        * df["prem_accel"].fillna(0)
        / df["prem"].rolling(w).std().clip(0.01).fillna(1)
    )

    return df


# ====================================================================
# 多方法 Regime 分类
# ====================================================================


def classify_regime_zscore(daily: pd.DataFrame) -> pd.Series:
    """Z-score 方法: 用 composite sentiment 分位数分 5 类。"""
    s = daily["sentiment_composite"].copy()
    q = [0.15, 0.35, 0.65, 0.85]
    bins = [-np.inf] + [s.quantile(p) for p in q] + [np.inf]
    labels = ["冰点", "偏低", "常态", "偏高", "高潮"]
    return pd.cut(s, bins=bins, labels=labels).astype(str)


def classify_regime_quantile(daily: pd.DataFrame) -> pd.Series:
    """分位数方法: premium 的分位数分 5 类（与现有实验保持一致用于对比）。"""
    q = [0.15, 0.35, 0.65, 0.85]
    s = daily["prem"].rolling(5).mean().fillna(daily["prem"])
    bins = [-np.inf] + [s.quantile(p) for p in q] + [np.inf]
    labels = ["冰点", "偏低", "常态", "偏高", "高潮"]
    return pd.cut(s, bins=bins, labels=labels).astype(str)


def classify_regime_gmm(daily: pd.DataFrame) -> pd.Series:
    """GMM 方法: 用溢价率+涨停数+复合分做 5 类。"""
    features = daily[["prem", "n_up", "sentiment_composite"]].dropna()
    X = (features - features.mean()) / features.std().clip(0.01)
    gmm = GaussianMixture(n_components=5, random_state=42, n_init=5)
    labels = gmm.fit_predict(X)

    # Map GMM labels to regime names by ordering by sentiment_composite mean
    order = X.groupby(labels)["sentiment_composite"].mean().sort_values().index
    label_to_regime = {old: new for new, old in enumerate(order)}
    ordered = pd.Series(labels, index=features.index).map(label_to_regime)

    regime_names = {0: "冰点", 1: "偏低", 2: "常态", 3: "偏高", 4: "高潮"}
    result = pd.Series(index=daily.index, dtype=str)
    result.loc[features.index] = ordered.map(regime_names).values
    return result.fillna("常态")


def compute_regime_with_method(
    daily: pd.DataFrame, method: str = "zscore"
) -> pd.DataFrame:
    """用指定方法计算 regime 并添加到 dataframe。"""
    df = daily.copy()
    if method == "zscore":
        df["regime"] = classify_regime_zscore(df)
    elif method == "quantile":
        df["regime"] = classify_regime_quantile(df)
    elif method == "gmm":
        df["regime"] = classify_regime_gmm(df)
    else:
        raise ValueError(f"Unknown method: {method}")
    return df


# ====================================================================
# 兑现链检验 (Realization Chain)
# ====================================================================


def test_chain_link(
    daily: pd.DataFrame,
    x_col: str,
    y_col: str,
    lag: int = 1,
    label: str = "",
) -> dict[str, Any]:
    """测试兑现链中的一环: x(t) → y(t+lag)

    返回: {pearson_r, p_value, spearman_r, direction_accuracy, n, verdict}
    """
    x = daily[x_col].values
    y = daily[y_col].shift(-lag).values
    mask = ~(np.isnan(x) | np.isnan(y))
    x_c, y_c = x[mask], y[mask]
    n = len(x_c)

    if n < 10:
        return {"n": n, "verdict": f"样本不足 (n={n})"}

    # Pearson
    pr, pp = stats.pearsonr(x_c, y_c)
    # Spearman
    sr, _sp = stats.spearmanr(x_c, y_c)
    # Direction accuracy
    x_dir = np.sign(x_c - np.median(x_c))
    y_dir = np.sign(y_c - np.median(y_c))
    da = np.mean(x_dir == y_dir) if np.std(x_dir) > 0 else 0.5

    verdict = "✅" if pp < 0.05 else ("⚠️" if pp < 0.10 else "❌")
    return {
        "label": label,
        "pearson_r": round(pr, 4),
        "p_value": round(pp, 6),
        "spearman_r": round(sr, 4),
        "direction_accuracy": round(da, 4),
        "n": n,
        "verdict": verdict,
    }


def test_full_chain(daily: pd.DataFrame) -> dict[str, Any]:
    """测试完整的兑现链: 溢价率 → 涨停数 → 溢价率 → 涨停数

    链 1: prem(t) → n_up(t+1) → prem(t+2)
    链 2: prem(t) → prem(t+1) → n_up(t+2)
    链 3: n_up(t) → prem(t+1) → n_up(t+2)
    """
    daily = daily.dropna(subset=["prem", "n_up"])

    results = {}

    # 单环
    results["L1_prem_to_next_prem"] = test_chain_link(
        daily, "prem", "prem", lag=1, label="溢价率(t) → 溢价率(t+1)"
    )
    results["L2_prem_to_next_nup"] = test_chain_link(
        daily, "prem", "n_up", lag=1, label="溢价率(t) → 涨停数(t+1)"
    )
    results["L3_nup_to_next_prem"] = test_chain_link(
        daily, "n_up", "prem", lag=1, label="涨停数(t) → 溢价率(t+1)"
    )

    # 跨期
    results["L4_prem_to_nup_lag2"] = test_chain_link(
        daily, "prem", "n_up", lag=2, label="溢价率(t) → 涨停数(t+2)"
    )
    results["L5_nup_to_prem_lag2"] = test_chain_link(
        daily, "n_up", "prem", lag=2, label="涨停数(t) → 溢价率(t+2)"
    )

    # 加速度链
    daily["prem_accel"] = daily["prem"].diff()
    daily["n_up_accel"] = daily["n_up"].diff()
    results["L6_accel_to_next_nup"] = test_chain_link(
        daily, "prem_accel", "n_up", lag=1, label="溢价率加速度(t) → 涨停数(t+1)"
    )
    results["L7_nup_accel_to_next_prem"] = test_chain_link(
        daily, "n_up_accel", "prem", lag=1, label="涨停数加速度(t) → 溢价率(t+1)"
    )

    return results


# ====================================================================
# Regime 择时能力检验 (H4 改进版)
# ====================================================================


def test_regime_timing(
    daily: pd.DataFrame,
    method_name: str = "",
    regime_col: str = "regime",
) -> dict[str, Any]:
    """检验 regime 对次日溢价率的预测能力。

    要求: 不同 regime 下 next_prem 的均值有显著差异。
    """
    df = daily.dropna(subset=["prem", regime_col]).copy()
    df["next_prem"] = df["prem"].shift(-1)

    stats_by_regime = {}
    regime_order = ["冰点", "偏低", "常态", "偏高", "高潮"]
    for r in regime_order:
        sub = df[df[regime_col] == r]
        if len(sub) < 5:
            continue
        stats_by_regime[r] = {
            "n_days": len(sub),
            "next_prem_mean": round(sub["next_prem"].mean(), 4),
            "next_prem_std": round(sub["next_prem"].std(), 4),
            "win_rate": round((sub["next_prem"] > 0).mean(), 4),
        }

    # HEAT vs COLD spread: 高潮 vs 冰点
    heat_stats = stats_by_regime.get("高潮", {})
    cold_stats = stats_by_regime.get("冰点", {})

    if heat_stats.get("n_days", 0) > 5 and cold_stats.get("n_days", 0) > 5:
        h = df[df[regime_col] == "高潮"]["next_prem"].dropna()
        c = df[df[regime_col] == "冰点"]["next_prem"].dropna()
        if len(h) > 5 and len(c) > 5:
            _mw_stat, mw_p = stats.mannwhitneyu(h, c, alternative="two-sided")
            spread = heat_stats["next_prem_mean"] - cold_stats["next_prem_mean"]

            # ANOVA
            groups = [
                df[df[regime_col] == r]["next_prem"].dropna().values
                for r in regime_order
                if r in df[regime_col].unique() and len(df[df[regime_col] == r]) >= 5
            ]
            anova_p = 1.0
            if len(groups) >= 2:
                _f_stat, anova_p = stats.f_oneway(*groups)

            verdict = "✅" if mw_p < 0.05 else ("⚠️" if spread > 0.15 else "❌")
        else:
            spread = 0.0
            mw_p = 1.0
            anova_p = 1.0
            verdict = "❌ 数据不足"
    else:
        spread = 0.0
        mw_p = 1.0
        anova_p = 1.0
        verdict = "❌ 无法计算"

    return {
        "method": method_name,
        "spread_heat_vs_ice": round(spread, 4),
        "mw_p_value": round(mw_p, 6),
        "anova_p_value": round(anova_p, 6),
        "stats_by_regime": stats_by_regime,
        "verdict": verdict,
    }


# ====================================================================
# 条件化动量检验 (H5 改进版)
# ====================================================================


def test_regime_conditional_momentum(
    daily: pd.DataFrame,
    method_name: str = "",
    regime_col: str = "regime",
) -> dict[str, Any]:
    """检验 regime 条件化后溢价率动量是否增强。

    vs 全样本的 Lag-1 相关性。
    """
    df = daily.dropna(subset=["prem", regime_col]).copy()

    # 全样本溢价率动量
    x_all = df["prem"].values[:-1]
    y_all = df["prem"].values[1:]
    r_all, p_all = stats.pearsonr(x_all, y_all)

    regime_order = ["冰点", "偏低", "常态", "偏高", "高潮"]
    regime_stats = {}
    for r in regime_order:
        sub = df[df[regime_col] == r]
        if len(sub) < 10:
            continue
        prem = sub["prem"].values
        x = prem[:-1]
        y = prem[1:]
        if len(x) < 5:
            continue
        rr, pp = stats.pearsonr(x, y)
        regime_stats[r] = {
            "n": len(x),
            "lag1_r": round(rr, 4),
            "p_value": round(pp, 6),
            "significant": pp < 0.05,
        }

    return {
        "method": method_name,
        "full_sample": {"lag1_r": round(r_all, 4), "p_value": round(p_all, 6)},
        "regime_conditional": regime_stats,
    }


# ====================================================================
# Regime 切换的事件分析
# ====================================================================


def analyze_regime_transitions(
    daily: pd.DataFrame, regime_col: str = "regime"
) -> dict[str, Any]:
    """分析 regime 切换前后的溢价率变化。

    事件: regime 从偏低→偏高（回暖） or 偏高→偏低（降温）
    事件窗: [-5, +5] 交易日的溢价率
    """
    df = daily.dropna(subset=["prem", regime_col]).reset_index(drop=True)
    regimes = df[regime_col].values
    prem = df["prem"].values
    W = 5

    events_warming = []  # 回暖：冰点→升温 or 偏低→偏高
    events_cooling = []  # 降温：高潮→降温 or 偏高→偏低

    for i in range(W, len(regimes) - W):
        if regimes[i - 1] in ("冰点", "偏低") and regimes[i] in ("偏高", "高潮"):
            events_warming.append(i)
        if regimes[i - 1] in ("偏高", "高潮") and regimes[i] in ("偏低", "冰点"):
            events_cooling.append(i)

    def gather(arr: list[int], window: int = 5) -> pd.DataFrame:
        if len(arr) == 0:
            return pd.DataFrame()
        rows = []
        for idx in arr:
            start = max(0, idx - window)
            end = min(len(prem), idx + window + 1)
            for t in range(start, end):
                rows.append({"t": t - idx, "prem": prem[t], "event_idx": idx})
        return pd.DataFrame(rows)

    warm_df = gather(events_warming)
    cool_df = gather(events_cooling)

    def agg_events(ev_df: pd.DataFrame) -> dict:
        if ev_df.empty:
            return {"n_events": 0}
        cross = ev_df.groupby("t")["prem"].agg(["mean", "std", "count"]).reset_index()
        return {
            "n_events": ev_df["event_idx"].nunique(),
            "pre_event_mean": round(cross[cross["t"] < 0]["mean"].mean(), 4)
            if len(cross[cross["t"] < 0]) > 0
            else None,
            "post_event_mean": round(cross[cross["t"] >= 0]["mean"].mean(), 4)
            if len(cross[cross["t"] >= 0]) > 0
            else None,
            "lift": round(
                cross[cross["t"] >= 0]["mean"].mean()
                - cross[cross["t"] < 0]["mean"].mean(),
                4,
            )
            if len(cross[cross["t"] >= 0]) > 0 and len(cross[cross["t"] < 0]) > 0
            else None,
            "n_dates": len(cross),
            "curve": {
                str(int(r["t"])): round(r["mean"], 4) for _, r in cross.iterrows()
            },
        }

    return {
        "warming": agg_events(warm_df),
        "cooling": agg_events(cool_df),
    }


# ====================================================================
# 成本模拟
# ====================================================================


def simulate_signal_performance(
    daily: pd.DataFrame,
    signal_col: str = "prem",
    cost_bps: float = 20,
) -> dict[str, Any]:
    """模拟信号驱动的交易策略表现（简单版本）。

    信号: 溢价率的符号 → 做多/做空
    成本: 双向成本（开仓+平仓）
    收益: 信号方向 × 次日溢价率 - 成本
    """
    df = daily.dropna(subset=["prem", signal_col]).copy()
    df["next_prem"] = df["prem"].shift(-1)
    df = df.dropna(subset=["next_prem"])

    # 信号：信号列的中位数交叉
    signal_median = df[signal_col].median()
    df["signal"] = np.where(df[signal_col] > signal_median, 1, -1)

    # 无成本收益
    df["raw_return"] = df["signal"] * df["next_prem"] / 100  # 转为小数

    # 有成本收益（双边，每次信号切换算一次）
    df["signal_change"] = df["signal"].diff().abs() / 2  # 0 或 1
    df["cost"] = df["signal_change"] * cost_bps / 10000
    df["net_return"] = df["raw_return"] - df["cost"]

    # 聚合
    df = df.dropna(subset=["raw_return", "net_return"])

    n_trades = int(df["signal_change"].sum())
    raw_mean = df["raw_return"].mean()
    net_mean = df["net_return"].mean()
    raw_sharpe = (
        raw_mean / df["raw_return"].std() * np.sqrt(252)
        if df["raw_return"].std() > 0
        else 0
    )
    net_sharpe = (
        net_mean / df["net_return"].std() * np.sqrt(252)
        if df["net_return"].std() > 0
        else 0
    )
    win_rate = (df["net_return"] > 0).mean()

    t_stat, t_p = stats.ttest_1samp(df["net_return"], 0)

    return {
        "n_days": len(df),
        "n_trades": n_trades,
        "turnover_pct": round(n_trades / len(df) * 100, 2),
        "cost_bps": cost_bps,
        "raw_mean_return": round(raw_mean * 100, 4),
        "net_mean_return": round(net_mean * 100, 4),
        "raw_sharpe": round(raw_sharpe, 4),
        "net_sharpe": round(net_sharpe, 4),
        "net_win_rate": round(win_rate, 4),
        "net_t_stat": round(t_stat, 4),
        "net_p_value": round(t_p, 6),
        "net_significant": t_p < 0.05,
    }


# ====================================================================
# 主流程
# ====================================================================


def main() -> int:
    run_id = _run_id()
    output_dir = OUTPUT_BASE / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Run ID: {run_id}")
    logger.info(f"Output: {output_dir}")

    t0 = time.time()

    # 1. 数据加载
    con = duckdb.connect()
    daily = load_premium_series(con, start_year=START_YEAR)
    con.close()

    data_stats = {
        "n_days": len(daily),
        "date_range": f"{daily['date'].min().date()} ~ {daily['date'].max().date()}",
        "avg_n_up": round(daily["n_up"].mean(), 1),
        "avg_prem": round(daily["prem"].mean(), 2),
    }
    logger.info(f"Data: {data_stats}")

    # 2. 复合情绪评分
    daily = compute_composite_sentiment(daily)

    # 3. 多方法 regime 分类
    methods = {
        "zscore": ("复合 Z-score 方法", "regime"),
        "quantile": ("分位数方法（对照）", "regime_quantile"),
        "gmm": ("GMM 聚类方法", "regime_gmm"),
    }

    daily["regime"] = classify_regime_zscore(daily)
    daily["regime_quantile"] = classify_regime_quantile(daily)

    # GMM 需要完整的 feature 列
    gmm_valid = daily.dropna(subset=["prem", "n_up", "sentiment_composite"]).index
    gmm_regime = pd.Series(index=daily.index, dtype=str)
    gmm_regime.loc[gmm_valid] = classify_regime_gmm(daily.loc[gmm_valid])
    daily["regime_gmm"] = gmm_regime.fillna("常态")

    # 4. 兑现链检验
    logger.info("Testing realization chain...")
    chain_results = test_full_chain(daily)

    # 5. 多方法 regime 择时对比
    logger.info("Testing regime timing (3 methods)...")
    timing_results = {}
    for key, (desc, col) in methods.items():
        timing_results[key] = test_regime_timing(
            daily, method_name=desc, regime_col=col
        )
        logger.info(f"  {desc}: {timing_results[key]['verdict']}")

    # 6. 多方法条件化动量对比
    logger.info("Testing conditional momentum (3 methods)...")
    momentum_results = {}
    for key, (desc, col) in methods.items():
        momentum_results[key] = test_regime_conditional_momentum(
            daily, method_name=desc, regime_col=col
        )

    # 7. Regime 切换事件分析（用最佳方法）
    best_method = "zscore"  # 预设 zscore 为新方法
    event_results = analyze_regime_transitions(daily, regime_col="regime")

    # 8. 成本模拟
    logger.info("Simulating transaction costs...")
    cost_results = simulate_signal_performance(daily, signal_col="prem", cost_bps=20)
    cost_results_zscore = simulate_signal_performance(
        daily[["prem", "date", "sentiment_composite"]]
        .rename(columns={"sentiment_composite": "signal"})
        .copy(),
        signal_col="signal",
        cost_bps=20,
    )

    # 9. 报表
    elapsed = time.time() - t0

    def line(label: str, value: str = "") -> str:
        return f"| {label} | {value} |"

    lines = []
    lines.append("# 情绪周期深度验证实验报告")
    lines.append(f"\n> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"> Run ID: {run_id}")
    lines.append(f"> 耗时: {elapsed:.1f}s\n")

    lines.append("## 数据概览")
    lines.append(line("交易日数", str(data_stats["n_days"])))
    lines.append(line("日期范围", data_stats["date_range"]))
    lines.append(line("日均涨停数", str(data_stats["avg_n_up"])))
    lines.append(line("日均溢价率", f"{data_stats['avg_prem']}%\n"))

    lines.append("## H0: 溢价率动量（基线）")
    chain_l1 = chain_results.get("L1_prem_to_next_prem", {})
    lines.append(line("Lag-1 Pearson r", str(chain_l1.get("pearson_r", "N/A"))))
    lines.append(line("p-value", str(chain_l1.get("p_value", "N/A"))))
    lines.append(
        line("方向一致性", f"{chain_l1.get('direction_accuracy', 0) * 100:.1f}%")
    )
    lines.append(line("判定", chain_l1.get("verdict", "N/A") + "\n"))

    lines.append("## H1: 兑现链检验")
    for key in [
        "L1_prem_to_next_prem",
        "L2_prem_to_next_nup",
        "L3_nup_to_next_prem",
        "L4_prem_to_nup_lag2",
        "L5_nup_to_prem_lag2",
        "L6_accel_to_next_nup",
        "L7_nup_accel_to_next_prem",
    ]:
        r = chain_results.get(key, {})
        if r:
            lines.append(
                f"| **{r.get('label', key)}** | r={r.get('pearson_r')} p={r.get('p_value')} DA={r.get('direction_accuracy')} | {r.get('verdict')} |"
            )
    lines.append("")

    lines.append("## H2: 多方法 Regime 择时对比")
    lines.append("| 方法 | HEAT-ICE Spread | MW p-value | ANOVA p-value | 判定 |")
    lines.append("|------|----------------|-----------|---------------|------|")
    for key in ["zscore", "quantile", "gmm"]:
        r = timing_results.get(key, {})
        lines.append(
            f"| {r.get('method', key)} | {r.get('spread_heat_vs_ice')} | {r.get('mw_p_value')} | {r.get('anova_p_value')} | {r.get('verdict')} |"
        )
    lines.append("")

    # Z-score regime 详细分布
    zscore_timing = timing_results.get("zscore", {})
    lines.append("### Z-score 方法 Regime 分布")
    lines.append("| Regime | 天数 | 次日溢价均值 | 胜率 |")
    lines.append("|--------|------|-------------|------|")
    for r_name in ["冰点", "偏低", "常态", "偏高", "高潮"]:
        s = zscore_timing.get("stats_by_regime", {}).get(r_name, {})
        if s:
            lines.append(
                f"| {r_name} | {s['n_days']} | {s['next_prem_mean']}% | {s['win_rate'] * 100:.1f}% |"
            )
    lines.append("")

    lines.append("## H3: 多方法条件化动量对比")
    for key in ["zscore", "quantile", "gmm"]:
        r = momentum_results.get(key, {})
        lines.append(f"### {r.get('method', key)}")
        full = r.get("full_sample", {})
        lines.append(f"- 全样本: r={full.get('lag1_r')}, p={full.get('p_value')}")
        for r_name in ["冰点", "偏低", "常态", "偏高", "高潮"]:
            s = r.get("regime_conditional", {}).get(r_name, {})
            if s:
                mark = "✅" if s.get("significant") else "❌"
                lines.append(f"  - {r_name}: r={s['lag1_r']}, p={s['p_value']} {mark}")
        lines.append("")

    lines.append("## H4: Regime 切换事件分析")
    for ev_type in ["warming", "cooling"]:
        ev = event_results.get(ev_type, {})
        lines.append(f"### {'回暖' if ev_type == 'warming' else '降温'}")
        lines.append(f"- 事件数: {ev.get('n_events', 0)}")
        lines.append(f"- 事件前均值: {ev.get('pre_event_mean')}")
        lines.append(f"- 事件后均值: {ev.get('post_event_mean')}")
        lines.append(f"- 升降: {ev.get('lift')}")
        lines.append("")

    lines.append("## H5: 成本模拟（溢价率信号）")
    lines.append("| 指标 | 溢价率信号 | 复合情绪信号 |")
    lines.append("|------|-----------|-------------|")
    for metric in [
        "n_days",
        "n_trades",
        "turnover_pct",
        "raw_mean_return",
        "net_mean_return",
        "raw_sharpe",
        "net_sharpe",
        "net_win_rate",
        "net_p_value",
        "net_significant",
    ]:
        v1 = cost_results.get(metric, "N/A")
        v2 = cost_results_zscore.get(metric, "N/A")
        if isinstance(v1, float):
            v1 = f"{v1:.4f}" if not isinstance(v1, bool) else "✅" if v1 else "❌"
        if isinstance(v2, float):
            v2 = f"{v2:.4f}" if not isinstance(v2, bool) else "✅" if v2 else "❌"
        lines.append(f"| {metric} | {v1} | {v2} |")
    lines.append("")

    lines.append("## 综合判定")
    all_verdicts = []
    for key, r in chain_results.items():
        if "verdict" in r:
            all_verdicts.append(f"| {r.get('label', key)} | {r['verdict']} |")
    lines.extend(all_verdicts)
    all_verdicts_str = "\n".join(all_verdicts)

    # 综合通过率
    passed = sum(
        1
        for r in chain_results.values()
        if isinstance(r, dict) and r.get("verdict") == "✅"
    )
    total = sum(
        1
        for r in chain_results.values()
        if isinstance(r, dict) and r.get("verdict") in ("✅", "❌")
    )
    pct = passed / total * 100 if total > 0 else 0
    lines.append(f"\n- **兑现链通过率**: {passed}/{total} ({pct:.0f}%)")

    best_method_name = zscore_timing.get("method", "N/A")
    best_verdict = zscore_timing.get("verdict", "N/A")
    heat_spread = zscore_timing.get("spread_heat_vs_ice", 0)
    lines.append(
        f"- Regime 择时（{best_method_name}）: {best_verdict} (spread={heat_spread})"
    )

    net_sig = cost_results.get("net_significant", False)
    net_ret = cost_results.get("net_mean_return", 0)
    lines.append(
        f"- 成本后信号: {'✅ 显著' if net_sig else '❌ 不显著'} (net_return={net_ret}%)"
    )

    net_sig2 = cost_results_zscore.get("net_significant", False)
    net_ret2 = cost_results_zscore.get("net_mean_return", 0)
    lines.append(
        f"- 复合情绪信号成本后: {'✅ 显著' if net_sig2 else '❌ 不显著'} (net_return={net_ret2}%)"
    )

    overall = (
        "✅ 存在可交易机会"
        if (net_sig or net_sig2) and pct >= 50
        else "⚠️ 信号偏弱，需进一步迭代"
    )
    lines.append(f"\n### 总体结论: {overall}")

    report = "\n".join(lines)
    result = {
        "data_stats": {
            k: v for k, v in data_stats.items() if not isinstance(v, (pd.Timestamp,))
        }
        if isinstance(data_stats, dict)
        else data_stats,
        "chain_results": chain_results,
        "timing_results": timing_results,
        "momentum_results": momentum_results,
        "event_results": event_results,
        "cost_results": cost_results,
        "cost_results_zscore": cost_results_zscore,
        "elapsed_seconds": round(elapsed, 1),
        "overall_verdict": overall,
    }

    # 写入
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    with open(output_dir / "result.json", "w") as f:
        # Convert non-serializable types
        def ser(obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, (np.bool_,)):
                return bool(obj)
            if isinstance(obj, pd.Timestamp):
                return str(obj)
            return obj

        json.dump(result, f, default=ser, ensure_ascii=False, indent=2)

    manifest = {
        "run_id": run_id,
        "command": "python scripts/sentiment_cycle_deep_validation.py",
        "exit_code": 0,
        "timestamp": datetime.now().isoformat(),
        "elapsed_seconds": round(elapsed, 1),
        "git_sha": os.popen("git rev-parse HEAD 2>/dev/null").read().strip()
        or "unknown",
    }
    with open(output_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(report)
    logger.info(f"Done. Output: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
