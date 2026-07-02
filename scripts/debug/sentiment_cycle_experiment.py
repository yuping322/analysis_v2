#!/usr/bin/env python3
"""
情绪周期（连板/打板）溢价率传导链验证实验

验证核心假设：
  H1 - 溢价率动量：昨日涨停今表现的平均涨跌幅（溢价率）具有1日自相关性
  H2 - 情绪传导链：溢价率 → 次日涨停强度（涨停家数、封板资金）
  H3 - 封板质量领先：今日封板质量（封板资金、炸板率）预测次日溢价
  H4 - 情绪状态识别：可以划分冰点→发酵→高潮→退潮的周期状态

数据来源：AKShare stock_zt_pool_em / stock_zt_pool_previous_em (东方财富)
输出：data_cache/temp/research/sentiment_cycle_experiment_{timestamp}/
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import akshare as ak
import numpy as np
import pandas as pd
from scipy import stats

# ─── Project path ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ─── Config ────────────────────────────────────────────────────────────
# Number of trading days to fetch (approximately 4 months if 90 days)
NUM_TRADING_DAYS = 90
# Parallel workers for API calls
MAX_WORKERS = 4
# Date range
END_DATE = datetime.now()
START_DATE = END_DATE - timedelta(days=NUM_TRADING_DAYS * 1.5)  # buffer for non-trading days

# Output
OUTPUT_DIR = (
    PROJECT_ROOT
    / "data_cache"
    / "temp"
    / "research"
    / f"sentiment_cycle_{END_DATE.strftime('%Y%m%d_%H%M%S')}"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# 1. Data fetching
# ═══════════════════════════════════════════════════════════════════════


def get_trading_calendar() -> list[str]:
    """Fetch trading calendar from AKShare and return list of trading dates."""
    try:
        df = ak.tool_trade_date_hist_sina()
        df = df[df["trade_date"] <= END_DATE.strftime("%Y-%m-%d")]
        df = df[df["trade_date"] >= START_DATE.strftime("%Y-%m-%d")]
        df = df.sort_values("trade_date", ascending=False)
        dates = df["trade_date"].dt.strftime("%Y%m%d").tolist()
        logger.info(f"Trading calendar: {len(dates)} trading days from {dates[-1]} to {dates[0]}")
        return dates
    except Exception as e:
        logger.warning(f"Could not get trading calendar, falling back to daily iteration: {e}")
        # Fallback: simple daily iteration with weekend check
        dates: list[str] = []
        d = END_DATE
        while d >= START_DATE:
            if d.weekday() < 5:
                dates.append(d.strftime("%Y%m%d"))
            d -= timedelta(days=1)
        return dates


def fetch_limit_pool_data(date_str: str) -> dict[str, Any]:
    """Fetch all limit-up/limit-down data for a single date.

    Returns dict with:
      - date: str
      - today_pool: DataFrame (今日涨停)
      - previous_pool: DataFrame (昨日涨停今表现)
      - strong_pool: DataFrame (强势股)
      - zbgc_pool: DataFrame (炸板)
      - success: bool
    """
    result: dict[str, Any] = {"date": date_str, "success": False}

    try:
        fmt = date_str  # already YYYYMMDD

        # 今日涨停池
        today = ak.stock_zt_pool_em(date=fmt)
        if today is not None and not today.empty:
            result["today_count"] = len(today)
            cols_t = {"涨跌幅": "pct_chg", "封板资金": "limit_amt", "连板数": "limit_cnt",
                      "炸板次数": "break_cnt", "首次封板时间": "first_time", "最后封板时间": "last_time"}
            today = today.rename(columns={k: v for k, v in cols_t.items() if k in today.columns})
            result["today_pool"] = today
        else:
            result["today_pool"] = pd.DataFrame()
            result["today_count"] = 0

        # 昨日涨停今表现（溢价率）
        prev = ak.stock_zt_pool_previous_em(date=fmt)
        if prev is not None and not prev.empty:
            result["previous_count"] = len(prev)
            cols_p = {"涨跌幅": "pct_chg", "昨日连板数": "y_limit_cnt",
                      "昨日封板时间": "y_first_time"}
            prev = prev.rename(columns={k: v for k, v in cols_p.items() if k in prev.columns})
            result["previous_pool"] = prev
        else:
            result["previous_pool"] = pd.DataFrame()
            result["previous_count"] = 0

        # 强势股池（连板股）
        try:
            strong = ak.stock_zt_pool_strong_em(date=fmt)
            if strong is not None and not strong.empty:
                result["strong_count"] = len(strong)
                cols_s = {"涨跌幅": "pct_chg", "连板数": "limit_cnt", "封板资金": "limit_amt"}
                strong = strong.rename(columns={k: v for k, v in cols_s.items() if k in strong.columns})
                result["strong_pool"] = strong
            else:
                result["strong_count"] = 0
                result["strong_pool"] = pd.DataFrame()
        except Exception:
            result["strong_count"] = 0
            result["strong_pool"] = pd.DataFrame()

        # 炸板池
        try:
            zbgc = ak.stock_zt_pool_zbgc_em(date=fmt)
            if zbgc is not None and not zbgc.empty:
                result["zbgc_count"] = len(zbgc)
                result["zbgc_pool"] = zbgc
            else:
                result["zbgc_count"] = 0
                result["zbgc_pool"] = pd.DataFrame()
        except Exception:
            result["zbgc_count"] = 0
            result["zbgc_pool"] = pd.DataFrame()

        result["success"] = True

    except Exception as e:
        logger.warning(f"Error fetching {date_str}: {e}")
        result["today_pool"] = pd.DataFrame()
        result["previous_pool"] = pd.DataFrame()
        result["strong_pool"] = pd.DataFrame()
        result["zbgc_pool"] = pd.DataFrame()

    return result


def _pack_df_for_cache(df: pd.DataFrame | None) -> pd.DataFrame:
    """Return empty DataFrame if None."""
    return df if df is not None else pd.DataFrame()


# ═══════════════════════════════════════════════════════════════════════
# 2. Metric computation
# ═══════════════════════════════════════════════════════════════════════


def compute_daily_metrics(day_result: dict[str, Any]) -> dict[str, Any]:
    """Compute aggregate metrics for a single day from raw pool data.

    Returns dict with scalar metrics for this trading day.
    """
    date_str = day_result["date"]
    metrics: dict[str, Any] = {"date": date_str}

    # ── Today's limit-up pool metrics ──
    today = day_result.get("today_pool", pd.DataFrame())
    if today is not None and not today.empty:
        metrics["today_count"] = len(today)
        # Average limit amount (封板资金)
        if "limit_amt" in today.columns:
            metrics["mean_limit_amt"] = float(today["limit_amt"].dropna().mean())
            metrics["median_limit_amt"] = float(today["limit_amt"].dropna().median())
        # Distribution of consecutive limit-ups
        if "limit_cnt" in today.columns:
            metrics["max_limit_cnt"] = int(today["limit_cnt"].max())
            metrics["mean_limit_cnt"] = float(today["limit_cnt"].dropna().mean())
            metrics["cnt_gt_3"] = int((today["limit_cnt"] >= 3).sum())  # 高位连板数
            metrics["cnt_gt_5"] = int((today["limit_cnt"] >= 5).sum())  # 妖股数
            metrics["cnt_1"] = int((today["limit_cnt"] == 1).sum())  # 首板
            metrics["cnt_2"] = int((today["limit_cnt"] == 2).sum())  # 二板
        # Breakdown count
        if "break_cnt" in today.columns:
            metrics["mean_break_cnt"] = float(today["break_cnt"].dropna().mean())
            metrics["total_break_cnt"] = int(today["break_cnt"].dropna().sum())
            metrics["break_stock_cnt"] = int((today["break_cnt"] > 1).sum())  # 炸板过股票
        # Change distribution
        if "pct_chg" in today.columns:
            metrics["mean_pct_chg"] = float(today["pct_chg"].dropna().mean())
    else:
        metrics["today_count"] = 0
        metrics["max_limit_cnt"] = 0

    # ── Premium rate metrics (昨日涨停今表现) ──
    prev = day_result.get("previous_pool", pd.DataFrame())
    if prev is not None and not prev.empty:
        metrics["prev_count"] = len(prev)
        if "pct_chg" in prev.columns:
            pct = prev["pct_chg"].dropna()
            metrics["mean_premium_rate"] = float(pct.mean())
            metrics["median_premium_rate"] = float(pct.median())
            metrics["std_premium_rate"] = float(pct.std())
            metrics["neg_premium_pct"] = float((pct < 0).sum() / len(pct))  # 亏钱效应比例
            metrics["pos_premium_pct"] = float((pct > 0).sum() / len(pct))  # 赚钱效应比例
            metrics["max_premium"] = float(pct.max())
            metrics["min_premium"] = float(pct.min())
        if "y_limit_cnt" in prev.columns:
            metrics["prev_mean_y_cnt"] = float(prev["y_limit_cnt"].dropna().mean())
            metrics["prev_max_y_cnt"] = int(prev["y_limit_cnt"].max())
    else:
        metrics["prev_count"] = 0

    # ── Strong pool metrics (强势/连板) ──
    strong = day_result.get("strong_pool", pd.DataFrame())
    if strong is not None and not strong.empty:
        metrics["strong_count"] = len(strong)
    else:
        metrics["strong_count"] = 0

    # ── 炸板 metrics ──
    zbgc = day_result.get("zbgc_pool", pd.DataFrame())
    total_zt = metrics.get("today_count", 0)
    zb_count = len(zbgc) if zbgc is not None else 0
    metrics["zbgc_count"] = zb_count
    total = total_zt + zb_count
    metrics["break_rate"] = float(zb_count / total) if total > 0 else 0.0  # 炸板率

    return metrics


# ═══════════════════════════════════════════════════════════════════════
# 3. Hypothesis testing
# ═══════════════════════════════════════════════════════════════════════


def compute_correlations(
    df_metrics: pd.DataFrame, lag: int = 1
) -> dict[str, dict[str, float]]:
    """Compute time-series correlations between key metrics.

    Tests:
      - Auto-correlation of premium_rate at lag `lag`
      - Premium rate (t) → limit-up activity (t+lag)
      - Limit quality (t) → premium rate (t+lag)
    """
    results: dict[str, dict[str, float]] = {}

    df = df_metrics.sort_values("date").reset_index(drop=True)
    cols = [
        "mean_premium_rate", "today_count", "mean_limit_amt",
        "max_limit_cnt", "break_rate", "mean_limit_cnt",
        "neg_premium_pct", "pos_premium_pct",
    ]
    available = [c for c in cols if c in df.columns]

    for col in available:
        series = df[col].dropna()
        if len(series) < 10:
            continue
        corr_results: dict[str, float] = {}

        # Auto-correlation
        if len(series) > lag + 5:
            with np.errstate(invalid="ignore"):
                ac, ap = stats.pearsonr(series.values[lag:], series.values[:-lag])
            corr_results[f"autocorr_{lag}"] = float(ac) if not np.isnan(ac) else 0.0
            corr_results[f"autocorr_{lag}_p"] = float(ap) if not np.isnan(ap) else 1.0

            # Rank correlation
            rc, rp = stats.spearmanr(series.values[lag:], series.values[:-lag])
            corr_results[f"autocorr_{lag}_spearman"] = float(rc) if not np.isnan(rc) else 0.0

        results[f"auto_{col}"] = corr_results

    # Cross-correlations between premium_rate and other metrics
    if "mean_premium_rate" in available:
        pr = df["mean_premium_rate"].dropna().values
        lag_vars = ["today_count", "mean_limit_amt", "max_limit_cnt", "break_rate", "mean_limit_cnt"]

        for lv in lag_vars:
            if lv not in available:
                continue
            cr = df[lv].dropna().values
            # Ensure alignment
            min_len = min(len(pr), len(cr))
            if min_len < 10:
                continue

            # Premium rate (t) → Metric (t)
            with np.errstate(invalid="ignore"):
                r1, p1 = stats.pearsonr(pr[:min_len], cr[:min_len])
            results[f"corr_premium_{lv}_concurrent"] = {
                "r": float(r1) if not np.isnan(r1) else 0.0,
                "p": float(p1) if not np.isnan(p1) else 1.0,
            }

            # Premium rate (t) → Metric (t+1)
            if min_len > lag + 5:
                with np.errstate(invalid="ignore"):
                    r2, p2 = stats.pearsonr(pr[:min_len - lag], cr[lag:min_len])
                results[f"corr_premium_{lv}_lead{lag}"] = {
                    "r": float(r2) if not np.isnan(r2) else 0.0,
                    "p": float(p2) if not np.isnan(p2) else 1.0,
                }

    return results


def classify_sentiment_regime(
    df_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Classify each day into a sentiment regime.

    Uses a rules-based approach:
      1. Premium rate quantile
      2. Today's limit-up count quantile
      3. Max consecutive limit-up count

    States: 冰点(Freeze) → 回暖(Warming) → 发酵(Ferment) → 高潮(Peak) → 退潮(Ebb)

    Returns df with added 'regime' and 'regime_label' columns.
    """
    df = df_metrics.sort_values("date").reset_index(drop=True).copy()

    if "mean_premium_rate" not in df.columns or "today_count" not in df.columns:
        df["regime"] = 2  # neutral
        df["regime_label"] = "未知"
        return df

    # Score-based regime classification
    df["premium_score"] = pd.qcut(
        df["mean_premium_rate"].rank(method="first"), q=5, labels=False, duplicates="drop"
    )
    df["count_score"] = pd.qcut(
        df["today_count"].rank(method="first"), q=5, labels=False, duplicates="drop"
    )
    df["height_score"] = 0
    if "max_limit_cnt" in df.columns:
        df["height_score"] = pd.qcut(
            df["max_limit_cnt"].rank(method="first"), q=5, labels=False, duplicates="drop"
        )

    df["composite_score"] = (
        df["premium_score"].fillna(2)
        + df["count_score"].fillna(2)
        + df["height_score"].fillna(2)
    )

    # Normalize composite score to 0-4
    max_s = df["composite_score"].max()
    min_s = df["composite_score"].min()
    if max_s > min_s:
        df["regime"] = ((df["composite_score"] - min_s) / (max_s - min_s) * 4).round().astype(int)
    else:
        df["regime"] = 2

    df["regime_label"] = df["regime"].map({
        0: "冰点(Freeze)",
        1: "回暖(Warming)",
        2: "发酵(Ferment)",
        3: "高潮(Peak)",
        4: "退潮(Ebb)",
    })

    return df


# ═══════════════════════════════════════════════════════════════════════
# 4. Reporting
# ═══════════════════════════════════════════════════════════════════════


def generate_report(
    df_metrics: pd.DataFrame,
    df_metrics_full: pd.DataFrame,
    corr_results: dict,
    timing: dict,
) -> str:
    """Generate markdown report from experimental results."""
    lines: list[str] = []

    lines.append("# 情绪周期（连板/打板）溢价率传导链验证报告\n")
    lines.append(f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    lines.append(f"> 数据范围: {df_metrics['date'].min()} ~ {df_metrics['date'].max()}")
    lines.append(f" | 交易日: {len(df_metrics)}")
    lines.append(f" | 数据拉取耗时: {timing.get('fetch_seconds', 0):.1f}s\n")

    # ── Summary ──
    lines.append("## 一、数据总览\n")
    lines.append(f"| 指标 | 值 |")
    lines.append(f"|------|-----|")
    latest = df_metrics.iloc[-1] if len(df_metrics) > 0 else {}
    mean_premium = df_metrics["mean_premium_rate"].mean() if "mean_premium_rate" in df_metrics else 0
    lines.append(f"| 日均涨停家数 | {df_metrics['today_count'].mean():.1f} |")
    lines.append(f"| 日均溢价率(均值) | {mean_premium:.3f}% |")
    if "max_limit_cnt" in df_metrics:
        lines.append(f"| 日均最高连板 | {df_metrics['max_limit_cnt'].mean():.1f} |")
    if "break_rate" in df_metrics:
        lines.append(f"| 日均炸板率 | {df_metrics['break_rate'].mean():.2%} |")
    if "mean_limit_amt" in df_metrics:
        lines.append(f"| 日均封板资金均值 | {df_metrics['mean_limit_amt'].mean() / 1e8:.1f}亿 |")
    lines.append(f"| 数据日期 | {latest.get('date', 'N/A')} |")
    lines.append("")

    # ── Hypothesis 1: Premium Rate Momentum ──
    lines.append("## 二、假设验证\n")
    lines.append("### H1: 溢价率动量（自相关性）\n")
    lines.append("""
**原假设**: 昨日涨停今表现的平均涨跌幅（溢价率）具有正自相关性。
即今天赚钱效应好 → 明天赚钱效应大概率延续（动量效应）。
""")

    h1_metrics = {k: v for k, v in corr_results.items() if k.startswith("auto_")}
    if h1_metrics:
        lines.append("| 指标 | 1日自相关系数 | p值 | Spearman秩相关 |")
        lines.append("|------|-------------|-----|---------------|")
        for metric, vals in sorted(h1_metrics.items()):
            label = metric.replace("auto_", "").replace("mean_premium_rate", "溢价率")
            ac = vals.get("autocorr_1", 0)
            ap = vals.get("autocorr_1_p", 1)
            sp = vals.get("autocorr_1_spearman", 0)
            sig = "⭐ **显著**" if ap < 0.05 else "不显著"
            lines.append(f"| {label} | {ac:.4f} | {ap:.4f} ({sig}) | {sp:.4f} |")
    else:
        lines.append("*数据不足，无法计算*\n")
    lines.append("")

    # ── Hypothesis 2: Sentiment Conduction Chain ──
    lines.append("### H2: 情绪传导链（溢价率 → 次日涨停强度）\n")
    lines.append("""
**原假设**: 溢价率(t) 正向预测次日涨停家数(t+1)和封板质量(t+1)。
赚钱效应好 → 更多资金第二天打板。
""")

    h2_metrics = {k: v for k, v in corr_results.items() if "lead1" in k}
    if h2_metrics:
        lines.append("| 传导路径 | 相关系数 | p值 | 显著性 |")
        lines.append("|----------|---------|-----|-------|")
        for k, v in sorted(h2_metrics.items()):
            label = k.replace("corr_premium_", "").replace("_lead1", "")
            r_val = v.get("r", 0)
            p_val = v.get("p", 1)
            sig = "⭐" if p_val < 0.05 else ("❌" if p_val > 0.1 else "~弱")
            lines.append(f"| 溢价率 → {label} | {r_val:.4f} | {p_val:.4f} | {sig} |")
    else:
        lines.append("*数据不足，无法计算*\n")

    # Concurrent correlations
    h2b_metrics = {k: v for k, v in corr_results.items() if "concurrent" in k}
    if h2b_metrics:
        lines.append("\n**当日同期相关（截面）**:\n")
        lines.append("| 同期关系 | 相关系数 | p值 |")
        lines.append("|----------|---------|-----|")
        for k, v in sorted(h2b_metrics.items()):
            label = k.replace("corr_premium_", "").replace("_concurrent", "")
            r_val = v.get("r", 0)
            p_val = v.get("p", 1)
            lines.append(f"| 溢价率 ↔ {label} | {r_val:.4f} | {p_val:.4f} |")
    lines.append("")

    # ── Regime classification ──
    lines.append("## 三、情绪状态机（Regime 分类）\n")
    lines.append("""
基于溢价率均值和涨停家数百分位的综合评分，将每日划分为5个情绪状态：
0=冰点 1=回暖 2=发酵 3=高潮 4=退潮
""")

    if "regime_label" in df_metrics.columns:
        regime_counts = df_metrics["regime_label"].value_counts()
        lines.append("**各状态交易日分布**:\n")
        for regime, cnt in regime_counts.sort_index().items():
            pct = cnt / len(df_metrics) * 100
            lines.append(f"- **{regime}**: {cnt}天 ({pct:.1f}%)")
        lines.append("")

        # Regime transition matrix
        lines.append("**状态转移矩阵**:\n")
        df_r = df_metrics.sort_values("date")
        transitions = {}
        for i in range(1, len(df_r)):
            key = (df_r["regime"].iloc[i - 1], df_r["regime"].iloc[i])
            transitions[key] = transitions.get(key, 0) + 1

        lines.append("| 当前\\下一日 | 冰点(0) | 回暖(1) | 发酵(2) | 高潮(3) | 退潮(4) |")
        lines.append("|-----------|---------|---------|---------|---------|---------|")
        for r_from in range(5):
            row = [f"**{r_from}**"]
            for r_to in range(5):
                row.append(str(transitions.get((r_from, r_to), 0)))
            lines.append(" | ".join(row) + " |")
        lines.append("")

    # ── Regime-conditional premium dynamics ──
    if "regime" in df_metrics.columns and "mean_premium_rate" in df_metrics.columns:
        lines.append("**各状态下溢价率统计**:\n")
        lines.append("| 状态 | 均值 | 标准差 | 中位数 | 最小 | 最大 | 天数 |")
        lines.append("|------|------|--------|--------|------|------|------|")
        for regime in sorted(df_metrics["regime"].unique()):
            subset = df_metrics[df_metrics["regime"] == regime]["mean_premium_rate"].dropna()
            label = df_metrics[df_metrics["regime"] == regime]["regime_label"].iloc[0]
            if len(subset) > 0:
                lines.append(
                    f"| {label} | {subset.mean():.3f}% | {subset.std():.3f} | "
                    f"{subset.median():.3f}% | {subset.min():.3f}% | "
                    f"{subset.max():.3f}% | {len(subset)} |"
                )
        lines.append("")

    # ── Conclusion ──
    lines.append("## 四、结论\n")

    # Determine overall signal
    h1_passed = False
    if h1_metrics:
        premium_ac = h1_metrics.get("auto_mean_premium_rate", {}).get("autocorr_1_p", 1)
        h1_passed = premium_ac < 0.1

    h2_passed = False
    if h2_metrics:
        for k, v in h2_metrics.items():
            if v.get("p", 1) < 0.1:
                h2_passed = True
                break

    if h1_passed:
        lines.append("### ✅ H1: 溢价率动量 --- 验证通过\n")
        lines.append("溢价率具有可检测的正自相关性，今天赚钱效应能部分预测明天。情绪动量存在。\n")
    else:
        lines.append("### ❌ H1: 溢价率动量 --- 未通过\n")
        lines.append("溢价率自相关不显著。可能原因：样本量不足、市场状态切换太快、或价格发现已充分。\n")

    if h2_passed:
        lines.append("### ✅ H2: 情绪传导链 --- 验证通过\n")
        lines.append("溢价率对次日涨停活动有预测力。赚钱效应传导到打板资金的行为模式可被检测。\n")
    else:
        lines.append("### ❌ H2: 情绪传导链 --- 未通过\n")
        lines.append("溢价率未能显著预测次日涨停活动。传导链可能在更短的日内时间尺度发生。\n")

    lines.append("\n### 信号强度评分\n")

    signal_score = 0
    if h1_metrics:
        premium_ac_r = abs(h1_metrics.get("auto_mean_premium_rate", {}).get("autocorr_1", 0))
        if premium_ac_r > 0.3:
            signal_score += 2
        elif premium_ac_r > 0.15:
            signal_score += 1

    if h2_metrics:
        for k, v in h2_metrics.items():
            r_abs = abs(v.get("r", 0))
            if r_abs > 0.3:
                signal_score += 2
            elif r_abs > 0.15:
                signal_score += 1

    if signal_score >= 4:
        lines.append(f"**总分: {signal_score}/6** → ⭐⭐⭐ 强信号，值得深入挖掘\n")
        lines.append("""
建议下一步:
1. 扩大数据范围到2年以上，验证稳定性
2. 加入封板质量因子（S2），做Regime条件化选股
3. 构建基于溢价率动量的市场择时信号
4. 考虑S3题材扩散策略（龙头→补涨）
""")
    elif signal_score >= 2:
        lines.append(f"**总分: {signal_score}/6** → ⭐⭐ 中等信号，需要更多数据\n")
        lines.append("""
建议下一步:
1. 延长数据范围到1年以上
2. 检查不同市场环境下信号是否稳定
3. 考虑加入事件研究法（regime切换点CAR）
4. 可能需要调整溢价率计算方式（加权平均 vs 等权）
""")
    else:
        lines.append(f"**总分: {signal_score}/6** → ⭐ 弱信号，需要谨慎\n")
        lines.append("""
建议下一步:
1. 检查数据范围（可能处于特殊市场环境）
2. 尝试更短的预测窗口（日内数据）
3. 考虑转向S6确定性买盘方案（更稳健）
4. 或者深挖游资席位识别（S4）
""")

    # ── Raw data appendix ──
    lines.append("\n## 附录: 每日指标时序\n\n")
    lines.append("| 日期 | 涨停家数 | 平均溢价率% | 最高连板 | 炸板率 | 封板资金均值 | 状态 |")
    lines.append("|------|---------|------------|---------|-------|-------------|------|")
    for _, row in df_metrics_full.iterrows():
        d = row["date"]
        tc = row.get("today_count", 0)
        pr = row.get("mean_premium_rate", 0)
        ml = row.get("max_limit_cnt", 0)
        br = row.get("break_rate", 0)
        ma = row.get("mean_limit_amt", 0)
        rg = row.get("regime_label", "")
        ma_str = f"{ma / 1e8:.1f}亿" if not pd.isna(ma) else "N/A"
        lines.append(f"| {d} | {tc} | {pr:.2f}% | {ml} | {br:.1%} | {ma_str} | {rg} |")

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════
# 5. Main
# ═══════════════════════════════════════════════════════════════════════


def main() -> None:
    """Run the sentiment cycle experiment."""
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("情绪周期溢价率传导链验证实验")
    logger.info(f"数据范围: {START_DATE.strftime('%Y-%m-%d')} ~ {END_DATE.strftime('%Y-%m-%d')}")
    logger.info("=" * 60)

    # Step 1: Get trading days
    logger.info("[1/4] 获取交易日历...")
    all_dates = get_trading_calendar()
    if not all_dates:
        logger.error("No trading dates available!")
        return

    # Use only the first NUM_TRADING_DAYS dates
    dates = all_dates[:NUM_TRADING_DAYS]
    logger.info(f"  使用 {len(dates)} 个交易日 (从 {dates[-1]} 到 {dates[0]})")

    # Step 2: Fetch limit pool data for all dates
    logger.info("[2/4] 拉取涨停池数据...")
    day_results: list[dict[str, Any]] = []
    fetch_seconds = 0.0
    success_count = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        fut_map = {executor.submit(fetch_limit_pool_data, d): d for d in dates}
        for fut in as_completed(fut_map):
            d = fut_map[fut]
            try:
                result = fut.result()
                if result.get("success"):
                    success_count += 1
                else:
                    logger.warning(f"  ⚠ {d}: 数据获取失败")
                day_results.append(result)
            except Exception as e:
                logger.warning(f"  ⚠ {d}: Error — {e}")

    fetch_seconds = time.time() - t0
    logger.info(f"  成功: {success_count}/{len(dates)}, 耗时: {fetch_seconds:.1f}s")

    # Step 3: Compute metrics
    logger.info("[3/4] 计算每日指标...")
    all_metrics = [compute_daily_metrics(r) for r in day_results]
    df_metrics = pd.DataFrame([m for m in all_metrics if m.get("prev_count", 0) > 0 or m.get("today_count", 0) > 0])

    if df_metrics.empty:
        logger.error("No valid metrics computed!")
        return

    df_metrics = df_metrics.sort_values("date").reset_index(drop=True)
    logger.info(f"  有效数据: {len(df_metrics)} 个交易日")

    # Step 4: Run hypothesis tests
    logger.info("[4/4] 运行假设检验...")

    # Regime classification
    df_regime = classify_sentiment_regime(df_metrics)

    # Correlations - use only dates where both prev_count > 0 and today_count > 0
    df_corr = df_regime[df_regime["prev_count"] > 0].copy()
    corr_results = compute_correlations(df_corr, lag=1)

    # Also compute H3: limit quality → premium rate
    if "mean_limit_amt" in df_corr.columns and "mean_premium_rate" in df_corr.columns:
        ma = df_corr["mean_limit_amt"].dropna().values
        pr = df_corr["mean_premium_rate"].dropna().values
        min_len = min(len(ma), len(pr))
        if min_len > 10:
            # Lead: limit quality (t) → premium rate (t+1)
            with np.errstate(invalid="ignore"):
                r_quality, p_quality = stats.pearsonr(ma[:min_len - 1], pr[1:min_len])
            corr_results["H3_limit_amt_lead_premium"] = {
                "r": float(r_quality) if not np.isnan(r_quality) else 0.0,
                "p": float(p_quality) if not np.isnan(p_quality) else 1.0,
            }

            # Break rate (t) → premium rate (t+1)
            if "break_rate" in df_corr.columns:
                br = df_corr["break_rate"].dropna().values
                min_len2 = min(len(ma), len(pr), len(br))
                if min_len2 > 10:
                    with np.errstate(invalid="ignore"):
                        r_br, p_br = stats.pearsonr(br[:min_len2 - 1], pr[1:min_len2])
                    corr_results["H3_break_rate_lead_premium"] = {
                        "r": float(r_br) if not np.isnan(r_br) else 0.0,
                        "p": float(p_br) if not np.isnan(p_br) else 1.0,
                    }

    # Generate report
    timing = {"fetch_seconds": fetch_seconds}
    report = generate_report(df_metrics, df_regime, corr_results, timing)

    # Save output
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Report
    report_path = OUTPUT_DIR / "report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    logger.info(f"报告已保存: {report_path}")

    # Structured result (JSON)
    result_json = {
        "experiment": "sentiment_cycle",
        "run_at": datetime.now().isoformat(),
        "total_trading_days": len(df_metrics),
        "data_range": {"start": df_metrics["date"].min(), "end": df_metrics["date"].max()},
        "hypotheses": {},
    }

    for metric, vals in corr_results.items():
        if isinstance(vals, dict):
            for sub_k, sub_v in vals.items():
                if isinstance(sub_v, (int, float)):
                    result_json.setdefault("hypotheses", {}).setdefault(metric, {})[sub_k] = sub_v
                else:
                    result_json.setdefault("hypotheses", {}).setdefault(metric, {})[sub_k] = sub_v

    result_path = OUTPUT_DIR / "result.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result_json, f, ensure_ascii=False, indent=2, default=str)

    # Also save daily metrics CSV
    csv_path = OUTPUT_DIR / "daily_metrics.csv"
    df_regime.to_csv(csv_path, index=False, encoding="utf-8-sig")

    logger.info(f"结构化结果: {result_path}")
    logger.info(f"每日指标CSV: {csv_path}")

    total_time = time.time() - t0
    logger.info(f"\n{'=' * 60}")
    logger.info(f"实验完成! 总耗时: {total_time:.1f}s")
    logger.info(f"报告: {report_path}")
    logger.info(f"{'=' * 60}")

    # Print summary to stdout
    print("\n" + report.split("## 二、")[0])
    h1_section = report.split("### H1:")[1].split("###")[0] if "### H1:" in report else ""
    h2_section = report.split("### H2:")[1].split("###")[0] if "### H2:" in report else ""
    conc_section = report.split("## 四、")[1].split("## 附录")[0] if "## 四、" in report else ""
    print(h1_section)
    print(h2_section)
    print(conc_section)


if __name__ == "__main__":
    main()
