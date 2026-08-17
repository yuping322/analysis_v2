#!/usr/bin/env python3
"""
S2 — 封板质量领先溢价 (Seal Quality Leading Premium)

验证假设：当日涨停股票的封板质量（封板时间、连板数、开板次数、换手率）
能预测次日的溢价率（next-day return）。

核心验证:
  封板质量(t) → 溢价率(t+1)

数据来源:
  - data_cache/market_data/daily/limit_data/    涨停跌停明细（质量列在 2026-04-15~06-04 有值）
  - data_cache/market_data/daily/stock_daily/    日线行情（含涨跌幅）

用法:
  python scripts/s2_seal_quality_premium.py [--output-dir DIR]

输出:
  data_cache/temp/research/s2_seal_quality_{timestamp}_{runid}/
    ├── result.json    结构化指标
    ├── report.md      Markdown 报告
    └── manifest.json  run 元数据
"""

from __future__ import annotations

import argparse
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

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("s2_seal_quality")

# ── 路径常量 ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LIMIT_DATA = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "limit_data"
STOCK_DAILY = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"
OUTPUT_BASE = PROJECT_ROOT / "data_cache" / "temp" / "research"

RUN_DOMAIN = "research"

# 质量数据窗口（quality columns 有值的日期范围）
QUALITY_WINDOW_START = "2026-04-15"
QUALITY_WINDOW_END = "2026-06-04"


def _run_id() -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = os.urandom(3).hex()
    return f"s2_seal_quality_{ts}_{suffix}"


# ── 数据处理 ──────────────────────────────────────────────────────────────


def get_trading_calendar(con: duckdb.DuckDBPyConnection) -> list[str]:
    """从 stock_daily 提取全量交易日历（去重排序）。"""
    sd = STOCK_DAILY
    dates = con.execute(
        f"""
        SELECT DISTINCT date::VARCHAR as d
        FROM read_parquet('{sd}/*/data.parquet', union_by_name=True)
        ORDER BY d
    """
    ).fetchdf()
    return dates["d"].tolist()


def get_quality_stocks(
    con: duckdb.DuckDBPyConnection,
    start_date: str = QUALITY_WINDOW_START,
    end_date: str = QUALITY_WINDOW_END,
) -> pd.DataFrame:
    """
    从 limit_data 提取质量窗口内的涨停股票及质量指标。

    返回: DataFrame[
        date, symbol, limit_type,
        first_time, open_times, limit_times, turnover_rate, float_mkt_cap
    ]
    过滤: limit_type ∈ {'涨停', 'up'}，且质量列非空
    """
    ld = LIMIT_DATA
    records: list[dict[str, Any]] = []

    date_dirs = sorted(os.listdir(ld))
    for d in date_dirs:
        if not d.startswith("date="):
            continue
        date_str = d.replace("date=", "")
        if date_str < start_date or date_str > end_date:
            continue

        fp = os.path.join(ld, d, "data.parquet")
        if not os.path.isfile(fp):
            continue

        try:
            df = con.execute(
                f"""
                SELECT
                    '{date_str}'::VARCHAR as date,
                    symbol,
                    first_time::VARCHAR as first_time,
                    last_time::VARCHAR as last_time,
                    limit_times,
                    turnover_rate,
                    float_mkt_cap
                FROM read_parquet('{fp}')
                WHERE limit_type::VARCHAR IN ('涨停', 'up')
                  AND first_time IS NOT NULL AND first_time != ''
                  AND limit_times IS NOT NULL
                  AND turnover_rate IS NOT NULL
                  AND float_mkt_cap IS NOT NULL
                  AND float_mkt_cap > 0
                LIMIT 5000
            """
            ).fetchdf()
            if len(df) > 0:
                records.append(df)
        except Exception as e:
            logger.warning("跳过 %s: %s", date_str, e)
            continue

    if not records:
        return pd.DataFrame(
            columns=[
                "date",
                "symbol",
                "first_time",
                "last_time",
                "limit_times",
                "turnover_rate",
                "float_mkt_cap",
            ]
        )

    result = pd.concat(records, ignore_index=True)
    result["date"] = result["date"].astype(str)
    return result


def compute_quality_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    为每只股票计算封板质量得分。

    质量维度:
    1. 封板时间分 (first_time_score): 首次封板时间越早越好
       将 HHMMSS 转为距 9:25 的分钟数，越接近越好。
       format: 092500 = 9:25 → score 1.0 (最早, 集合竞价即封)
               093000 = 9:30 → 开盘秒封
               145700 = 14:57 → 尾盘偷袭 → score ≈ 0

    2. 开板次数分 (open_times_score): 不开板最好 (0 → 1.0)
       score = exp(-0.5 * open_times)

    3. 连板数分 (limit_times_score): 连板越多，市场认可度越高
       score = min(limit_times / 5, 1.0)

    4. 换手率分 (turnover_rate_score): 换手率越低，供应越紧
       score = 1 - min(turnover_rate / 0.2, 1.0)
       其中 turnover_rate 已经是百分比 (如 5.2 表示 5.2%)

    复合得分 = 等权平均
    """
    df = df.copy()

    # 1. 封板时间分
    def _first_time_to_minutes(ft: str) -> float:
        """将 HHMMSS 转为距 9:00 的分钟数。"""
        try:
            h = int(ft[:2])
            m = int(ft[2:4])
            s = int(ft[4:6])
            return (h - 9) * 60 + m + s / 60.0
        except (ValueError, IndexError):
            return np.nan

    def _first_time_score(minutes: float) -> float:
        """
        minutes 距 9:00 的分钟数。
        9:25 (call auction seal) → 25 min → score 1.0
        15:00 (market close) → 360 min → score 0.0
        """
        if np.isnan(minutes):
            return np.nan
        # Clip to [25, 360] → [1.0, 0.0]
        clipped = np.clip(minutes, 25, 360)
        return 1.0 - (clipped - 25) / (360 - 25)

    df["first_time_mins"] = df["first_time"].apply(_first_time_to_minutes)
    df["first_time_score"] = df["first_time_mins"].apply(_first_time_score)

    # 2. 开板次数分: 0 → 1.0, 1 → 0.61, 2 → 0.37, 3 → 0.22
    # open_times not available in data, default to 1.0
    df["open_times_score"] = 1.0

    # 3. 连板数分: 1板→0.2, 2板→0.4, ..., 5+板→1.0
    df["limit_times_score"] = (
        df["limit_times"].fillna(1).clip(1, 10).astype(float) / 6.0
    )
    df["limit_times_score"] = df["limit_times_score"].clip(0, 1.0)

    # 4. 换手率分: turnover_rate is already a percentage (e.g., 5.2 = 5.2%)
    # Lower turnover = tighter supply = better quality
    # Threshold: above 20% is very high
    tr = df["turnover_rate"].fillna(0).astype(float) / 100.0  # normalize to 0-1 scale
    df["turnover_rate_score"] = 1.0 - tr.clip(0, 0.2) / 0.2

    # 5. 流通市值对数（控制变量，不加入复合得分）
    df["log_mkt_cap"] = np.log(df["float_mkt_cap"].fillna(1e8).astype(float))

    # 复合得分 (等权)
    score_cols = ["first_time_score", "limit_times_score", "turnover_rate_score"]
    df["composite_quality"] = df[score_cols].mean(axis=1)

    return df


def get_next_day_batch(
    con: duckdb.DuckDBPyConnection,
    date_symbol_pairs: list[tuple[str, str, str]],
    trading_cal: list[str],
) -> dict[tuple[str, str], float]:
    """
    批量获取一批 (date, symbol) 对对应的下一个交易日涨跌幅。

    返回: {(date, symbol): change_pct}
    """
    if not date_symbol_pairs:
        return {}

    # 按日期组织
    date_to_symbols: dict[str, list[str]] = {}
    for d, symbol, _ in date_symbol_pairs:
        date_to_symbols.setdefault(d, []).append(symbol)

    # 构建 next_date 映射
    cal_set = set(trading_cal)
    date_to_next: dict[str, str] = {}
    for d in date_to_symbols:
        try:
            idx = trading_cal.index(d)
            if idx < len(trading_cal) - 1:
                date_to_next[d] = trading_cal[idx + 1]
        except ValueError:
            continue

    result: dict[tuple[str, str], float] = {}

    for date_str, symbols in date_to_symbols.items():
        next_date = date_to_next.get(date_str)
        if not next_date:
            continue

        # 批量查询
        placeholders = ", ".join(f"'{s}'" for s in symbols)
        sd = STOCK_DAILY
        try:
            df = con.execute(
                f"""
                SELECT symbol, change_pct
                FROM read_parquet('{sd}/date={next_date}/data.parquet',
                                  union_by_name=True)
                WHERE symbol IN ({placeholders})
                  AND change_pct IS NOT NULL
                  AND NOT isnan(change_pct)
            """
            ).fetchdf()
            for _, row in df.iterrows():
                result[(date_str, row["symbol"])] = float(row["change_pct"])
        except Exception as e:
            logger.warning("next_day %s -> %s: %s", date_str, next_date, e)
            continue

    return result


# ── 分层检验 ──────────────────────────────────────────────────────────────


def quintile_analysis(
    df: pd.DataFrame,
    next_day_prices: dict[tuple[str, str], float],
    score_col: str = "composite_quality",
    n_quantiles: int = 5,
) -> dict[str, Any]:
    """
    按质量得分分档，计算每组次日溢价率均值。

    返回: {
        "quantile_premiums": {Q1: mean, Q2: mean, ...},
        "monotonic_corr": 单调性 (Spearman rank correlation between quantile rank and premium),
        "q5_minus_q1": Q5(高质量) - Q1(低质量),
        "t_stat": t-statistic,
        "p_value": p-value,
        "anova_f": ANOVA F-statistic,
        ...
    }
    """
    # 为每个股票匹配次日涨跌幅
    df = df.copy()
    df["next_day_pct"] = df.apply(
        lambda r: next_day_prices.get((r["date"], r["symbol"]), np.nan),
        axis=1,
    )
    df_valid = df.dropna(subset=["next_day_pct"]).copy()

    if len(df_valid) < n_quantiles * 5:
        return {"error": f"insufficient data: {len(df_valid)} rows"}

    # 按日期分档：每天内按质量得分排序分位
    def _assign_quantile(group: pd.DataFrame) -> pd.Series:
        ranks = group[score_col].rank(method="first")
        n = len(ranks)
        if n < n_quantiles:
            return pd.Series(["Q1"] * n, index=ranks.index)
        bin_size = n / n_quantiles
        bins = np.floor((ranks - 1) / bin_size).astype(int).clip(0, n_quantiles - 1)
        return bins.map({i: f"Q{i + 1}" for i in range(n_quantiles)})

    df_valid["quantile"] = df_valid.groupby("date", group_keys=False).apply(
        _assign_quantile, include_groups=False
    )

    # 每组统计
    quantile_stats = df_valid.groupby("quantile", observed=True)["next_day_pct"].agg(
        ["mean", "median", "std", "count"]
    )
    quantile_stats = quantile_stats.reindex([f"Q{i + 1}" for i in range(n_quantiles)])

    # 单调性检验
    quantile_means = quantile_stats["mean"].values
    quantile_ranks = np.arange(1, n_quantiles + 1)
    valid_mask = ~np.isnan(quantile_means)
    mono_corr, mono_p = (
        stats.spearmanr(quantile_ranks[valid_mask], quantile_means[valid_mask])
        if valid_mask.sum() >= 3
        else (np.nan, np.nan)
    )

    # Q5 - Q1 差异检验
    q5_data = df_valid[df_valid["quantile"] == f"Q{n_quantiles}"]["next_day_pct"].values
    q1_data = df_valid[df_valid["quantile"] == "Q1"]["next_day_pct"].values

    if len(q5_data) > 1 and len(q1_data) > 1:
        t_stat, p_val = stats.ttest_ind(q5_data, q1_data, equal_var=False)
        # Cohen's d
        pooled_std = np.sqrt(
            (np.std(q5_data, ddof=1) ** 2 + np.std(q1_data, ddof=1) ** 2) / 2
        )
        cohens_d = (
            (np.mean(q5_data) - np.mean(q1_data)) / pooled_std if pooled_std > 0 else 0
        )
    else:
        t_stat, p_val, cohens_d = np.nan, np.nan, np.nan

    # ANOVA
    groups = [
        g["next_day_pct"].values for _, g in df_valid.groupby("quantile", observed=True)
    ]
    if all(len(g) > 1 for g in groups):
        f_stat, f_p = stats.f_oneway(*groups)
    else:
        f_stat, f_p = np.nan, np.nan

    # 高/低质量溢价差的时间序列
    daily_spread = (
        df_valid.groupby(["date", "quantile"], observed=True)["next_day_pct"]
        .mean()
        .unstack()
    )
    daily_spread["spread"] = daily_spread.get(f"Q{n_quantiles}", 0) - daily_spread.get(
        "Q1", 0
    )
    positive_spread_days = (daily_spread["spread"] > 0).sum()
    total_days = len(daily_spread)
    win_rate = positive_spread_days / total_days if total_days > 0 else 0

    return {
        "score_col": score_col,
        "n_quantiles": n_quantiles,
        "n_samples": {
            str(k): int(v["count"])
            for k, v in quantile_stats.iterrows()
            if not pd.isna(v["count"])
        },
        "quantile_premiums": {
            str(k): {
                "mean": float(v["mean"]),
                "median": float(v["median"]),
                "std": float(v["std"]),
            }
            for k, v in quantile_stats.iterrows()
            if not pd.isna(v["mean"])
        },
        "q5_minus_q1": {
            "mean_diff": float(np.mean(q5_data) - np.mean(q1_data))
            if len(q5_data) > 0 and len(q1_data) > 0
            else None,
            "t_stat": float(t_stat) if not np.isnan(t_stat) else None,
            "p_value": float(p_val) if not np.isnan(p_val) else None,
            "cohens_d": float(cohens_d) if not np.isnan(cohens_d) else None,
        },
        "monotonicity": {
            "spearman_rho": float(mono_corr) if not np.isnan(mono_corr) else None,
            "p_value": float(mono_p) if not np.isnan(mono_p) else None,
        },
        "anova": {
            "f_stat": float(f_stat) if not np.isnan(f_stat) else None,
            "p_value": float(f_p) if not np.isnan(f_p) else None,
        },
        "time_series": {
            "total_days": int(total_days),
            "positive_spread_days": int(positive_spread_days),
            "win_rate": float(win_rate),
        },
    }



def single_dimension_analysis(
    df: pd.DataFrame,
    next_day_prices: dict[tuple[str, str], float],
) -> dict[str, Any]:
    """
    对单个质量维度分别做分层检验。

    维度:
    - first_time_score: 封板时间
    - open_times_score: 开板次数
    - limit_times_score: 连板数
    - turnover_rate_score: 换手率
    """
    dims = {
        "first_time": ("首次封板时间", "first_time_score"),
        # "open_times": ("开板次数", "open_times_score"),  # disabled: all values = 1.0
        "limit_times": ("连板数", "limit_times_score"),
        "turnover_rate": ("换手率", "turnover_rate_score"),
    }

    results = {}
    for key, (label, col) in dims.items():
        logger.info("  维度: %s (%s)", label, col)
        r = quintile_analysis(df, next_day_prices, score_col=col, n_quantiles=5)
        results[key] = r
        if "error" not in r:
            q5q1 = r.get("q5_minus_q1", {})
            logger.info(
                "    Q5-Q1 diff=%.3f%%, p=%.4f, win_rate=%.1f%%",
                q5q1.get("mean_diff", 0) or 0,
                q5q1.get("p_value", 1) or 1,
                r.get("time_series", {}).get("win_rate", 0) * 100,
            )

    return results


def market_level_analysis(
    con: duckdb.DuckDBPyConnection,
    quality_df: pd.DataFrame,
    next_day_prices: dict[tuple[str, str], float],
) -> dict[str, Any]:
    """
    市场级炸板率分析：
    炸板率(市场级) = 开板股票数 / (涨停家数) → 情绪脆弱度

    如果当天较多涨停股开了板，说明封板质量整体较差，
    市场级情绪脆弱度高 → 次日溢价可能为负。
    """
    # 用已有数据计算市场级指标
    # open_times 在数据中不可用，用 high_turnover 作为炸板代理
    # higher turnover → 容易被砸盘开板
    daily = quality_df.copy()
    # Proxy for break_rate: high turnover = more likely to have opened
    tr_threshold = daily["turnover_rate"].quantile(0.7)
    daily["high_turnover"] = daily["turnover_rate"] > tr_threshold

    daily_stats = (
        daily.groupby("date")
        .agg(
            total_up=("symbol", "count"),
            opened_count=("high_turnover", "sum"),
        )
        .reset_index()
    )
    daily_stats["break_rate"] = daily_stats["opened_count"] / daily_stats["total_up"]

    # 计算每日平均溢价
    daily_premium = {}
    for (d, _sym), pct in next_day_prices.items():
        daily_premium.setdefault(d, []).append(pct)
    daily_premium = {d: np.mean(v) for d, v in daily_premium.items()}

    daily_stats["premium_mean"] = daily_stats["date"].map(daily_premium)

    # 相关：炸板率 vs 次日溢价
    valid = daily_stats.dropna(subset=["premium_mean", "break_rate"])
    if len(valid) < 5:
        return {"error": "insufficient data for market-level analysis"}

    corr, p_val = stats.pearsonr(valid["break_rate"], valid["premium_mean"])
    rho, rho_p = stats.spearmanr(valid["break_rate"], valid["premium_mean"])

    # 炸板率高/低分组
    high_break = valid[valid["break_rate"] > valid["break_rate"].median()]
    low_break = valid[valid["break_rate"] <= valid["break_rate"].median()]
    if len(high_break) > 1 and len(low_break) > 1:
        t_stat, t_p = stats.ttest_ind(
            high_break["premium_mean"], low_break["premium_mean"]
        )
    else:
        t_stat, t_p = np.nan, np.nan

    return {
        "n_days": len(valid),
        "break_rate_premium_corr": {
            "pearson_r": float(corr),
            "pearson_p": float(p_val),
            "spearman_rho": float(rho),
            "spearman_p": float(rho_p),
        },
        "high_vs_low_break": {
            "high_break_mean_premium": float(high_break["premium_mean"].mean()),
            "low_break_mean_premium": float(low_break["premium_mean"].mean()),
            "diff": float(
                high_break["premium_mean"].mean() - low_break["premium_mean"].mean()
            ),
            "t_stat": float(t_stat) if not np.isnan(t_stat) else None,
            "p_value": float(t_p) if not np.isnan(t_p) else None,
        },
        "avg_break_rate": float(daily_stats["break_rate"].mean()),
        "avg_break_rate_std": float(daily_stats["break_rate"].std()),
    }


# ── 输出 ──────────────────────────────────────────────────────────────────


def write_report(
    results: dict[str, Any],
    full_df: pd.DataFrame,
    output_dir: Path,
) -> str:
    """生成 Markdown 报告。"""
    lines = []
    lines.append("# S2 封板质量领先溢价 — 验证报告\n")
    lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # ── 数据概要 ──
    lines.append("## 数据概要\n")
    if len(full_df) > 0:
        lines.append(
            f"- 分析日期范围: {full_df['date'].min()} → {full_df['date'].max()}"
        )
        lines.append(f"- 有效交易日: {full_df['date'].nunique()}")
        lines.append(f"- 样本总数: {len(full_df)}")
        lines.append(f"- 日均样本: {len(full_df) / full_df['date'].nunique():.0f}")
        lines.append("")
        lines.append("质量得分分布:")
        lines.append("| 指标 | 均值 | 标准差 | 最小值 | 25% | 50% | 75% | 最大值 |")
        lines.append("|------|------|--------|--------|-----|-----|-----|--------|")
        for col, label in [
            ("composite_quality", "复合质量得分"),
            ("first_time_score", "  ├ 封板时间分"),
            ("open_times_score", "  ├ 开板次数分"),
            ("limit_times_score", "  ├ 连板数分"),
            ("turnover_rate_score", "  └ 换手率分"),
        ]:
            s = full_df[col].dropna()
            if len(s) > 0:
                lines.append(
                    f"| {label} | {s.mean():.4f} | {s.std():.4f} | {s.min():.4f} | "
                    f"{s.quantile(0.25):.4f} | {s.median():.4f} | {s.quantile(0.75):.4f} | "
                    f"{s.max():.4f} |"
                )
        lines.append("")

    # ── H1: 复合质量分层检验 ──
    h1 = results.get("composite_quality", {})
    lines.append("## H1: 复合封板质量 → 次日溢价率\n")
    lines.append(
        "假设：封板质量得分高的股票组（Q5），次日溢价率显著高于低质量组（Q1）\n"
    )
    if "error" not in h1:
        qp = h1.get("quantile_premiums", {})
        lines.append("| 分档 | 溢价率均值(%) | 溢价率中位(%) | 标准差 | 样本数 |")
        lines.append("|------|--------------|--------------|--------|--------|")
        for q in [f"Q{i + 1}" for i in range(5)]:
            if q in qp:
                v = qp[q]
                ns = h1.get("n_samples", {}).get(q, 0)
                lines.append(
                    f"| {q} | {v['mean']:.4f} | {v['median']:.4f} | {v['std']:.4f} | {ns} |"
                )
        lines.append("")

        # Q5-Q1 差异
        q5q1 = h1.get("q5_minus_q1", {})
        diff = q5q1.get("mean_diff", 0)
        p = q5q1.get("p_value", 1)
        d = q5q1.get("cohens_d", 0)
        sig = "**显著**" if (p is not None and p < 0.05) else "不显著"
        lines.append("**Q5 (高质量) − Q1 (低质量) 差异检验**")
        lines.append("| 指标 | 值 |")
        lines.append("|------|-----|")
        lines.append(f"| 溢价率差 | {diff:+.4f}% |")
        lines.append(f"| t-statistic | {q5q1.get('t_stat', 'N/A')} |")
        lines.append(f"| p-value | {p} |")
        lines.append(f"| Cohen's d | {d:.4f} |")
        lines.append(f"| 显著性 | {sig} |")
        lines.append("")

        # 单调性
        mono = h1.get("monotonicity", {})
        lines.append(
            f"**单调性检验**: Spearman ρ = {mono.get('spearman_rho', 'N/A')}, "
            f"p = {mono.get('p_value', 'N/A')}"
        )
        lines.append("")

        # ANOVA
        anova = h1.get("anova", {})
        lines.append(
            f"**ANOVA**: F = {anova.get('f_stat', 'N/A')}, "
            f"p = {anova.get('p_value', 'N/A')}"
        )
        lines.append("")

        # 时间序列胜率
        ts = h1.get("time_series", {})
        lines.append(
            f"**逐日胜率**: 高质量 > 低质量天数占比 = {ts.get('win_rate', 0):.1%} "
            f"({ts.get('positive_spread_days', 0)}/{ts.get('total_days', 0)})"
        )
        lines.append("")

        # 结论
        if p is not None and p < 0.05 and diff > 0:
            lines.append(
                "✅ **初步结论：封板质量能显著预测次日溢价率，高质量封板组溢价率显著更高。**"
            )
        elif p is not None and p < 0.05 and diff < 0:
            lines.append(
                "⚠️ **封板质量与溢价率显著负相关（低质量组反而溢价更高），与原假设相反。**"
            )
        else:
            lines.append("ℹ️ **封板质量与溢价率关系不显著，需要更细粒度的因子构造。**")
        lines.append("")

    # ── H2: 单个维度分析 ──
    dims = results.get("single_dimensions", {})
    lines.append("## H2: 单个质量维度的预测能力\n")
    if dims:
        lines.append("| 维度 | 说明 | Q5-Q1差(%) | p值 | Cohen's d | 单调ρ | 胜率 |")
        lines.append("|------|------|-----------|------|-----------|--------|------|")
        for key, label in [
            ("first_time", "封板时间"),
            ("open_times", "开板次数(禁用)"),
            ("limit_times", "连板数"),
            ("turnover_rate", "换手率"),
        ]:
            r = dims.get(key, {})
            if "error" not in r:
                q5q1 = r.get("q5_minus_q1", {})
                mono = r.get("monotonicity", {})
                ts = r.get("time_series", {})
                lines.append(
                    f"| {label} | 越早越好 | "
                    f"{q5q1.get('mean_diff', 0):+.4f} | "
                    f"{q5q1.get('p_value', 1):.4f} | "
                    f"{q5q1.get('cohens_d', 0):.3f} | "
                    f"{mono.get('spearman_rho', 'N/A')} | "
                    f"{ts.get('win_rate', 0):.0%} |"
                )
            else:
                lines.append(f"| {label} | — | — | — | — | — | — |")
        lines.append("")

    # ── H3: 市场级炸板率 ──
    h3 = results.get("market_level", {})
    lines.append("## H3: 市场级炸板率与溢价率\n")
    lines.append("假设：市场整体炸板率高 → 情绪脆弱 → 次日整体溢价率低\n")
    if "error" not in h3:
        corr = h3.get("break_rate_premium_corr", {})
        lines.append("| 指标 | 值 | p值 |")
        lines.append("|------|-----|-----|")
        lines.append(
            f"| Pearson r | {corr.get('pearson_r', 'N/A'):.4f} | {corr.get('pearson_p', 'N/A'):.4f} |"
        )
        lines.append(
            f"| Spearman ρ | {corr.get('spearman_rho', 'N/A'):.4f} | {corr.get('spearman_p', 'N/A'):.4f} |"
        )
        lines.append("")
        lines.append(f"- 平均炸板率: {h3.get('avg_break_rate', 0):.2%}")
        lines.append(
            f"- 高炸板日平均溢价: {h3.get('high_vs_low_break', {}).get('high_break_mean_premium', 0):.3f}%"
        )
        lines.append(
            f"- 低炸板日平均溢价: {h3.get('high_vs_low_break', {}).get('low_break_mean_premium', 0):.3f}%"
        )
        lines.append(
            f"- 差异 p-value: {h3.get('high_vs_low_break', {}).get('p_value', 'N/A')}"
        )
        lines.append("")
    else:
        lines.append(f"ℹ️ {h3.get('error', '无法计算')}")
        lines.append("")

    # ── 总结 ──
    lines.append("## 总结与下一步\n")
    if "error" not in h1:
        p = h1.get("q5_minus_q1", {}).get("p_value", 1)
        diff = h1.get("q5_minus_q1", {}).get("mean_diff", 0)
        if p is not None and p < 0.05:
            lines.append(
                f"### 发现\n"
                f"- 封板质量复合得分在 Q5(高) 与 Q1(低) 之间溢价率差为 {diff:+.4f}%\n"
                f"- 检验显著 (p={p:.4f})，S2 封板质量因子逻辑可行\n"
            )
        else:
            lines.append(
                "### 发现\n"
                f"- 封板质量与溢价率关系不显著 (p={p:.4f})\n"
                "- 但单一维度可能有预测能力（见 H2 表格）\n"
            )

        # 排序维度重要性
        if dims:
            dim_ranks = []
            for key, label in [
                ("first_time", "封板时间"),
                ("open_times", "开板次数(禁用)"),
                ("limit_times", "连板数"),
                ("turnover_rate", "换手率"),
            ]:
                r = dims.get(key, {})
                if "error" not in r:
                    p = r.get("q5_minus_q1", {}).get("p_value", 1) or 1
                    diff = r.get("q5_minus_q1", {}).get("mean_diff", 0) or 0
                    dim_ranks.append((abs(diff), p, label, diff))
            dim_ranks.sort(reverse=True)
            lines.append("\n### 维度重要性排序（按 |diff| 降序）\n")
            for _abs_diff, p, label, diff in dim_ranks:
                star = "⭐" if p < 0.05 else ""
                lines.append(f"- {label}: {diff:+.4f}% (p={p:.4f}) {star}")

        lines.append(
            "\n### 下一步\n"
            "1. **S1 溢价率动量组合**: 将封板质量作为截面因子，叠加溢价率时序动量\n"
            "2. **Regime 条件化**: 在情绪周期不同阶段（发酵/高潮/退潮）分别测试封板质量\n"
            "3. **兑现链检验**: 封板质量(t) → 溢价率(t+1) → 打板资金(t+2)"
        )

    report = "\n".join(lines)
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    return report


def write_manifest(cmd: str, args: dict[str, Any], output_dir: Path) -> None:
    manifest = {
        "run_id": output_dir.name,
        "domain": RUN_DOMAIN,
        "command": cmd,
        "parameters": args,
        "timestamp": datetime.now().isoformat(),
        "exit_code": 0,
        "git_sha": (os.popen("git rev-parse HEAD 2>/dev/null").read().strip()),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ── 主流程 ────────────────────────────────────────────────────────────────


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    """运行整个实验并返回结果字典。"""
    t0 = time.time()
    con = duckdb.connect()

    # 交易日历
    logger.info("获取交易日历...")
    cal = get_trading_calendar(con)
    logger.info(f"交易日历: {len(cal)} 日, {cal[0]} → {cal[-1]}")

    # 提取质量数据
    logger.info(f"提取质量数据 ({QUALITY_WINDOW_START} ~ {QUALITY_WINDOW_END})...")
    quality_df = get_quality_stocks(con)
    logger.info(f"提取: {len(quality_df)} 行, {quality_df['date'].nunique()} 日")
    if len(quality_df) == 0:
        logger.error("无可用质量数据")
        con.close()
        return {"error": "no quality data available"}

    # 计算质量得分
    logger.info("计算质量得分...")
    scored_df = compute_quality_scores(quality_df)
    logger.info(
        f"复合质量得分: mean={scored_df['composite_quality'].mean():.4f}, "
        f"std={scored_df['composite_quality'].std():.4f}"
    )

    # 获取次日涨跌幅
    logger.info("获取次日涨跌幅...")
    date_symbol_pairs = list(
        scored_df[["date", "symbol"]].itertuples(index=False, name=None)
    )
    pairs_with_type = [(d, s, "") for d, s in date_symbol_pairs]
    next_day = get_next_day_batch(con, pairs_with_type, cal)
    logger.info(f"匹配到 {len(next_day)} 个次日涨跌幅")

    con.close()

    if len(next_day) < 100:
        return {"error": f"insufficient next-day price data: {len(next_day)} matches"}

    # H1: 复合质量分层
    logger.info("H1: 复合质量分层检验...")
    h1 = quintile_analysis(
        scored_df, next_day, score_col="composite_quality", n_quantiles=5
    )

    # H2: 单个维度
    logger.info("H2: 单个质量维度分析...")
    h2 = single_dimension_analysis(scored_df, next_day)

    # H3: 市场级炸板率
    logger.info("H3: 市场级炸板率分析...")
    # Reconnect (con was closed)
    con = duckdb.connect()
    h3 = market_level_analysis(con, scored_df, next_day)
    con.close()

    elapsed = time.time() - t0
    results = {
        "run_id": args.run_id,
        "elapsed_seconds": round(elapsed, 2),
        "data_summary": {
            "date_range": (f"{scored_df['date'].min()} → {scored_df['date'].max()}"),
            "trading_days": int(scored_df["date"].nunique()),
            "total_samples": len(scored_df),
            "avg_daily_stocks": round(len(scored_df) / scored_df["date"].nunique(), 1),
            "matched_next_day": len(next_day),
        },
        "quality_score_dist": {
            col: {
                "mean": float(scored_df[col].mean()),
                "std": float(scored_df[col].std()),
                "q25": float(scored_df[col].quantile(0.25)),
                "median": float(scored_df[col].median()),
                "q75": float(scored_df[col].quantile(0.75)),
            }
            for col in [
                "composite_quality",
                "first_time_score",
                "open_times_score",
                "limit_times_score",
                "turnover_rate_score",
            ]
        },
        "composite_quality": h1,
        "single_dimensions": h2,
        "market_level": h3,
    }

    return results, scored_df


def main() -> int:
    parser = argparse.ArgumentParser(description="S2 — 封板质量领先溢价验证实验")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="输出目录 (默认: data_cache/temp/research/s2_seal_quality_{ts})",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="输出 JSON 到 stdout",
    )
    args = parser.parse_args()

    # 输出目录
    run_id = _run_id()
    args.run_id = run_id
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = OUTPUT_BASE / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"实验输出目录: {output_dir}")

    ret = run_experiment(args)
    if isinstance(ret, tuple):
        results, quality_df = ret
    else:
        results = ret
        quality_df = pd.DataFrame()

    if "error" in results:
        logger.error(f"实验失败: {results['error']}")
        write_manifest("s2_seal_quality_premium", vars(args), output_dir)
        manifest_path = output_dir / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            manifest["exit_code"] = 1
            manifest["error"] = results["error"]
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        results_summary = {"error": results["error"], "run_id": run_id}
        (output_dir / "result.json").write_text(
            json.dumps(results_summary, ensure_ascii=False, indent=2)
        )
        if args.json:
            print(json.dumps(results_summary, ensure_ascii=False))
        return 1

    # 写入报告
    report = write_report(results, quality_df, output_dir)

    # 写入结构化结果（不含完整 DataFrame）
    results_export = {
        "run_id": results["run_id"],
        "elapsed_seconds": results["elapsed_seconds"],
        "data_summary": results["data_summary"],
        "quality_score_dist": results["quality_score_dist"],
        "composite_quality": results["composite_quality"],
        "single_dimensions": results["single_dimensions"],
        "market_level": results["market_level"],
    }
    (output_dir / "result.json").write_text(
        json.dumps(results_export, ensure_ascii=False, indent=2)
    )

    write_manifest("s2_seal_quality_premium", vars(args), output_dir)

    if args.json:
        print(json.dumps(results_export, ensure_ascii=False))

    logger.info(f"完成! 耗时 {results['elapsed_seconds']:.1f}s")
    logger.info(f"报告: {output_dir / 'report.md'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
