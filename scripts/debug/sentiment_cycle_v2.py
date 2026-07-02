#!/usr/bin/env python3
"""
情绪周期溢价率传导链验证实验 - V2 (使用 stock_daily 代理)

与 V1 的关键区别：
  不再依赖 AKShare 的有限历史涨停池数据（仅~3周）。
  改为从 stock_daily 缓存中识别涨停股票并计算溢价率代理指标。

方法：
  1. 遍历每个交易日 T，读取 stock_daily parquet
  2. 涨停识别：close / pre_close >= 1.095（非ST近似标准）
  3. 溢价率代理：当日涨停股在次日 T+1 的平均 change_pct
  4. 市场级指标：涨停家数、涨停股次日溢价率均值、最高连板（proxy）

验证假设（与 V1 相同）：
  H1 - 溢价率动量（自相关）
  H2 - 情绪传导链（溢价率 → 次日涨停强度）
  H3 - 涨停强度 → 溢价率（反向因果）

输出：data_cache/temp/research/sentiment_cycle_v2_{timestamp}/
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

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ─── Config ────────────────────────────────────────────────────────────
# Use last 2 years of stock_daily data
TRADING_YEARS = 2
MAX_WORKERS = 4
END_DATE = datetime.now()

# Stock daily parquet path
STOCK_DAILY_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"

# Limit-up threshold (close/pre_close >= this)
LIMIT_UP_THRESHOLD = 1.095

# Output
OUTPUT_DIR = (
    PROJECT_ROOT
    / "data_cache"
    / "temp"
    / "research"
    / f"sentiment_cycle_v2_{END_DATE.strftime('%Y%m%d_%H%M%S')}"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Run sentiment cycle experiment v2 using stock_daily proxy."""
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("情绪周期溢价率传导链验证实验 - V2 (stock_daily 代理)")
    logger.info("=" * 60)

    # Step 1: Get all stock_daily parquet files sorted by date
    logger.info("[1/4] 加载 stock_daily 数据索引...")
    all_files = sorted(STOCK_DAILY_DIR.glob("date=*/data.parquet"))
    logger.info(f"  找到 {len(all_files)} 个交易日文件")

    # Filter to last TRADING_YEARS years
    cutoff = END_DATE.replace(year=END_DATE.year - TRADING_YEARS)
    files = []
    for f in all_files:
        date_str = f.parent.name.replace("date=", "")
        try:
            d = datetime.strptime(date_str, "%Y-%m-%d")
            if d >= cutoff:
                files.append(f)
        except ValueError:
            continue

    logger.info(f"  使用 {len(files)} 个交易日 ({files[0].parent.name.replace('date=','')} ~ {files[-1].parent.name.replace('date=','')})")

    # Step 2: Process each day
    logger.info("[2/4] 逐日处理（识别涨停 + 计算溢价率）...")
    daily_metrics: list[dict[str, Any]] = []
    prev_limit_symbols: set[str] = set()  # symbols that were limit-up on previous day
    prev_limit_date: str | None = None
    prev_limit_pct: dict[str, float] = {}  # symbol -> change_pct on the previous day (for reference)

    processed = 0
    for f in files:
        date_str = f.parent.name.replace("date=", "")
        try:
            pf = pq.ParquetFile(f)
            table = pf.read(columns=["symbol", "close", "pre_close", "change_pct"])
            df = table.to_pandas()
        except Exception as e:
            logger.warning(f"  ⚠ 读取 {date_str} 失败: {e}")
            continue

        if df.empty:
            continue

        # Identify limit-up stocks for today (close >= pre_close * threshold)
        close_ratio = df["close"] / df["pre_close"].replace(0, np.nan)
        is_limit_up = close_ratio >= LIMIT_UP_THRESHOLD

        today_limit_symbols = set(df.loc[is_limit_up, "symbol"].tolist())
        today_limit_count = int(is_limit_up.sum())

        # Compute premium rate from previous day's limit-up stocks
        premium_rate = np.nan
        if prev_limit_symbols and prev_limit_date is not None:
            # Find stocks that were limit-up yesterday and have data today
            df_idx = df.set_index("symbol")
            matched_symbols = prev_limit_symbols & set(df.index)
            if matched_symbols:
                premium_pcts = df_idx.loc[list(matched_symbols), "change_pct"].dropna()
                if len(premium_pcts) > 0:
                    premium_rate = float(premium_pcts.mean())

        # Store metrics
        metrics: dict[str, Any] = {
            "date": date_str,
            "today_count": today_limit_count,
            "premium_rate": premium_rate if not np.isnan(premium_rate) else None,
            "prev_count": len(prev_limit_symbols) if prev_limit_date is not None else 0,
        }

        # Compute limit-up stock statistics for today
        if today_limit_count > 0:
            limit_stocks = df.loc[is_limit_up]
            metrics["mean_change_pct"] = float(limit_stocks["change_pct"].mean())
        else:
            metrics["mean_change_pct"] = None

        daily_metrics.append(metrics)

        # Update previous day's limit-up symbols for next iteration
        prev_limit_symbols = today_limit_symbols
        prev_limit_date = date_str

        processed += 1
        if processed % 100 == 0:
            logger.info(f"  ...已处理 {processed}/{len(files)} 日")

    logger.info(f"  处理完成: {processed} 个交易日")

    # Step 3: Build DataFrame and run analysis
    logger.info("[3/4] 运行假设检验...")
    df_all = pd.DataFrame(daily_metrics)
    df_all = df_all.sort_values("date").reset_index(drop=True)

    # Filter to days with valid premium rate data
    df = df_all[df_all["premium_rate"].notna()].copy()
    logger.info(f"  有效数据（有溢价率）: {len(df)} 个交易日")

    if len(df) < 20:
        logger.warning("  数据不足，需要至少 20 个交易日")

    # ── Hypothesis tests ──
    corr_results: dict[str, Any] = {}

    # H1: Premium rate auto-correlation at lag 1
    pr_series = df["premium_rate"].dropna().values
    if len(pr_series) > 10:
        with np.errstate(invalid="ignore"):
            ac, ap = stats.pearsonr(pr_series[1:], pr_series[:-1])
        corr_results["H1_premium_autocorr"] = {
            "r": float(ac) if not np.isnan(ac) else 0.0,
            "p": float(ap) if not np.isnan(ap) else 1.0,
            "n": len(pr_series) - 1,
        }

    # H2: Premium rate (t) → Next-day limit-up count (t+1)
    pr = df["premium_rate"].dropna().values
    tc = df["today_count"].dropna().values
    min_len = min(len(pr), len(tc))
    if min_len > 10:
        with np.errstate(invalid="ignore"):
            r_pr_tc, p_pr_tc = stats.pearsonr(pr[:min_len - 1], tc[1:min_len])
        corr_results["H2_premium_to_today_count"] = {
            "r": float(r_pr_tc) if not np.isnan(r_pr_tc) else 0.0,
            "p": float(p_pr_tc) if not np.isnan(p_pr_tc) else 1.0,
            "n": min_len - 1,
        }

    # H2b: Premium rate (t) → Premium rate 's own contribution (autoregressive check)
    # Already done in H1

    # H3: Today's limit-up count (t) → Premium rate (t+1)
    if min_len > 10:
        with np.errstate(invalid="ignore"):
            r_tc_pr, p_tc_pr = stats.pearsonr(tc[:min_len - 1], pr[1:min_len])
        corr_results["H3_today_count_to_premium"] = {
            "r": float(r_tc_pr) if not np.isnan(r_tc_pr) else 0.0,
            "p": float(p_tc_pr) if not np.isnan(p_tc_pr) else 1.0,
            "n": min_len - 1,
        }

    # Concurrent correlation: Premium rate ↔ Today's limit-up count
    if min_len > 10:
        with np.errstate(invalid="ignore"):
            r_conc, p_conc = stats.pearsonr(pr[:min_len], tc[:min_len])
        corr_results["H0_premium_vs_today_count_concurrent"] = {
            "r": float(r_conc) if not np.isnan(r_conc) else 0.0,
            "p": float(p_conc) if not np.isnan(p_conc) else 1.0,
            "n": min_len,
        }

    # Full time series stats
    corr_results["_stats"] = {
        "total_trading_days": len(df_all),
        "valid_premium_days": len(df),
        "mean_daily_limit_up_count": float(df["today_count"].mean()),
        "std_daily_limit_up_count": float(df["today_count"].std()),
        "mean_premium_rate": float(df["premium_rate"].mean()),
        "std_premium_rate": float(df["premium_rate"].std()),
        "data_range": {
            "start": str(df["date"].min()),
            "end": str(df["date"].max()),
        },
    }

    # Step 4: Generate report
    logger.info("[4/4] 生成报告...")
    report = generate_report(df_all, df, corr_results)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = OUTPUT_DIR / "report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    result_path = OUTPUT_DIR / "result.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(corr_results, f, ensure_ascii=False, indent=2, default=str)

    csv_path = OUTPUT_DIR / "daily_metrics.csv"
    df_all.to_csv(csv_path, index=False, encoding="utf-8-sig")

    total_time = time.time() - t0
    logger.info(f"  报告: {report_path}")
    logger.info(f"  结果: {result_path}")
    logger.info(f"  CSV:  {csv_path}")
    logger.info(f"\n{'=' * 60}")
    logger.info(f"实验完成! 总耗时: {total_time:.1f}s")
    logger.info(f"{'=' * 60}")

    # Print key findings
    print("\n" + report)


def generate_report(df_all: pd.DataFrame, df: pd.DataFrame, corr_results: dict) -> str:
    """Generate markdown report."""
    lines: list[str] = []

    lines.append("# 情绪周期溢价率传导链验证实验 - V2（stock_daily 代理）\n")
    lines.append(f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    lines.append(f"> 数据范围: {df_all['date'].min()} ~ {df_all['date'].max()}")
    lines.append(f" | 总交易日: {len(df_all)}")
    lines.append(f" | 有溢价率数据: {len(df)} 天\n")
    lines.append("")
    lines.append("**方法说明**: 本实验使用 stock_daily 日线数据，通过 `close / pre_close ≥ 1.095`")
    lines.append("识别涨停股票，将其次日 change_pct 均值作为溢价率代理。")
    lines.append("该代理无法区分炸板（盘中涨停后回落），但能提供长序列的统计参考。\n")

    # Stats summary
    stats = corr_results.get("_stats", {})
    if stats:
        lines.append("## 基础统计\n")
        lines.append(f"| 指标 | 值 |")
        lines.append(f"|------|-----|")
        lines.append(f"| 日均涨停家数 (close/pre_close ≥ 1.095) | {stats.get('mean_daily_limit_up_count', 'N/A'):.1f} |")
        lines.append(f"| 日均溢价率 | {stats.get('mean_premium_rate', 'N/A'):.3f}% |")
        lines.append(f"| 溢价率标准差 | {stats.get('std_premium_rate', 'N/A'):.3f}% |")
        lines.append(f"| 数据天数 | {stats.get('valid_premium_days', 'N/A')} |")
        lines.append("")

    # Hypothesis tests
    lines.append("## 假设验证\n")

    lines.append("### H1: 溢价率动量（自相关）\n")
    h1 = corr_results.get("H1_premium_autocorr", {})
    if h1:
        r_val = h1.get("r", 0)
        p_val = h1.get("p", 1)
        n_val = h1.get("n", 0)
        sig = "⭐ 显著" if p_val < 0.05 else ("~ 弱显著" if p_val < 0.1 else "不显著")
        lines.append(f"- 1日自相关: r = {r_val:.4f}, p = {p_val:.4f} ({sig}), N = {n_val}")
        lines.append("")
    else:
        lines.append("- 数据不足，无法计算\n")

    lines.append("### H2: 情绪传导链（溢价率(t) → 次日涨停强度(t+1)）\n")
    h2 = corr_results.get("H2_premium_to_today_count", {})
    if h2:
        r_val = h2.get("r", 0)
        p_val = h2.get("p", 1)
        n_val = h2.get("n", 0)
        sig = "⭐ 显著" if p_val < 0.05 else ("~ 弱显著" if p_val < 0.1 else "不显著")
        lines.append(f"- 溢价率(t) → 涨停家数(t+1): r = {r_val:.4f}, p = {p_val:.4f} ({sig}), N = {n_val}")
        lines.append("")
    else:
        lines.append("- 数据不足，无法计算\n")

    lines.append("### H3: 涨停强度 → 溢价率（反向因果）\n")
    h3 = corr_results.get("H3_today_count_to_premium", {})
    if h3:
        r_val = h3.get("r", 0)
        p_val = h3.get("p", 1)
        n_val = h3.get("n", 0)
        sig = "⭐ 显著" if p_val < 0.05 else ("~ 弱显著" if p_val < 0.1 else "不显著")
        lines.append(f"- 涨停家数(t) → 溢价率(t+1): r = {r_val:.4f}, p = {p_val:.4f} ({sig}), N = {n_val}")
        lines.append("")
    else:
        lines.append("- 数据不足，无法计算\n")

    lines.append("### H0: 同期截面关系\n")
    h0 = corr_results.get("H0_premium_vs_today_count_concurrent", {})
    if h0:
        r_val = h0.get("r", 0)
        p_val = h0.get("p", 1)
        n_val = h0.get("n", 0)
        sig = "⭐ 显著" if p_val < 0.05 else ("~ 弱显著" if p_val < 0.1 else "不显著")
        lines.append(f"- 溢价率 ↔ 涨停家数（同日）: r = {r_val:.4f}, p = {p_val:.4f} ({sig}), N = {n_val}")
        lines.append("")
    else:
        lines.append("- 数据不足，无法计算\n")

    # Conclusion
    lines.append("## 综合结论\n")
    h1_pass = h1.get("p", 1) < 0.1 if h1 else False
    h2_pass = h2.get("p", 1) < 0.1 if h2 else False
    h3_pass = h3.get("p", 1) < 0.1 if h3 else False
    h0_pass = h0.get("p", 1) < 0.01 if h0 else False

    if h1_pass:
        lines.append("### ✅ H1: 溢价率动量 — 通过\n")
    else:
        lines.append("### ❌ H1: 溢价率动量 — 未通过\n")

    if h2_pass:
        lines.append("### ✅ H2: 情绪传导链 — 通过\n")
    else:
        lines.append("### ❌ H2: 情绪传导链 — 未通过\n")

    if h3_pass:
        lines.append("### ✅ H3: 反向因果 — 通过\n")
    else:
        lines.append("### ❌ H3: 反向因果 — 未通过\n")

    lines.append("\n### 信号强度\n")
    signal_count = sum([h1_pass, h2_pass, h3_pass])
    lines.append(f"**通过 {signal_count}/3 个假设**\n")

    if signal_count >= 2:
        lines.append("⭐⭐ 强信号：多个传导链被验证，情绪周期的自反博弈框架有统计支持。\n")
    elif signal_count >= 1:
        lines.append("⭐ 中等信号：部分传导链通过，需更多数据确认。\n")
    else:
        lines.append("弱信号：当前数据下传导链不明显。\n")

    lines.append("### 对股票池涨停识别的说明\n")
    lines.append("本实验使用的 `close/pre_close ≥ 1.095` 阈值有以下局限：\n")
    lines.append("1. 无法识别盘中涨停后炸板回落（会漏记炸板股）\n")
    lines.append("2. 无法区分首板 vs 连板\n")
    lines.append("3. 无封板资金和封板时间数据\n")
    lines.append("这些局限意味着本代理偏向低估 premium rate 信号强度。\n")
    lines.append("实际使用 AKShare 涨停池数据（V1）有更丰富的字段但仅有 ~3 周历史。\n")

    # Preview data
    lines.append("\n## 附录：最近 30 日数据预览\n")
    lines.append("| 日期 | 涨停家数 | 溢价率% |")
    lines.append("|------|---------|--------|")
    recent = df_all.tail(30)
    for _, row in recent.iterrows():
        pr = row.get("premium_rate", "")
        pr_str = f"{pr:.2f}" if pd.notna(pr) and pr is not None else "N/A"
        lines.append(f"| {row['date']} | {row['today_count']} | {pr_str} |")

    return "\n".join(lines)


if __name__ == "__main__":
    main()
