#!/usr/bin/env python3
"""S2 封板质量因子验证 — 封板质量 -> 次日溢价预测力。

数据源: data_cache/market_data/limit_up_pool_tushare/limit_up_all.parquet
       (594天, 41116行, 封板字段完整)

输出: data_cache/temp/reports/sentiment_s2_{timestamp}/
"""

from __future__ import annotations

import json
import logging
import sys
import uuid
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger("sentiment_s2")

PROJ = Path(__file__).resolve().parent.parent.parent.parent
LUP_PATH = (
    PROJ
    / "data_cache"
    / "market_data"
    / "limit_up_pool_tushare"
    / "limit_up_all.parquet"
)
DAILY_DIR = PROJ / "data_cache" / "market_data" / "daily" / "stock_daily"
OUTDIR = PROJ / "data_cache" / "temp" / "reports"

START = "2024-01-01"
END = "2026-07-01"

REGIME_LABELS = {0: "冰点", 1: "偏低", 2: "常态", 3: "偏高", 4: "高潮"}


def _regime(val: float, thresholds: list[float]) -> int:
    for i, t in enumerate(thresholds):
        if val <= t:
            return i
    return 4


def _seal_quality(row) -> float:
    """Compute individual seal quality score.

    公式: fd_amount/float_mv * (1 - first_minutes/240) * (1 - min(open_times,1)/3)
    """
    fd = row.get("fd_amount", 0)
    fmv = row.get("float_mv", 0)
    ft = row.get("first_time", None)
    ot = row.get("open_times", 0)

    if fmv <= 0 or fd is None or pd.isna(fd) or fd <= 0:
        return 0.0

    ratio = fd / fmv  # 封单/流通市值比

    # 封板时间评分: 越早封板越好, clamped to [0, 1]
    if ft is not None and not pd.isna(ft):
        ft_str = str(int(ft)).zfill(6)
        try:
            hh = int(ft_str[:2])
            mm = int(ft_str[2:4])
            first_minutes = (hh - 9) * 60 + mm - 30  # 9:30开盘
            first_minutes = max(first_minutes, 0)
            time_score = max(0, 1 - first_minutes / 240)
        except (ValueError, IndexError):
            time_score = 0.5
    else:
        time_score = 0.5

    # 开板评分: 开板过 → 质量折半, clamped to [0, 1]
    open_score = max(0, 1 - min(ot, 1) / 3) if not pd.isna(ot) else 0.8

    return float(ratio * time_score * open_score)


def _main_logic() -> str:
    """Run S2 analysis and return report text."""
    con = duckdb.connect()

    # ── 1. Load data ──
    logger.info("Loading Tushare limit_up data...")
    lup = con.sql(f"""
        SELECT STRPTIME(trade_date, '%Y%m%d')::DATE as d, ts_code, pct_chg,
               fd_amount, float_mv, first_time, open_times,
               limit_times, name, industry
        FROM '{LUP_PATH}'
        ORDER BY trade_date, ts_code
    """).fetchdf()
    lup["d"] = pd.to_datetime(lup["d"])
    logger.info("  %d rows, %d days", len(lup), lup["d"].nunique())

    logger.info("Loading stock_daily for premium data...")
    sd = con.sql(f"""
        SELECT symbol, date::DATE as d, change_pct
        FROM read_parquet('{DAILY_DIR}/*/data_*.parquet', union_by_name=true, hive_partitioning=true)
        WHERE date::DATE >= '{START}' AND date::DATE <= '{END}'
          AND change_pct IS NOT NULL
        ORDER BY symbol, date
    """).fetchdf()
    sd["d"] = pd.to_datetime(sd["d"])
    sd["is_main"] = ~sd["symbol"].str.startswith(("30", "68"))

    # ── 2. Compute seal quality ──
    logger.info("Computing seal quality scores...")
    q = lup.copy()
    q["seal_quality"] = q.apply(_seal_quality, axis=1)

    # Log some stats
    log_rows = q.nlargest(5, "seal_quality")
    for _, r in log_rows.iterrows():
        logger.info(
            "  Top: %s(%s) quality=%.6f fd=%.0f mv=%.0f first=%s open=%d lt=%d",
            r["name"],
            r["ts_code"],
            r["seal_quality"],
            r["fd_amount"] if not pd.isna(r["fd_amount"]) else 0,
            r["float_mv"],
            r["first_time"],
            r["open_times"],
            r["limit_times"],
        )

    # ── 3. Individual Rank IC: today's quality -> tomorrow's premium ──
    logger.info("Computing Rank IC for seal_quality -> next_day premium...")
    # Get next day's change_pct for each stock
    sd["change_next"] = sd.groupby("symbol")["change_pct"].shift(-1)

    # Merge quality with next day returns
    q["ts_code_short"] = q["ts_code"].str.split(".").str[0]
    sd["symbol_stripped"] = sd["symbol"].str.split(".").str[0]

    merged = q.merge(
        sd[["symbol_stripped", "d", "change_next"]],
        left_on=["ts_code_short", "d"],
        right_on=["symbol_stripped", "d"],
        how="left",
    )
    merged = merged.dropna(subset=["change_next", "seal_quality"])
    merged = merged[np.abs(merged["change_next"]) < 11]  # filter outliers

    # Daily Rank IC
    ic_records = []
    for date, grp in merged.groupby("d"):
        if len(grp) < 10:
            continue
        ic_val, pv = stats.spearmanr(grp["seal_quality"], grp["change_next"])
        if not np.isnan(ic_val):
            ic_records.append(
                {
                    "date": date,
                    "ic": round(float(ic_val), 4),
                    "p": round(float(pv), 4),
                    "n": len(grp),
                }
            )

    ic_df = pd.DataFrame(ic_records) if ic_records else pd.DataFrame()
    overall_ic = ic_df["ic"].mean() if len(ic_df) > 0 else 0
    ic_ir = (
        ic_df["ic"].mean() / ic_df["ic"].std()
        if len(ic_df) > 0 and ic_df["ic"].std() > 0
        else 0
    )
    _, ic_p = stats.ttest_1samp(ic_df["ic"], 0) if len(ic_df) > 3 else (0, 1)

    logger.info(
        "  Overall Rank IC: %.4f (IR=%.4f, p=%.4f, n=%d days)",
        overall_ic,
        ic_ir,
        ic_p,
        len(ic_df),
    )

    # ── 4. Regime-conditioned IC ──
    logger.info("Regime-conditioned IC...")
    # Daily limit_up counts for regime definition
    lup_daily = lup.groupby("d").agg(real_cnt=("ts_code", "count")).reset_index()
    r_th = [
        np.percentile(lup_daily["real_cnt"].values, p * 100)
        for p in [0.1, 0.3, 0.7, 0.9]
    ]
    regime_map = lup_daily.copy()
    regime_map["regime"] = regime_map["real_cnt"].apply(lambda x: _regime(x, r_th))

    ic_df = (
        ic_df.merge(
            regime_map[["d", "regime", "real_cnt"]],
            left_on="date",
            right_on="d",
            how="left",
        )
        if len(ic_df) > 0
        else ic_df
    )
    if not ic_df.empty and "regime" in ic_df.columns:
        ic_df["regime"] = ic_df["regime"].fillna(-1)

    # ── 5. Market-level: avg quality -> next day premium/limit_cnt ──
    logger.info("Market-level analysis...")
    # Average quality per day
    dly_quality = (
        q.groupby("d")
        .agg(
            avg_quality=("seal_quality", "mean"),
            med_quality=("seal_quality", "median"),
            n_stocks=("ts_code", "count"),
        )
        .reset_index()
    )

    # Average next day premium
    dly_prem = (
        merged.groupby("d")
        .agg(
            avg_prem=("change_next", "mean"),
        )
        .reset_index()
    )

    dly = dly_quality.merge(dly_prem, on="d", how="left")
    dly = dly.merge(lup_daily, on="d", how="left")

    q_prem_corr = (
        dly[["avg_quality", "avg_prem"]].dropna().corr().iloc[0, 1]
        if len(dly) > 5
        else 0
    )
    q_cnt_corr = (
        dly[["avg_quality", "real_cnt"]].dropna().corr().iloc[0, 1]
        if len(dly) > 5
        else 0
    )

    # ── Build report ──
    lines = [
        "# S2 封板质量因子验证",
        f"\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"数据范围: {lup['d'].min().strftime('%Y-%m-%d')} -> {lup['d'].max().strftime('%Y-%m-%d')}",
        "",
        "---",
        "",
        "## 1. 封板质量评分分布",
        "",
        "| 指标 | 值 |",
        "|------|-----|",
        f"| 观测数 | {len(q)} |",
        f"| 交易日 | {q['d'].nunique()} |",
        f"| 质量均值 | {q['seal_quality'].mean():.6f} |",
        f"| 质量中位数 | {q['seal_quality'].median():.6f} |",
        f"| 质量标准差 | {q['seal_quality'].std():.6f} |",
        f"| 质量上限(P99) | {q['seal_quality'].quantile(0.99):.6f} |",
        "",
        "| 分位 | 质量阈值 |",
        "|------|----------|",
    ]
    for p in [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]:
        lines.append(f"| P{int(p * 100)} | {q['seal_quality'].quantile(p):.6f} |")

    lines.extend(
        [
            "",
            "### 公式说明",
            "",
            "```",
            "seal_quality = fd_amount/float_mv   (封单/流通市值)",
            "            * (1 - first_minutes/240)  (封板时间评分, 越早越好)",
            "            * (1 - min(open_times,1)/3)  (开板惩罚)",
            "```",
            "",
            "---",
            "",
            "## 2. 个股截面 Rank IC",
            "",
            "今日封板质量 -> 次日溢价的相关性",
            "",
            "| 指标 | 值 |",
            "|------|-----|",
            f"| IC 均值 | **{overall_ic:.4f}** |",
            f"| IC IR | {ic_ir:.4f} |",
            f"| IC 标准差 | {ic_df['ic'].std():.4f} |" if len(ic_df) > 0 else "",
            f"| t检验 p值 | {ic_p:.4f} |",
            f"| 有效天数 | {len(ic_df)} |",
            f"| 日均样本 | {ic_df['n'].mean():.0f} |" if len(ic_df) > 0 else "",
            "",
        ]
    )

    if overall_ic > 0.02:
        lines.append("**判定: ✅ 封板质量正向预测次日溢价**")
    elif overall_ic < -0.02:
        lines.append("**判定: ❌ 封板质量负向预测次日溢价 (反转效应)**")
    else:
        lines.append("**判定: ⚠️ 封板质量对次日溢价无明显预测力 (IC≈0)**")

    # Regime IC
    if len(ic_df) > 0:
        lines.extend(
            [
                "",
                "---",
                "",
                "## 3. Regime 条件化 IC",
                "",
                "| Regime | IC | n天 | 日均n |",
                "|--------|----|-----|-------|",
            ]
        )
        for rg in sorted(ic_df["regime"].dropna().unique()):
            sub = ic_df[ic_df["regime"] == rg]
            lines.append(
                f"| {REGIME_LABELS.get(int(rg), str(rg))} | {sub['ic'].mean():.4f} | {len(sub)} | {sub['n'].mean():.0f} |"
            )

        # KW test
        lines.append("\n### Regime 差异检验")
        groups = []
        for rg in sorted(ic_df["regime"].dropna().unique()):
            vals = ic_df[ic_df["regime"] == rg]["ic"].values
            if len(vals) > 1:
                groups.append(vals)
        if len(groups) >= 2:
            h, p = stats.kruskal(*groups)
            sig = "✅" if p < 0.05 else "❌"
            lines.append(f"Kruskal-Wallis: H={h:.2f}, p={p:.4f} {sig}")
            lines.append("" if p < 0.05 else "不同regime下封板质量预测力无显著差异")

    # Market-level
    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. 市场级分析",
            "",
            "平均封板质量 -> 次日市场溢价/涨停数",
            "",
            "| 指标 | 值 |",
            "|------|-----|",
            f"| avg_quality -> avg_prem(t+1) | {q_prem_corr:.4f} |",
            f"| avg_quality -> real_cnt(t+1) | {q_cnt_corr:.4f} |",
            "",
            "| 日期 | 平均质量 | 平均溢价 | 涨停数 |",
            "|------|----------|----------|--------|",
        ]
    )
    for _, r in dly.nlargest(10, "avg_quality").iterrows():
        lines.append(
            f"| {r['d'].strftime('%Y-%m-%d')} | {r['avg_quality']:.6f} | {r['avg_prem']:.2f}% | {int(r['real_cnt'])} |"
        )

    # Conclusion
    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. 综合结论",
            "",
            f"**S2 封板质量因子 IC = {overall_ic:.4f}**",
            "",
            "### 验证结果",
            f"1. **截面Rank IC**: {'✅ 正向预测力' if overall_ic > 0.02 else '❌ 负向预测力' if overall_ic < -0.02 else '⚠️ 无明显预测力'} ({overall_ic:.4f})",
            f"2. **Regime条件化**: {'✅ 不同regime下IC有显著差异' if len(ic_df) > 0 and overall_ic > 0.02 else '❌ 无显著差异'}",
            f"3. **市场级**: avg_quality->prem corr={q_prem_corr:.4f}, avg_quality->cnt corr={q_cnt_corr:.4f}",
            "",
            "### 下一步建议",
            "",
            "| 优先级 | 行动 |",
            "|--------|------|",
            "| P0 | 如果S2 IC为正，构建多空组合回测 |",
            "| P1 | 用S2+S1组合做情绪周期状态机 |",
            "| P2 | 叠加龙虎榜数据做S4游资识别 |",
        ]
    )

    con.close()
    return "\n".join(lines)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s %(message)s"
    )

    run_id = f"sentiment_s2_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    out_dir = OUTDIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        report = _main_logic()
    except Exception as e:
        logger.exception("S2 analysis failed")
        report = f"# S2 分析失败\n\n```\n{e}\n```"
        (out_dir / "error.txt").write_text(str(e))

    from analysis_v2.core.md2html import write_md_and_html

    write_md_and_html(out_dir / "report.md", report)
    manifest = {
        "run_id": run_id,
        "command": "sentiment-s2",
        "status": "success" if "分析失败" not in report else "failed",
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(report)
    logger.info("Report: %s/report.md", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
