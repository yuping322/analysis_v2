#!/usr/bin/env python3
"""S2 封板质量因子 — 基于 akshare 真实涨停池数据分析。

数据源: data_cache/market_data/limit_up_pool/date=*/limit_up.parquet
       (akshare 实时涨停池, 约10-14天窗口)

输出: data_cache/temp/reports/s2_akshare_{timestamp}/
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

logger = logging.getLogger("s2_akshare")

PROJ = Path(__file__).resolve().parent.parent.parent
DAILY_DIR = PROJ / "data_cache" / "market_data" / "daily" / "stock_daily"
OUTDIR = PROJ / "data_cache" / "temp" / "reports"
LUP_DIR = PROJ / "data_cache" / "market_data" / "limit_up_pool"

START = "2026-06-01"
END = "2026-07-05"


def _seal_quality_from_akshare(row: dict) -> float:
    """Compute seal quality score from akshare row.

    公式: fd_amount/float_mv * (1 - first_minutes/240) * (1 - min(open_times,1)/3)

    akshare fields: 封板资金, 流通市值, 首次封板时间, 炸板次数
    """
    fd = row.get("封板资金", 0)
    fmv = row.get("流通市值", 0)
    ft = row.get("首次封板时间", None)
    ot = row.get("炸板次数", 0)

    if fmv is None or fmv <= 0 or fd is None or pd.isna(fd) or fd <= 0:
        return 0.0

    ratio = fd / fmv

    if ft is not None and not pd.isna(ft) and str(ft).strip():
        ft_str = str(int(ft)).zfill(6)
        try:
            hh = int(ft_str[:2])
            mm = int(ft_str[2:4])
            first_minutes = (hh - 9) * 60 + mm - 30
            if first_minutes < 0:
                first_minutes = 0
            time_score = max(0, 1 - first_minutes / 240)
        except (ValueError, IndexError):
            time_score = 0.5
    else:
        time_score = 0.5

    if ot is not None and not pd.isna(ot):
        open_score = max(0, 1 - min(int(ot), 1) / 3)
    else:
        open_score = 0.8

    return float(ratio * time_score * open_score)


def _main_logic() -> str:
    """Run S2 analysis on akshare data and return report text."""
    con = duckdb.connect()

    # ── 1. Load akshare limit_up data ──
    logger.info("Loading akshare limit_up data...")
    lup_path = f"'{LUP_DIR}/date=*/limit_up.parquet'"
    lup = con.sql(f"""
        SELECT *, date::DATE as d
        FROM read_parquet({lup_path}, union_by_name=true)
        ORDER BY d, 代码
    """).fetchdf()
    lup["d"] = pd.to_datetime(lup["d"])
    logger.info("  %d rows, %d days (%s -> %s)",
                len(lup), lup["d"].nunique(),
                lup["d"].min().strftime("%Y-%m-%d"), lup["d"].max().strftime("%Y-%m-%d"))
    if len(lup) == 0:
        return "# S2 akshare 分析\n\n无数据。请先运行 `analysis-v2 market sentiment-collect --backfill`。"

    # ── 2. Load stock_daily — strip exchange suffix from symbol ──
    logger.info("Loading stock_daily...")
    sd = con.sql(f"""
        SELECT SPLIT_PART(symbol, '.', 1) as code,
               date::DATE as d, close, change_pct, amount
        FROM read_parquet('{DAILY_DIR}/*/data.parquet',
                          union_by_name=true, hive_partitioning=true)
        WHERE date::DATE >= '{START}' AND date::DATE <= '{END}'
          AND change_pct IS NOT NULL
        ORDER BY code, date
    """).fetchdf()
    sd["d"] = pd.to_datetime(sd["d"])
    sd = sd.sort_values(["code", "d"])
    logger.info("  %d rows, %d stocks, %d days",
                len(sd), sd["code"].nunique(), sd["d"].nunique())

    # ── 3. Merge to get next-day return (premium) ──
    logger.info("Computing premium (next-day return)...")
    # Get next-day change_pct for each stock
    sd["ret_next"] = sd.groupby("code")["change_pct"].shift(-1)

    lup["code"] = lup["代码"].astype(str).str.strip()
    lup = lup.merge(
        sd[["code", "d", "ret_next"]],
        on=["code", "d"],
        how="left",
    )

    matched = lup["ret_next"].notna().sum()
    logger.info("  Matched lup->sd: %d / %d (%.0f%%)", matched, len(lup), matched / len(lup) * 100)

    # ── 4. Compute seal quality scores ──
    logger.info("Computing seal quality scores...")
    lup["seal_quality"] = lup.apply(_seal_quality_from_akshare, axis=1)

    # ── 5. Market-level analysis ──
    logger.info("Market-level analysis...")
    dly = lup.dropna(subset=["ret_next"]).groupby("d").agg(
        premium_mean=("ret_next", "mean"),
        limit_cnt=("d", "count"),
        seal_quality_mean=("seal_quality", "mean"),
    ).reset_index().sort_values("d").dropna()

    sq_prem_corr = np.nan
    prem_cnt_corr = np.nan
    if len(dly) > 5:
        arr = dly[["seal_quality_mean", "premium_mean", "limit_cnt"]].values
        valid_sq = ~(np.isnan(arr[:-1, 0]) | np.isnan(arr[1:, 1]))
        if valid_sq.sum() > 5:
            sq_prem_corr = float(np.corrcoef(arr[:-1, 0][valid_sq], arr[1:, 1][valid_sq])[0, 1])
        valid_prem = ~(np.isnan(arr[:-1, 1]) | np.isnan(arr[1:, 2]))
        if valid_prem.sum() > 5:
            prem_cnt_corr = float(np.corrcoef(arr[:-1, 1][valid_prem], arr[1:, 2][valid_prem])[0, 1])

    # ── 6. Cross-sectional S2 IC ──
    logger.info("Cross-sectional S2 IC...")
    valid = lup.dropna(subset=["seal_quality", "ret_next"])
    valid = valid[np.abs(valid["ret_next"]) < 11]

    ic_records = []
    for date, grp in valid.groupby("d"):
        if len(grp) < 10:
            continue
        ic_val, pv = stats.spearmanr(grp["seal_quality"], grp["ret_next"])
        if not np.isnan(ic_val):
            ic_records.append({
                "date": date,
                "ic": round(float(ic_val), 4),
                "p": round(float(pv), 4),
                "n": len(grp),
            })
    ic_df = pd.DataFrame(ic_records) if ic_records else pd.DataFrame()

    # ── 7. Quintile analysis ──
    logger.info("Quintile analysis...")
    valid = lup.dropna(subset=["seal_quality", "ret_next"])
    valid = valid[np.abs(valid["ret_next"]) < 11]
    quintile_stats = pd.DataFrame()
    if len(valid) > 50:
        try:
            valid["sq_quintile"] = pd.qcut(valid["seal_quality"], 5, labels=False, duplicates="drop")
            quintile_stats = valid.groupby("sq_quintile").agg(
                cnt=("ret_next", "count"),
                prem_mean=("ret_next", "mean"),
                prem_std=("ret_next", "std"),
            ).reset_index()
        except Exception:
            pass

    # ── 8. Seal quality vs limit_times ──
    logger.info("Seal quality vs limit_times...")
    lt_analysis = lup.groupby("连板数").agg(
        count=("代码", "count"),
        sq_mean=("seal_quality", "mean"),
        sq_std=("seal_quality", "std"),
    ).reset_index().sort_values("连板数")

    # ── 9. Industry-level ──
    logger.info("Industry-level...")
    ind_analysis = lup.groupby("所属行业").agg(
        count=("代码", "count"),
        sq_mean=("seal_quality", "mean"),
        prem_mean=("ret_next", "mean"),
    ).reset_index().sort_values("sq_mean", ascending=False).head(15)

    # ── Build report ──
    lines = [
        "# S2 封板质量因子 — akshare 真实涨停池验证",
        "",
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"数据范围: {lup['d'].min().strftime('%Y-%m-%d')} -> {lup['d'].max().strftime('%Y-%m-%d')}",
        f"涨停池: {len(lup)} 行, {lup['d'].nunique()} 天, {lup['代码'].nunique()} 只股票",
        f"匹配到日回报: {lup['ret_next'].notna().sum()} 行（后{len(lup[lup['d'] >= sd['d'].max() - pd.Timedelta(days=3)])}天无stock_daily数据）",
        "",
        "---",
        "",
        "## 1. 数据概览",
        "",
        "| 指标 | 值 |",
        "|------|----|",
        f"| 交易日数 | {lup['d'].nunique()} |",
        f"| 总涨停次数 | {len(lup)} |",
        f"| 日均涨停 | {len(lup)/lup['d'].nunique():.1f} |",
        f"| stock_daily最新日期 | {sd['d'].max().strftime('%Y-%m-%d')} |",
        "",
        "### 连板分布",
        "",
        "| 连板数 | 次数 | 占比 | 平均封板质量 |",
        "|--------|------|------|-------------|",
    ]
    for _, r in lt_analysis.iterrows():
        lines.append(f"| {int(r['连板数'])} 板 | {int(r['count'])} | {r['count']/len(lup)*100:.1f}% | {r['sq_mean']:.6f} |")

    lines.extend([
        "",
        "---",
        "",
        "## 2. S2 封板质量——截面IC分析",
        "",
        f"有效天数(>=10个涨停样本): {len(ic_df)} / {valid['d'].nunique()}",
    ])

    if len(ic_df) > 0:
        ic_mean = ic_df["ic"].mean()
        ic_std = ic_df["ic"].std()
        ic_ir = ic_mean / ic_std if ic_std > 0 else 0
        pos_ratio = (ic_df["ic"] > 0).mean()
        t_stat, p_val = stats.ttest_1samp(ic_df["ic"], 0)
        sig = "✅" if p_val < 0.05 else "❌"

        lines.extend([
            "",
            "| 指标 | 值 |",
            "|------|-----|",
            f"| 平均IC | {ic_mean:.4f} |",
            f"| IC标准差 | {ic_std:.4f} |",
            f"| IC_IR | {ic_ir:.4f} |",
            f"| 正IC比例 | {pos_ratio:.1%} |",
            f"| t检验(p) | {p_val:.4f} {sig} |",
            "",
            "### 逐日IC",
            "",
            "| 日期 | IC | p值 | 样本数 |",
            "|------|----|-----|-------|",
        ])
        for _, r in ic_df.iterrows():
            d_str = r["date"].strftime("%m-%d") if hasattr(r["date"], "strftime") else str(r["date"])
            lines.append(f"| {d_str} | {r['ic']:.4f} | {r['p']:.4f} | {int(r['n'])} |")

        if len(quintile_stats) > 0:
            lines.extend([
                "",
                "### 封板质量分组——次日溢价",
                "",
                "| 分组(Q1低→Q5高) | 样本 | 次日溢价均值 | 标准差 |",
                "|-----------------|------|-------------|-------|",
            ])
            for _, r in quintile_stats.iterrows():
                lines.append(f"| Q{int(r['sq_quintile'])+1} | {int(r['cnt'])} | {r['prem_mean']:.2f}% | {r['prem_std']:.2f}% |")
            q1 = quintile_stats[quintile_stats["sq_quintile"] == 0]
            q5 = quintile_stats[quintile_stats["sq_quintile"] == quintile_stats["sq_quintile"].max()]
            if len(q1) > 0 and len(q5) > 0:
                spread = q5["prem_mean"].values[0] - q1["prem_mean"].values[0]
                lines.append(f"\n**Q5-Q1 spread**: {spread:.2f}%")
    else:
        lines.append("\n⚠️ 样本不足(需要>=10只/天)")

    lines.extend([
        "",
        "---",
        "",
        "## 3. 市场层面的传导链",
        "",
        "| 传导链 | 相关系数 | 说明 |",
        "|--------|---------|------|",
    ])

    def fmt_corr(v):
        if v is None or np.isnan(v):
            return "N/A"
        tag = "✅" if abs(v) > 0.2 else "❌" if abs(v) < 0.1 else "⚠️"
        return f"{v:.4f} {tag}"

    lines.append(f"| seal_quality(t) → premium(t+1) | {fmt_corr(sq_prem_corr)} | S2:今日封板质量→明日溢价 |")
    lines.append(f"| premium(t) → limit_count(t+1) | {fmt_corr(prem_cnt_corr)} | S1:今日溢价→明日打板资金 |")

    # Daily table
    lines.extend([
        "",
        "### 逐日数据",
        "",
        "| 日期 | 涨停数 | 平均封板质量 | 平均溢价 |",
        "|------|-------|-------------|---------|",
    ])
    for _, r in dly.iterrows():
        d_str = r["d"].strftime("%m-%d")
        lines.append(f"| {d_str} | {int(r['limit_cnt'])} | {r['seal_quality_mean']:.6f} | {r['premium_mean']:.2f}% |")

    lines.extend([
        "",
        "---",
        "",
        "## 4. 行业分布",
        "",
        "封板质量最高的15个行业:",
        "",
        "| 行业 | 涨停 | 平均封板质量 | 平均次日溢价 |",
        "|------|------|-------------|-------------|",
    ])
    for _, r in ind_analysis.iterrows():
        prem_str = f"{r['prem_mean']:.2f}%" if pd.notna(r['prem_mean']) else "N/A"
        lines.append(f"| {r['所属行业']} | {int(r['count'])} | {r['sq_mean']:.6f} | {prem_str} |")

    lines.extend([
        "",
        "---",
        "",
        "## 5. 与Proxy结果对比",
        "",
        "| 维度 | Proxy(stock_daily) | 真实涨停池(akshare) |",
        "|------|-------------------|-------------------|",
        f"| 数据天数 | 597天 (2024-2026) | {lup['d'].nunique()}天 |",
        f"| S1溢价率传导 | 0.48 ✅ | {fmt_corr(prem_cnt_corr)} |",
        f"| S2封板质量截面IC | 无对应数据 | 见第2节 |",
        "",
        "### 关键洞察",
        "",
        "1. **Proxy vs 真实**: stock_daily无法区分涨停和接近涨停(9.9%)，导致regime判断偏差",
        "2. **S2只能在真实数据上运行**: 需要封板资金、首次封板时间等字段",
        "3. **数据量限制**: akshare仅~2周窗口，统计显著性受限",
        "4. **stock_daily数据延迟**: 最新数据到{sd['d'].max().strftime('%Y-%m-%d')}，而akshare数据可到当日",
    ])

    con.close()
    return "\n".join(lines)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s %(message)s")

    run_id = f"s2_akshare_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    out_dir = OUTDIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        report = _main_logic()
    except Exception as e:
        logger.exception("Analysis failed")
        report = f"# 分析失败\n\n```\n{e}\n```"
        (out_dir / "error.txt").write_text(str(e))

    (out_dir / "report.md").write_text(report, encoding="utf-8")
    manifest = {
        "run_id": run_id,
        "command": "s2_akshare",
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
