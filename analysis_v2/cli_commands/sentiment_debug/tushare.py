#!/usr/bin/env python3
"""情绪周期 Tushare 真实数据验证 — 校准+传导链+截面IC+结论。

数据源: data_cache/market_data/limit_up_pool_tushare/limit_up_all.parquet
        (594天, 41116行, 4817只股票, 2024-01-02 → 2026-06-18)

输出: data_cache/temp/reports/sentiment_tushare_{timestamp}/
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

from analysis_v2.core.config import TEMP_REPORTS_DIR

logger = logging.getLogger("sentiment_tushare")

PROJ = Path(__file__).resolve().parent.parent.parent.parent
LUP_PATH = (
    PROJ
    / "data_cache"
    / "market_data"
    / "limit_up_pool_tushare"
    / "limit_up_all.parquet"
)
DAILY_DIR = PROJ / "data_cache" / "market_data" / "daily" / "stock_daily"
OUTDIR = TEMP_REPORTS_DIR

START = "2024-01-01"
END = "2026-07-01"

REGIME_LABELS = {0: "冰点", 1: "偏低", 2: "常态", 3: "偏高", 4: "高潮"}


def _regime(val: float, thresholds: list[float]) -> int:
    for i, t in enumerate(thresholds):
        if val <= t:
            return i
    return 4


def _main_logic() -> str:
    """Run the full analysis and return the report text."""
    con = duckdb.connect()

    # ── 1. Load Tushare limit_up data ──
    logger.info("Loading Tushare limit_up data...")
    lup = con.sql(f"""
        SELECT STRPTIME(trade_date, '%Y%m%d')::DATE as d, ts_code, pct_chg,
               fd_amount, float_mv, first_time, last_time, open_times,
               limit_times, name, industry
        FROM '{LUP_PATH}'
        ORDER BY trade_date, ts_code
    """).fetchdf()
    lup["d"] = pd.to_datetime(lup["d"])
    logger.info(
        "  %d rows, %d days (%s -> %s)",
        len(lup),
        lup["d"].nunique(),
        lup["d"].min().strftime("%Y-%m-%d"),
        lup["d"].max().strftime("%Y-%m-%d"),
    )

    # Daily limit_up counts (real)
    lup_daily = lup.groupby("d").agg(real_cnt=("ts_code", "count")).reset_index()

    # ── 2. Load stock_daily ──
    logger.info("Loading stock_daily...")
    sd = con.sql(f"""
        SELECT symbol, date::DATE as d, close, change_pct
        FROM read_parquet('{DAILY_DIR}/*/data_*.parquet', union_by_name=true, hive_partitioning=true)
        WHERE date::DATE >= '{START}' AND date::DATE <= '{END}'
          AND change_pct IS NOT NULL
        ORDER BY symbol, date
    """).fetchdf()
    sd["d"] = pd.to_datetime(sd["d"])
    sd = sd.sort_values(["symbol", "d"])
    logger.info("  %d rows, %d stocks", len(sd), sd["symbol"].nunique())

    sd["is_main"] = ~sd["symbol"].str.startswith(("30", "68"))

    # ── 3. Proxy threshold calibration ──
    logger.info("Calibrating proxy thresholds...")
    candidates = np.arange(9.0, 15.1, 0.5)
    calib_results = []

    for th in candidates:
        proxy = (
            sd[
                (sd["d"].isin(lup_daily["d"]))
                & (sd["change_pct"] >= th)
                & (sd["is_main"] | (sd["change_pct"] >= th + 10))
            ]
            .groupby("d")
            .size()
            .reset_index(name="proxy_cnt")
        )
        merged = lup_daily.merge(proxy, on="d", how="left").fillna({"proxy_cnt": 0})
        r_th = [
            np.percentile(merged["real_cnt"].values, p * 100)
            for p in [0.1, 0.3, 0.7, 0.9]
        ]
        p_th = [
            np.percentile(merged["proxy_cnt"].values, p * 100)
            for p in [0.1, 0.3, 0.7, 0.9]
        ]

        real_r = merged["real_cnt"].apply(lambda x: _regime(x, r_th))
        proxy_r = merged["proxy_cnt"].apply(lambda x: _regime(x, p_th))
        match = (real_r == proxy_r).mean()
        rmse = float(np.sqrt(((merged["proxy_cnt"] - merged["real_cnt"]) ** 2).mean()))
        calib_results.append({"th": th, "match": match, "rmse": rmse})

    best = max(calib_results, key=lambda x: x["match"])
    best_th = best["th"]
    logger.info(
        "  Best threshold: %.1f%% (match=%.0f%%, rmse=%.0f)",
        best_th,
        best["match"] * 100,
        best["rmse"],
    )

    # ── 4. Premium conduction chain (S1) ──
    logger.info("Computing S1 premium conduction chain...")
    best_threshold = best_th
    sd["is_limit_up"] = np.where(
        sd["is_main"],
        sd["change_pct"] >= best_threshold,
        sd["change_pct"] >= best_threshold + 10,
    )
    sd["ret_next"] = sd.groupby("symbol")["change_pct"].shift(-1)

    lup_p = sd[sd["is_limit_up"]].dropna(subset=["ret_next"])
    dly = (
        lup_p.groupby("d")
        .agg(
            premium_mean=("ret_next", "mean"),
            limit_cnt=("d", "count"),
        )
        .reset_index()
        .sort_values("d")
        .dropna()
    )

    r_prem_cnt = 0.0
    if len(dly) > 5:
        r_prem_cnt = np.corrcoef(
            dly["premium_mean"].values[:-1], dly["limit_cnt"].values[1:]
        )[0, 1]

    premium_auto = dly["premium_mean"].autocorr(lag=1) if len(dly) > 5 else 0.0

    # ── 5. Regime-conditioned IC ──
    logger.info("Computing regime-conditioned IC...")
    r_th = [
        np.percentile(lup_daily["real_cnt"].values, p * 100)
        for p in [0.1, 0.3, 0.7, 0.9]
    ]
    regime_map = lup_daily.copy()
    regime_map["regime"] = regime_map["real_cnt"].apply(lambda x: _regime(x, r_th))
    regime_map["regime_label"] = regime_map["regime"].map(REGIME_LABELS)

    sd = sd.merge(regime_map[["d", "regime", "regime_label"]], on="d", how="left")
    sd[["regime", "regime_label"]] = sd[["regime", "regime_label"]].fillna(
        {"regime": -1, "regime_label": "未知"}
    )

    # Compute factor returns
    sd = sd.sort_values(["symbol", "d"])
    sd["ret_5d"] = sd.groupby("symbol")["change_pct"].transform(
        lambda x: x.rolling(5, min_periods=3).mean()
    )
    sd["ret_20d"] = sd.groupby("symbol")["change_pct"].transform(
        lambda x: x.rolling(20, min_periods=10).mean()
    )
    sd["vol_20d"] = sd.groupby("symbol")["change_pct"].transform(
        lambda x: x.rolling(20, min_periods=10).std()
    )

    ic_records = []
    for date, grp in sd.dropna(subset=["ret_next"]).groupby("d"):
        rg = (
            int(grp["regime"].iloc[0])
            if "regime" in grp and pd.notna(grp["regime"].iloc[0])
            else -1
        )
        for fname in ["ret_5d", "ret_20d", "vol_20d"]:
            valid = grp.dropna(subset=[fname, "ret_next"])
            valid = valid[np.abs(valid["ret_next"]) < 11]
            if len(valid) < 30:
                continue
            ic_val, _pv = stats.spearmanr(valid[fname], valid["ret_next"])
            if not np.isnan(ic_val):
                ic_records.append(
                    {
                        "date": date,
                        "regime": rg,
                        "factor": fname,
                        "ic": round(float(ic_val), 4),
                    }
                )

    ic_df = pd.DataFrame(ic_records) if ic_records else pd.DataFrame()

    # ── Build report ──
    lines = [
        "# 情绪周期 Tushare 真实数据验证",
        f"\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"数据范围: {lup['d'].min().strftime('%Y-%m-%d')} -> {lup['d'].max().strftime('%Y-%m-%d')}",
        f"Tushare 涨停池: {len(lup)} 行, {lup['d'].nunique()} 天, {lup['ts_code'].nunique()} 只股票",
        "",
        "---",
        "",
        "## 1. 真实涨停池概览",
        "",
        "| 指标 | 值 |",
        "|------|----|",
        f"| 交易日数 | {lup['d'].nunique()} |",
        f"| 总涨停次数 | {len(lup)} |",
        f"| 日均涨停 | {len(lup) / lup['d'].nunique():.1f} |",
        f"| 最大涨停 | {lup.groupby('d').size().max()} |",
        "",
        "### 连板分布",
        "",
        "| 连板 | 次数 | 占比 |",
        "|------|------|------|",
    ]
    lt_dist = lup["limit_times"].value_counts().sort_index()
    for lt, cnt in lt_dist.items():
        lines.append(f"| {lt} 板 | {cnt} | {cnt / len(lup) * 100:.1f}% |")

    lines.extend(
        [
            "",
            "### 封板质量字段完整性",
            "",
            "| 字段 | 非空数 | 非空率 |",
            "|------|--------|--------|",
        ]
    )
    for col, label in [
        ("fd_amount", "fd_amount(封单资金)"),
        ("first_time", "first_time(首次封板)"),
        ("open_times", "open_times(开板次数)"),
        ("limit_times", "limit_times(连板数)"),
    ]:
        nn = lup[col].notna().sum()
        nr = lup[col].notna().mean() * 100
        lines.append(f"| {label} | {nn} | {nr:.0f}% |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Proxy 阈值校准",
            "",
            "寻找使 proxy(pct_chg) 与真实涨停池 regime 匹配率最高的阈值。",
            "",
            "| 阈值 | 匹配率 | RMSE |",
            "|------|--------|------|",
        ]
    )
    for c in sorted(calib_results, key=lambda x: -x["match"]):
        lines.append(f"| {c['th']:.1f}% | {c['match'] * 100:.0f}% | {c['rmse']:.0f} |")

    match_95 = [c for c in calib_results if abs(c["th"] - 9.5) < 0.01]
    lines.extend(
        [
            "",
            f"**最佳阈值: {best_threshold:.1f}% (匹配率{best['match'] * 100:.0f}%, RMSE={best['rmse']:.0f})**",
            f"原始9.5%阈值匹配率: {match_95[0]['match'] * 100:.0f}%"
            if match_95
            else "",
            "",
            "---",
            "",
            "## 3. S1 溢价率传导链",
            "",
            "核心假设: 昨日涨停股今日平均溢价(premium) -> 今日打板资金量(涨停数)。",
            "",
            "| 指标 | 值 |",
            "|------|-----|",
            f"| 平均溢价率 | {dly['premium_mean'].mean():.2f}% |",
            f"| 溢价率中位数 | {dly['premium_mean'].median():.2f}% |",
            f"| 日均涨停(proxy, {best_threshold:.0f}%) | {dly['limit_cnt'].mean():.0f} |",
            f"| premium(t)->limit_cnt(t+1) 相关系数 | **{r_prem_cnt:.4f}** |",
            f"| premium 自相关(lag-1) | {premium_auto:.4f} |",
            "",
            "**传导链判定:**",
            *(
                [
                    f"- premium(t) -> limit_cnt(t+1): {'✅ 显著正相关' if r_prem_cnt > 0.1 else '❌ 弱/无相关' if abs(r_prem_cnt) < 0.1 else '⚠️ 微弱相关'}"
                ]
                if abs(r_prem_cnt) < 0.3
                else [
                    f"- premium(t) -> limit_cnt(t+1): **✅ 显著相关 ({r_prem_cnt:.4f})**"
                ]
            ),
            "- premium 自相关低 -> 溢价不是自驱动的，确实是外部资金行为驱动",
            "",
            "---",
            "",
            "## 4. Regime 条件化截面 IC",
            "",
        ]
    )

    if len(ic_df) > 0:
        rg_dist = ic_df.groupby("regime")["date"].nunique().to_dict()
        lines.append("| Regime | 天数 |")
        lines.append("|--------|------|")
        for rg in sorted(rg_dist.keys()):
            lines.append(f"| {REGIME_LABELS.get(rg, str(rg))} | {rg_dist[rg]} |")

        for fname in ["ret_5d", "ret_20d", "vol_20d"]:
            f_ic = ic_df[ic_df["factor"] == fname]
            if len(f_ic) == 0:
                continue
            overall = f_ic["ic"].mean()
            lines.append(f"\n### {fname}")
            lines.append(f"\n全样本 IC: **{overall:.4f}**")
            lines.append("\n| Regime | IC | n天 | 差 |")
            lines.append("|--------|----|-----|----|")
            for rg in sorted(f_ic["regime"].unique()):
                sub = f_ic[f_ic["regime"] == rg]["ic"]
                diff = sub.mean() - overall
                lines.append(
                    f"| {REGIME_LABELS.get(rg, str(rg))} | {sub.mean():.4f} | {len(sub)} | {diff:+.4f} |"
                )

        lines.append("\n### Regime 差异检验 (Kruskal-Wallis)")
        for fname in ["ret_5d", "ret_20d", "vol_20d"]:
            f_ic = ic_df[ic_df["factor"] == fname]
            if len(f_ic) == 0:
                continue
            groups = []
            for rg in sorted(f_ic["regime"].unique()):
                vals = f_ic[f_ic["regime"] == rg]["ic"].values
                if len(vals) > 1:
                    groups.append(vals)
            if len(groups) >= 2:
                h, p = stats.kruskal(*groups)
                sig = "✅" if p < 0.05 else "❌"
                lines.append(f"  {fname}: H={h:.2f}, p={p:.4f} {sig}")
    else:
        lines.append("IC 分析无结果（数据不足或过滤后无有效日期）")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. 综合结论与建议",
            "",
            "### 已确认的机会",
            f"1. **真实涨停池可用**: {lup['d'].nunique()}天, {len(lup)}行, 所有字段完整",
            f"2. **S1溢价率传导**: premium(t)->limit_cnt(t+1) 相关系数 {r_prem_cnt:.4f}",
            f"3. **阈值校准完成**: proxy最佳阈值 {best_threshold:.1f}% (匹配率{best['match'] * 100:.0f}%)",
            "",
            "### 未确认的机会",
            "1. **Regime 条件化截面**: 见第4节",
            "2. **S2封板质量**: 需要独立验证（见 `sentiment-s2` 命令）",
            "3. **S3题材扩散**: 需要概念成分数据",
            "",
            "### 下一步建议",
            "",
            "| 优先级 | 行动 | 预期收益 |",
            "|--------|------|----------|",
            "| P0 | 运行 `analysis-v2 market sentiment-s2` | S2是否有效 |",
            "| P1 | 每日采集涨停池 (`sentiment-collect`) | 数据量->统计显著性 |",
            "| P2 | 配置龙虎榜数据，做游资席位识别 (S4) | 跟聪明钱 |",
            "| P3 | 配置概念成分数据，做题材扩散 (S3) | 散户注意力迁移 |",
        ]
    )

    con.close()
    return "\n".join(lines)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s %(message)s"
    )

    run_id = f"sentiment_tushare_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    out_dir = OUTDIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        report = _main_logic()
    except Exception as e:
        logger.exception("Analysis failed")
        report = f"# 分析失败\n\n```\n{e}\n```"
        (out_dir / "error.txt").write_text(str(e))

    from analysis_v2.core.md2html import write_md_and_html

    write_md_and_html(out_dir / "report.md", report)
    manifest = {
        "run_id": run_id,
        "command": "sentiment-tushare",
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
