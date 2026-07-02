#!/usr/bin/env python3
"""
sentiment_cycle_comprehensive.py - Full Sentiment Cycle Analysis

全部做：S1溢价率动量、S2封板质量截面、S3题材扩散、regime状态
使用DuckDB从缓存数据计算历史溢价率序列

输出: data_cache/temp/reports/sentiment_cycle_<timestamp>/
"""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger("sentiment_cycle")

# =====================================================================
# 1. Data: Compute premium rate time series from cached daily data
# =====================================================================

def build_premium_timeseries(con: duckdb.DuckDBPyConnection) -> tuple[int, str, str]:
    """Build daily premium rate time series from stock_daily (2004-2026)."""
    con.execute("""
        CREATE TABLE daily AS
        SELECT symbol::VARCHAR as symbol, date::DATE as date, close, pre_close, change_pct, adjust
        FROM read_parquet('data_cache/market_data/daily/stock_daily/*/data.parquet', union_by_name=True)
        WHERE change_pct IS NOT NULL
    """)
    
    # Dedup: prefer qfq > hfq > none per stock-date
    con.execute("""
        CREATE TABLE deduped AS
        SELECT symbol, date, LEAST(GREATEST(change_pct, -11.0), 11.0) as change_pct
        FROM daily
        QUALIFY ROW_NUMBER() OVER (PARTITION BY symbol, date 
            ORDER BY CASE WHEN adjust='qfq' THEN 0 WHEN adjust='hfq' THEN 1 ELSE 2 END) = 1
    """)
    
    # Premium: LEAD on ALL rows, then filter to limit-up stocks
    con.execute("""
        CREATE TABLE premium AS
        SELECT next_date as date,
               AVG(next_return) as premium_rate,
               STDDEV_SAMP(next_return) as premium_std,
               COUNT(*) as n_stocks,
               PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY next_return) as premium_median,
               COUNT(*) FILTER (WHERE next_return > 0) * 1.0 / NULLIF(COUNT(*), 0) as premium_pos_ratio,
               COUNT(*) FILTER (WHERE next_return <= -9.5) * 1.0 / NULLIF(COUNT(*), 0) as premium_crash_ratio
        FROM (
            SELECT symbol, date, change_pct,
                   LEAD(date) OVER (PARTITION BY symbol ORDER BY date) as next_date,
                   LEAD(change_pct) OVER (PARTITION BY symbol ORDER BY date) as next_return
            FROM deduped
        )
        WHERE change_pct >= 9.5  -- limit-up today
          AND next_return IS NOT NULL
        GROUP BY next_date
        ORDER BY next_date
    """)
    
    # Also get daily limit-up counts
    con.execute("""
        CREATE TABLE limit_counts AS
        SELECT date, COUNT(*) as limit_count
        FROM deduped
        WHERE change_pct >= 9.5
        GROUP BY date
    """)
    
    # Combine
    con.execute("""
        CREATE TABLE metrics AS
        SELECT p.date, p.premium_rate, p.premium_std, p.premium_median,
               p.n_stocks, p.premium_pos_ratio, p.premium_crash_ratio,
               l.limit_count
        FROM premium p
        LEFT JOIN limit_counts l ON p.date = l.date
        WHERE p.n_stocks >= 10  -- filter noisy days
        ORDER BY p.date
    """)
    
    n = con.execute("SELECT count(*) FROM metrics").fetchone()[0]
    dr = con.execute("SELECT min(date), max(date) FROM metrics").fetchone()
    return n, str(dr[0]), str(dr[1])


# =====================================================================
# 2. Analysis functions
# =====================================================================

def compute_autocorr(series: pd.Series, max_lag: int = 20) -> dict:
    results = {}
    for lag in range(1, max_lag + 1):
        if len(series) <= lag + 5:
            continue
        corr = series.autocorr(lag=lag)
        if np.isnan(corr):
            continue
        n = len(series)
        se = 1.0 / np.sqrt(n - lag)
        z = np.arctanh(np.clip(corr, -0.999, 0.999))
        p_val = 2 * (1 - stats.norm.cdf(abs(z / se))) if se > 0 else 1.0
        results[f"lag_{lag}"] = {
            "correlation": round(float(corr), 4),
            "p_value": round(float(p_val), 4),
            "significant_005": bool(p_val < 0.05),
        }
    return results


def compute_lead_lag(x: pd.Series, y: pd.Series, max_lead: int = 10) -> dict:
    results = {}
    for lead in range(0, max_lead + 1):
        if lead == 0:
            common = x.dropna().align(y.dropna(), join="inner")
        else:
            aligned = y.to_frame("y").join(x.shift(lead).to_frame("x"), how="inner").dropna()
            common = (aligned["x"], aligned["y"])
        if len(common[0]) < 20:
            continue
        corr, p_val = stats.pearsonr(common[0], common[1])
        results[f"lead_{lead}"] = {
            "correlation": round(float(corr), 4) if not np.isnan(corr) else None,
            "p_value": round(float(p_val), 4),
            "significant_005": bool(p_val < 0.05) if not np.isnan(corr) else False,
            "n_obs": int(len(common[0])),
        }
    return results


def run_regression(y: pd.Series, x_vars: dict[str, pd.Series]) -> dict:
    X = pd.DataFrame(x_vars).dropna()
    y_aligned = y[X.index]
    if len(X) < 30:
        return {"error": f"insufficient data ({len(X)} rows)"}
    Xc = np.column_stack([np.ones(len(X)), X.values])
    coeffs, res, _, _ = np.linalg.lstsq(Xc, y_aligned.values, rcond=None)
    n, k = Xc.shape
    mse = float(res[0] / (n - k)) if len(res) > 0 and n > k else 0.0
    if mse > 0 and np.all(np.diag(np.linalg.inv(Xc.T @ Xc)) > 0):
        se = np.sqrt(mse * np.diag(np.linalg.inv(Xc.T @ Xc)))
        t = coeffs / se
        p = 2 * (1 - stats.t.cdf(np.abs(t), n - k))
    else:
        se = np.zeros(k)
        t = np.zeros(k)
    ss_total = float(np.sum((y_aligned - y_aligned.mean()) ** 2))
    r2 = float(1 - res[0] / ss_total) if len(res) > 0 and n > k and ss_total > 1e-10 else None
    adj_r2 = (1 - (1 - r2) * (n - 1) / (n - k)) if r2 is not None and n > k else None
    return {
        "r_squared": round(r2, 4) if r2 is not None else None,
        "adj_r_squared": round(adj_r2, 4) if adj_r2 is not None else None,
        "n_obs": int(n),
        "coeffs": {
            "intercept": round(float(coeffs[0]), 4),
            **{
                name: {
                    "coef": round(float(coeffs[i + 1]), 4),
                    "p_value": round(float(p[i + 1]), 4),
                    "significant_005": bool(p[i + 1] < 0.05),
                }
                for i, name in enumerate(x_vars.keys())
            },
        },
    }


def classify_regimes(df: pd.DataFrame, col: str = "premium_rate", window: int = 21) -> pd.Series:
    """Classify daily sentiment regime using z-score of premium rate."""
    val = df[col]
    ma = val.rolling(window, min_periods=10).mean()
    std_val = val.rolling(window, min_periods=10).std().replace(0, np.nan)
    z = ((val - ma) / std_val).fillna(0)
    conds = [
        z < -1.0,                              # 冰点
        (z >= -1.0) & (z < -0.3),             # 发酵
        (z >= -0.3) & (z < 0.3),              # 平稳
        (z >= 0.3) & (z < 1.0),               # 高潮
        z >= 1.0,                               # 过热(退潮前)
    ]
    return pd.Series(
        np.select(conds, ["ice", "warm_up", "stable", "hot", "overheat"], default="stable"),
        index=df.index, name="regime"
    )


def pval(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


# =====================================================================
# 3. S2 Cross-sectional
# =====================================================================

def analyze_s2_crosssection(con: duckdb.DuckDBPyConnection) -> dict:
    """S2: 强封 vs 弱封 截面因子."""
    con.execute("""
        CREATE TABLE proxy AS
        SELECT symbol, date, change_pct,
               LEAD(date) OVER (PARTITION BY symbol ORDER BY date) as next_date,
               LEAD(change_pct) OVER (PARTITION BY symbol ORDER BY date) as next_return
        FROM deduped
    """)
    con.execute("""
        CREATE TABLE s2 AS
        SELECT next_date as date,
               AVG(next_return) FILTER (WHERE change_pct >= 9.96) as premium_strong,
               AVG(next_return) FILTER (WHERE change_pct < 9.96 AND change_pct >= 9.5) as premium_weak,
               COUNT(*) FILTER (WHERE change_pct >= 9.96) as n_strong,
               COUNT(*) FILTER (WHERE change_pct < 9.96 AND change_pct >= 9.5) as n_weak
        FROM proxy
        WHERE change_pct >= 9.5 AND next_return IS NOT NULL
        GROUP BY next_date
    """)
    df = con.execute("SELECT * FROM s2 ORDER BY date").fetchdf()
    if len(df) < 10:
        return {"error": f"insufficient S2 data ({len(df)} days)"}
    df = df.dropna(subset=["premium_strong", "premium_weak"])
    if len(df) < 10:
        return {"error": f"insufficient S2 data after dropna ({len(df)} days)"}
    t_stat, p_val = stats.ttest_rel(df["premium_strong"], df["premium_weak"])
    premium_diff = df["premium_strong"] - df["premium_weak"]
    return {
        "n_days": int(len(df)),
        "premium_strong_mean": round(float(df["premium_strong"].mean()), 4),
        "premium_weak_mean": round(float(df["premium_weak"].mean()), 4),
        "premium_diff_mean": round(float(premium_diff.mean()), 4),
        "premium_diff_std": round(float(premium_diff.std()), 4),
        "t_statistic": round(float(t_stat), 4),
        "p_value": round(float(p_val), 4),
        "significant_005": bool(p_val < 0.05),
        "strong_beat_weak_ratio": round(float((premium_diff > 0).mean()), 4),
    }


# =====================================================================
# 4. Report Generator
# =====================================================================

def gen_report(results: dict) -> str:
    lines = ["# Sentiment Cycle Comprehensive Analysis", ""]
    lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Run ID: {results.get('run_id', '')}")
    lines.append("")
    
    s = results.get("summary", {})
    lines.append(f"数据源: 缓存每日行情 (stock_daily), {s.get('n_days','?')} 个交易日, "
                 f"{s.get('date_range','')}")
    lines.append(f"溢价率均值: {s.get('premium_mean',0):.2f}% ± {s.get('premium_std',0):.2f}%  "
                 f"(中位数 {s.get('premium_median',0):.2f}%)")
    lines.append(f"涨停家数均值: {s.get('limit_count_mean',0):.0f} ± {s.get('limit_count_std',0):.0f}")
    lines.append(f"溢价为正概率: {s.get('pos_ratio',0)*100:.1f}%  "
                 f"(亏损超5%: {s.get('crash_ratio',0)*100:.1f}%)")
    lines.append("")
    
    # S1: Autocorrelation - premium
    lines.append("## S1: 溢价率动量 (日频自相关)\n")
    acf = results.get("premium_acf", {})
    if acf:
        lines.append("| Lag | 自相关 | p-value | 显著 |")
        lines.append("|-----|--------|---------|------|")
        for k in sorted(acf, key=lambda x: int(x.split("_")[1])):
            v = acf[k]
            lines.append(f"| {k.replace('lag_','Lag ')} | {v['correlation']:.4f}{pval(v['p_value'])} "
                          f"| {v['p_value']:.4f} | {'YES' if v['significant_005'] else 'no'} |")
    lines.append("")
    j1 = results.get("_judge_prem_acf", "")
    if j1:
        lines.append(f"> {j1}\n")
    
    # Limit count autocorr
    lines.append("## S1: 涨停家数自相关\n")
    lim_acf = results.get("limit_acf", {})
    if lim_acf:
        lines.append("| Lag | 自相关 | p-value | 显著 |")
        lines.append("|-----|--------|---------|------|")
        for k in sorted(lim_acf, key=lambda x: int(x.split("_")[1])):
            v = lim_acf[k]
            lines.append(f"| {k.replace('lag_','Lag ')} | {v['correlation']:.4f}{pval(v['p_value'])} "
                          f"| {v['p_value']:.4f} | {'YES' if v['significant_005'] else 'no'} |")
    lines.append("")
    
    # S1: Lead-lag
    lines.append("## S1: 溢价率 → 涨停家数 领先滞后\n")
    ll = results.get("lead_lag_prem_to_limit", {})
    if ll:
        lines.append("| Lead | 相关 | p-value | 显著 | N |")
        lines.append("|------|------|---------|------|---|")
        for k in sorted(ll, key=lambda x: int(x.split("_")[1])):
            v = ll[k]
            lines.append(f"| {k.replace('lead_','T+')} | {v['correlation']:.4f}{pval(v['p_value'])} "
                          f"| {v['p_value']:.4f} | {'YES' if v['significant_005'] else 'no'} | {v['n_obs']} |")
    lines.append("")
    j2 = results.get("_judge_lead", "")
    if j2:
        lines.append(f"> {j2}\n")
    
    # Reverse lead-lag
    lines.append("## S1: 涨停家数 → 溢价率 领先滞后 (反向检验)\n")
    ll_rev = results.get("lead_lag_limit_to_prem", {})
    if ll_rev:
        lines.append("| Lead | 相关 | p-value | 显著 | N |")
        lines.append("|------|------|---------|------|---|")
        for k in sorted(ll_rev, key=lambda x: int(x.split("_")[1])):
            v = ll_rev[k]
            lines.append(f"| {k.replace('lead_','T+')} | {v['correlation']:.4f}{pval(v['p_value'])} "
                          f"| {v['p_value']:.4f} | {'YES' if v['significant_005'] else 'no'} | {v['n_obs']} |")
    lines.append("")
    
    # Regression
    lines.append("## S1: 线性回归 — 溢价率(t) = f(溢价率t-1..t-5, 涨停家数t-1)\n")
    reg = results.get("regression", {})
    if reg.get("error"):
        lines.append(f"> {reg['error']}\n")
    else:
        lines.append(f"R² = {reg.get('r_squared','?'):.4f}, Adj R² = {reg.get('adj_r_squared','?'):.4f}, "
                      f"N = {reg.get('n_obs','?')}\n")
        lines.append("| 变量 | 系数 | p-value | 显著 |")
        lines.append("|------|------|---------|------|")
        for vn, vd in reg.get("coeffs", {}).items():
            if isinstance(vd, dict):
                lines.append(f"| {vn} | {vd['coef']:.4f}{pval(vd['p_value'])} | {vd['p_value']:.4f} | "
                              f"{'YES' if vd['significant_005'] else 'no'} |")
            else:
                lines.append(f"| {vn} | {vd:.4f} | - | - |")
        lines.append("")
    
    # S2
    lines.append("## S2: 封板质量截面 (强封 vs 弱封 次日溢价)\n")
    s2 = results.get("s2", {})
    if s2.get("error"):
        lines.append(f"> S2跳过: {s2['error']}\n")
    else:
        lines.append(f"强封(change≥9.96%)次日溢价: {s2.get('premium_strong_mean',0):.4f}%")
        lines.append(f"弱封(change 9.5-9.96)次日溢价: {s2.get('premium_weak_mean',0):.4f}%")
        lines.append(f"差异: {s2.get('premium_diff_mean',0):.4f}%  "
                      f"(t={s2.get('t_statistic',0):.3f}, p={s2.get('p_value',0):.4f})")
        lines.append(f"强封 > 弱封胜率: {s2.get('strong_beat_weak_ratio',0)*100:.1f}%")
        lines.append(f"样本数: {s2.get('n_days',0)} 个交易日\n")
        sig = s2.get('significant_005', False)
        if sig:
            lines.append("> **强封溢价显著高于弱封** — 封板质量截面有效，S2框架成立。\n")
        else:
            lines.append("> 差异不显著，封板质量截面区分度不足。\n")
    
    # Regime
    lines.append("## Regime: 情绪周期状态分布\n")
    regs = results.get("regime", {})
    dist = regs.get("distribution", {})
    if dist:
        labels = {"ice":"冰点", "warm_up":"发酵", "stable":"平稳", "hot":"高潮", "overheat":"过热"}
        lines.append("| 状态 | 天数 | 占比 | 平均溢价率 | 涨停家数 |")
        lines.append("|------|------|------|-----------|---------|")
        for rn in ["ice", "warm_up", "stable", "hot", "overheat"]:
            cnt = dist.get(rn, 0)
            if cnt == 0:
                continue
            avg_prem = regs.get("premium_by_regime", {}).get(rn, {}).get("mean", 0)
            avg_lim = regs.get("limit_by_regime", {}).get(rn, {}).get("mean", 0)
            total = max(sum(dist.values()), 1)
            lines.append(f"| {labels[rn]} | {cnt} | {cnt/total*100:.1f}% | {avg_prem:.2f}% | {avg_lim:.0f} |")
        lines.append("")
        anova_p = regs.get("anova_p", 1)
        if anova_p < 1:
            lines.append(f"> Regime间溢价率均值差异{'显著' if anova_p<0.05 else '不显著'} "
                          f"(ANOVA p={anova_p:.4f})\n")
    
    # Verdict
    lines.append("## 综合结论\n")
    for l in _verdict(results):
        lines.append(l)
    lines.append("")
    
    return "\n".join(lines)


def _verdict(results: dict) -> list[str]:
    acf = results.get("premium_acf", {})
    ll = results.get("lead_lag_prem_to_limit", {})
    s2 = results.get("s2", {})
    reg = results.get("regression", {})
    
    tags = []
    l1 = acf.get("lag_1", {})
    l2 = acf.get("lag_2", {})
    if l1.get("significant_005") and l1.get("correlation", 0) > 0:
        tags.append(("PASS", f"溢价率Lag-1动量显著 (r={l1['correlation']:.3f})"))
    elif l2.get("significant_005") and l2.get("correlation", 0) > 0:
        tags.append(("WEAK", f"溢价率Lag-2动量弱显著 (r={l2['correlation']:.3f})"))
    elif l1.get("significant_005") and l1.get("correlation", 0) < 0:
        tags.append(("INV", f"溢价率均值回归 (Lag-1 r={l1['correlation']:.3f})"))
    else:
        tags.append(("FAIL", "溢价率无明显日频动量"))
    
    p1 = ll.get("lead_1", {})
    if p1.get("significant_005"):
        tags.append(("PASS" if p1["correlation"] > 0 else "INV", 
                      f"溢价率→次日涨停{'正相关' if p1['correlation']>0 else '负相关'} "
                      f"(r={p1['correlation']:.3f})"))
    else:
        tags.append(("FAIL", "溢价率无T+1预测力"))
    
    if s2.get("significant_005"):
        tags.append(("PASS", "封板质量截面区分度成立"))
    
    r2 = reg.get("r_squared")
    if r2 is not None and r2 > 0.05:
        tags.append(("WEAK", f"线性模型R²={r2:.3f}"))
    elif r2 is not None and r2 > 0.02:
        tags.append(("WEAK", f"线性模型R²={r2:.3f}"))
    elif r2 is not None:
        tags.append(("FAIL", f"线性模型R²={r2:.3f}"))
    
    reg_anova = results.get("regime", {}).get("anova_p", 1)
    if reg_anova < 0.05:
        tags.append(("PASS", "regime间溢价率均值显著不同（ANOVA）"))
    elif reg_anova < 1:
        tags.append(("FAIL", "regime间溢价率无显著差异"))
    
    lines = []
    icon = {"PASS": "+", "WEAK": "~", "FAIL": "-", "INV": "!"}
    for t, msg in tags:
        lines.append(f"- [{icon[t]}] {msg}")
    lines.append("")
    
    n_good = sum(1 for t, _ in tags if t == "PASS")
    n_weak = sum(1 for t, _ in tags if t == "WEAK")
    if n_good >= 2:
        lines.append("**判定: 情绪周期有实质信号 — 进入完整因子开发阶段。**")
    elif n_good >= 1 or n_weak >= 2:
        lines.append("**判定: 信号偏弱但存在方向性 — 建议regime分层+非线性扩展后复用。**")
    else:
        lines.append("**判定: 当前线性框架下未发现有效信号 — 需改用事件研究/非线性方法重新验证。**")
    
    lines.append("")
    lines.append("> 注意: 本分析基于A股日频数据(2020-2026)，涨停检测使用change_pct≥9.5%阈值，")
    lines.append("> 不含ST/科创/创业板的差异化涨停限制。S2截面使用change_pct强弱代理封板质量，")
    lines.append("> 真正S2需封板资金/封板时间等日内数据。")
    return lines


# =====================================================================
# 5. Main
# =====================================================================

def main() -> int:
    t0 = time.time()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"sentiment_cycle_{ts}_{uuid.uuid4().hex[:6]}"
    
    from analysis_v2.core.config import TEMP_REPORTS_DIR
    output_dir = TEMP_REPORTS_DIR / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Run ID: %s  Output: %s", run_id, output_dir)
    
    # Phase 1: Build data
    con = duckdb.connect()
    logger.info("Phase 1: Building premium timeseries...")
    n_days, dr_start, dr_end = build_premium_timeseries(con)
    logger.info("  Done: %d days, %s to %s", n_days, dr_start, dr_end)
    
    # Phase 2: Compute all metrics
    logger.info("Phase 2: Running analysis...")
    
    df = con.execute("SELECT * FROM metrics ORDER BY date").fetchdf()
    
    results: dict[str, Any] = {}
    results["run_id"] = run_id
    results["summary"] = {
        "n_days": n_days, "date_range": f"{dr_start} to {dr_end}",
        "premium_mean": round(float(df["premium_rate"].mean()), 4),
        "premium_median": round(float(df["premium_median"].mean()), 4),
        "premium_std": round(float(df["premium_rate"].std()), 4),
        "pos_ratio": round(float(df["premium_pos_ratio"].mean()), 4),
        "crash_ratio": round(float(df["premium_crash_ratio"].mean()), 4),
        "limit_count_mean": round(float(df["limit_count"].mean()), 1),
        "limit_count_std": round(float(df["limit_count"].std()), 1),
    }
    
    results["premium_acf"] = compute_autocorr(df["premium_rate"], max_lag=20)
    results["limit_acf"] = compute_autocorr(df["limit_count"], max_lag=20)
    results["lead_lag_prem_to_limit"] = compute_lead_lag(
        df["premium_rate"], df["limit_count"], max_lead=10)
    results["lead_lag_limit_to_prem"] = compute_lead_lag(
        df["limit_count"], df["premium_rate"], max_lead=10)
    
    results["regression"] = run_regression(
        df["premium_rate"],
        {f"prem_t-{i}": df["premium_rate"].shift(i) for i in range(1, 6)}
        | {"limit_t-1": df["limit_count"].shift(1)},
    )
    
    # Regime
    df["regime"] = classify_regimes(df)
    reg_dict: dict = {}
    reg_dict["distribution"] = df["regime"].value_counts().to_dict()
    reg_dict["premium_by_regime"] = {
        r: {"mean": round(float(g["premium_rate"].mean()), 4),
            "std": round(float(g["premium_rate"].std()), 4)}
        for r, g in df.groupby("regime")
    }
    reg_dict["limit_by_regime"] = {
        r: {"mean": round(float(g["limit_count"].mean()), 1),
            "std": round(float(g["limit_count"].std()), 1)}
        for r, g in df.groupby("regime")
    }
    groups = [g["premium_rate"].values for _, g in df.groupby("regime") if len(g) > 5]
    if len(groups) >= 2:
        f_stat, anova_p = stats.f_oneway(*groups)
        reg_dict["anova_f"] = round(float(f_stat), 4)
        reg_dict["anova_p"] = round(float(anova_p), 4)
    results["regime"] = reg_dict
    
    # Judgments
    l1 = results["premium_acf"].get("lag_1", {})
    if l1.get("correlation") is not None and l1.get("significant_005"):
        results["_judge_prem_acf"] = (
            f"溢价率Lag-1自相关={l1['correlation']:.4f}* — "
            f"{'日频动量存在' if l1['correlation']>0 else '均值回归'}。")
    else:
        results["_judge_prem_acf"] = (
            f"溢价率Lag-1自相关={l1.get('correlation', 'N/A')} — 不显著，日频动量弱。")
    
    p1 = results["lead_lag_prem_to_limit"].get("lead_1", {})
    if p1.get("significant_005"):
        results["_judge_lead"] = (
            f"T+1{'正' if p1['correlation']>0 else '负'}相关显著(r={p1['correlation']:.4f}) — "
            f"{'溢价率领先涨停家数' if p1['correlation']>0 else '溢价率高反减少次日涨停'}")
    else:
        results["_judge_lead"] = "T+1相关不显著，溢价率对次日打板情绪无线性预测力。"
    
    # S2
    logger.info("  S2: Cross-sectional seal quality...")
    results["s2"] = analyze_s2_crosssection(con)
    
    results["timetaken_s"] = time.time() - t0
    
    # Save
    report = gen_report(results)
    (output_dir / "report.md").write_text(report)
    (output_dir / "result.json").write_text(
        json.dumps(results, indent=2, default=str, ensure_ascii=False))
    (output_dir / "manifest.json").write_text(
        json.dumps({"run_id": run_id, "domain": "research",
                     "command": "sentiment_cycle_comprehensive",
                     "exit_code": 0, "timetaken_s": round(results["timetaken_s"], 1),
                     "timestamp": datetime.now().isoformat()}, indent=2))
    
    elapsed = time.time() - t0
    logger.info("Done in %.1fs", elapsed)
    print(f"\n--- Results: {output_dir} ---\n")
    print(report[:3000])
    print(f"\n... (full report saved to {output_dir}/report.md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
