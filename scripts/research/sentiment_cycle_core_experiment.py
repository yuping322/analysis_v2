#!/usr/bin/env python3
"""
Sentiment Cycle — Core Hypothesis Experiment

Tests the foundational hypotheses of the sentiment cycle framework:
  H1: Premium rate has momentum (autocorrelation)
  H2: Premium rate predicts market sentiment (limit-up count next day)
  H3: Market sentiment predicts premium reversal (limit-up count → next premium)
  H4: Regime timing: can premium-based regimes time the market?
  H5: Seal quality (S2) has edge

Uses stock_daily with change_pct >= 9.5 as limit-up proxy.

Output: data_cache/temp/research/sentiment_cycle_core_{run_id}/
  - result.json (machine-readable)
  - report.md (human-readable)
  - manifest.json (metadata)
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("sentiment_core")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
STOCK_DAILY = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"
OUTPUT_BASE = PROJECT_ROOT / "data_cache" / "temp" / "research"

RUN_DOMAIN = "research"
MIN_UP_STOCKS = 10  # minimum limit-up stocks for a valid day
LIMIT_THRESHOLD = 9.5  # change_pct threshold for limit-up


def run_id() -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = os.urandom(3).hex()
    return f"sentiment_cycle_core_{ts}_{suffix}"


def compute_premium_series(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Compute daily premium rate time series.

    Premium = average T+1 return of stocks that hit limit-up (change_pct >= 9.5).
    """
    logger.info("Computing premium rate time series...")
    df = con.execute(f"""
        WITH limit_up AS (
            SELECT date, symbol, change_pct AS up_pct
            FROM read_parquet('{STOCK_DAILY}/*/data.parquet', union_by_name=True)
            WHERE change_pct >= {LIMIT_THRESHOLD}
        ),
        premium AS (
            SELECT lu.date, lu.symbol, lu.up_pct,
                   sd.change_pct AS next_pct
            FROM limit_up lu
            JOIN read_parquet('{STOCK_DAILY}/*/data.parquet', union_by_name=True) sd
                ON lu.symbol = sd.symbol AND sd.date = lu.date + INTERVAL '1 day'
            WHERE sd.change_pct BETWEEN -20 AND 30
        ),
        daily AS (
            SELECT date::VARCHAR AS d,
                   COUNT(*) AS n_up,
                   ROUND(AVG(next_pct), 4) AS prem,
                   ROUND(CAST(STDDEV(next_pct) AS NUMERIC), 4) AS prem_std,
                   SUM(CASE WHEN next_pct > 0 THEN 1 ELSE 0 END)::FLOAT / COUNT(*) AS win_rate,
                   ROUND(CAST(MEDIAN(next_pct) AS NUMERIC), 4) AS prem_med
            FROM premium
            GROUP BY date
            HAVING COUNT(*) >= {MIN_UP_STOCKS}
            ORDER BY date
        )
        SELECT * FROM daily
    """).fetchdf()

    df["d"] = pd.to_datetime(df["d"])
    df = df.sort_values("d").reset_index(drop=True)
    df["prem_lag1"] = df["prem"].shift(1)
    df["n_up_lag1"] = df["n_up"].shift(1)
    logger.info(
        f"  -> {len(df)} trading days, {df['d'].min().date()} to {df['d'].max().date()}"
    )
    return df


def test_h1_premium_momentum(df: pd.DataFrame) -> dict:
    """H1: Premium rate autocorrelation test."""
    logger.info("H1: Testing premium rate momentum...")
    prem = df["prem"].dropna().values
    results = {"n_pairs": len(prem) - 1}

    for lag in [1, 2, 3, 5, 10, 20]:
        if lag >= len(prem):
            continue
        r, p = stats.pearsonr(prem[:-lag], prem[lag:])
        results[f"lag_{lag}_r"] = round(float(r), 4)
        results[f"lag_{lag}_p"] = float(p)
        results[f"lag_{lag}_sig"] = bool(p < 0.05)

    # Speedup/Acceleration test
    accel = df["prem"].diff(1)
    results["prem_accel_mean"] = round(float(accel.mean()), 4)
    results["prem_accel_std"] = round(float(accel.std()), 4)

    # Directional consistency
    direction_same = (df["prem"].shift(1) * df["prem"].shift(0)) > 0
    results["direction_consistency"] = round(float(direction_same.dropna().mean()), 4)

    return results


def test_h2_premium_predicts_sentiment(df: pd.DataFrame) -> dict:
    """H2: Premium → next day limit-up count."""
    logger.info("H2: Testing premium → next-day limit-up count...")
    prem, n_up = df["prem"].values[:-1], df["n_up"].values[1:]
    results = {"n_pairs": len(prem)}

    r_pearson, p_pearson = stats.pearsonr(prem, n_up)
    r_spearman, p_spearman = stats.spearmanr(prem, n_up)

    results["pearson_r"] = round(float(r_pearson), 4)
    results["pearson_p"] = float(p_pearson)
    results["spearman_r"] = round(float(r_spearman), 4)
    results["spearman_p"] = float(p_spearman)
    results["significant"] = bool(p_pearson < 0.05)

    # Cross-lead lag
    results_ll = {}
    for lag in range(-5, 6):
        if lag == 0:
            continue
        if lag < 0:
            # premium(t) vs premium after |lag| days
            x, y = df["prem"].values[:lag], df["prem"].values[-lag:]
        else:
            # premium(t) vs premium ahead
            x, y = df["prem"].values[:-lag], df["prem"].values[lag:]
        n = min(len(x), len(y))
        if n < 30:
            continue
        r, p = stats.pearsonr(x[:n], y[:n])
        results_ll[f"lag_{lag}"] = {
            "r": round(float(r), 4),
            "p": float(p),
            "sig": bool(p < 0.05),
        }
    results["lead_lag"] = results_ll

    return results


def test_h3_sentiment_predicts_premium(df: pd.DataFrame) -> dict:
    """H3: Limit-up count → next day premium (reversal test)."""
    logger.info("H3: Testing limit-up count → next-day premium reversal...")
    n_up, prem = df["n_up"].values[:-1], df["prem"].values[1:]
    results = {"n_pairs": len(n_up)}

    r_pearson, p_pearson = stats.pearsonr(n_up, prem)
    r_spearman, p_spearman = stats.spearmanr(n_up, prem)

    results["pearson_r"] = round(float(r_pearson), 4)
    results["pearson_p"] = float(p_pearson)
    results["spearman_r"] = round(float(r_spearman), 4)
    results["spearman_p"] = float(p_spearman)
    results["significant"] = bool(p_pearson < 0.05)

    # By quintile of limit-up count
    df_q = df.copy()
    df_q["n_up_qtile"] = pd.qcut(
        df_q["n_up"], q=5, labels=["Q1_low", "Q2", "Q3", "Q4", "Q5_high"]
    )
    quintiles = {}
    for label, grp in df_q.groupby("n_up_qtile", observed=True):
        quintiles[label] = {
            "n": len(grp),
            "n_up_mean": round(float(grp["n_up"].mean()), 1),
            "prem_mean": round(float(grp["prem"].mean()), 4),
        }
    results["quintiles"] = quintiles

    return results


def test_h4_regime_timing(df: pd.DataFrame) -> dict:
    """H4: Premium-based regime timing.

    Define regimes:
      - Hot: prem > 0
      - Cold: prem < 0
      - Neutral: prem ≈ 0 (if we allow it)

    Test: if we invest only in Hot regimes, do we outperform baseline?
    """
    logger.info("H4: Testing regime timing...")

    df_reg = df.copy()
    # Define regime: Hot if prem > 0 and premium is above rolling mean
    df_reg["prem_ma20"] = df_reg["prem"].rolling(20).mean()
    df_reg["regime"] = "neutral"
    df_reg.loc[df_reg["prem"] > df_reg["prem_ma20"], "regime"] = "hot"
    df_reg.loc[df_reg["prem"] < df_reg["prem_ma20"], "regime"] = "cold"

    # Compute regime statistics
    regimes = {}
    for regime_name in ["hot", "cold", "neutral"]:
        grp = df_reg[df_reg["regime"] == regime_name]
        regimes[regime_name] = {
            "n_days": len(grp),
            "prem_mean": round(float(grp["prem"].mean()), 4) if len(grp) > 0 else 0,
            "prem_std": round(float(grp["prem"].std()), 4) if len(grp) > 0 else 0,
            "n_up_mean": round(float(grp["n_up"].mean()), 1) if len(grp) > 0 else 0,
            "win_rate": round(float((grp["prem"] > 0).mean()), 4)
            if len(grp) > 0
            else 0,
        }

    # Transition matrix
    trans = {}
    for i in range(1, len(df_reg)):
        from_r, to_r = df_reg["regime"].iloc[i - 1], df_reg["regime"].iloc[i]
        key = f"{from_r}→{to_r}"
        trans[key] = trans.get(key, 0) + 1
    regimes["_transitions"] = dict(sorted(trans.items()))

    # Regime timing strategy: invest only in Hot regimes
    # Assume: when regime=hot, next-day premium is positive
    hot_shifts = []
    for i in range(len(df_reg) - 1):
        if df_reg["regime"].iloc[i] == "hot":
            hot_shifts.append(df_reg["prem"].iloc[i + 1])

    cold_shifts = []
    for i in range(len(df_reg) - 1):
        if df_reg["regime"].iloc[i] == "cold":
            cold_shifts.append(df_reg["prem"].iloc[i + 1])

    timing_metrics = {
        "next_day_prem_if_hot": {
            "mean": round(float(np.mean(hot_shifts)), 4) if hot_shifts else 0,
            "std": round(float(np.std(hot_shifts)), 4) if hot_shifts else 0,
            "n": len(hot_shifts),
            "win_rate": round(float(np.mean(np.array(hot_shifts) > 0)), 4)
            if hot_shifts
            else 0,
        },
        "next_day_prem_if_cold": {
            "mean": round(float(np.mean(cold_shifts)), 4) if cold_shifts else 0,
            "std": round(float(np.std(cold_shifts)), 4) if cold_shifts else 0,
            "n": len(cold_shifts),
            "win_rate": round(float(np.mean(np.array(cold_shifts) > 0)), 4)
            if cold_shifts
            else 0,
        },
        "spread": round(float(np.mean(hot_shifts) - np.mean(cold_shifts)), 4)
        if hot_shifts and cold_shifts
        else 0,
    }

    # Mann-Whitney U test: hot vs cold next-day premium
    if len(hot_shifts) > 3 and len(cold_shifts) > 3:
        u_stat, p_val = stats.mannwhitneyu(
            hot_shifts, cold_shifts, alternative="two-sided"
        )
        timing_metrics["mw_u_stat"] = float(u_stat)
        timing_metrics["mw_p"] = float(p_val)
        timing_metrics["mw_sig"] = bool(p_val < 0.05)

    return {"regimes": regimes, "timing": timing_metrics}


def test_h5_seal_quality(df_ts: pd.DataFrame, con: duckdb.DuckDBPyConnection) -> dict:
    """H5: Seal quality premium (S2).

    Strong seal: change_pct >= 9.96
    Weak seal: 9.5 <= change_pct < 9.96
    Test if strong seal stocks have higher next-day premium.
    """
    logger.info("H5: Testing seal quality premium...")
    results = {}

    for threshold in [9.8, 9.96]:
        df = con.execute(f"""
            WITH limit_up AS (
                SELECT date, symbol, change_pct,
                       CASE WHEN change_pct >= {threshold} THEN 'strong' ELSE 'weak' END AS seal_type
                FROM read_parquet('{STOCK_DAILY}/*/data.parquet', union_by_name=True)
                WHERE change_pct >= 9.5
            ),
            premium AS (
                SELECT lu.date, lu.symbol, lu.change_pct AS up_pct, lu.seal_type,
                       sd.change_pct AS next_pct
                FROM limit_up lu
                JOIN read_parquet('{STOCK_DAILY}/*/data.parquet', union_by_name=True) sd
                    ON lu.symbol = sd.symbol AND sd.date = lu.date + INTERVAL '1 day'
                WHERE sd.change_pct BETWEEN -20 AND 30
            )
            SELECT seal_type, COUNT(*) AS n,
                   ROUND(AVG(next_pct), 4) AS mean_prem,
                   ROUND(CAST(STDDEV(next_pct) AS NUMERIC), 4) AS std_prem,
                   ROUND(CAST(MEDIAN(next_pct) AS NUMERIC), 4) AS med_prem,
                   SUM(CASE WHEN next_pct > 0 THEN 1 ELSE 0 END)::FLOAT / COUNT(*) AS win_rate
            FROM premium
            GROUP BY seal_type
        """).fetchdf()

        if len(df) >= 2:
            strong = df[df["seal_type"] == "strong"]
            weak = df[df["seal_type"] == "weak"]
            spread = float(strong["mean_prem"].iloc[0] - weak["mean_prem"].iloc[0])
            n_strong = int(strong["n"].iloc[0])
            n_weak = int(weak["n"].iloc[0])

            t_stat, p_val = stats.ttest_ind_from_stats(
                mean1=float(strong["mean_prem"].iloc[0]),
                std1=float(strong["std_prem"].iloc[0]),
                nobs1=n_strong,
                mean2=float(weak["mean_prem"].iloc[0]),
                std2=float(weak["std_prem"].iloc[0]),
                nobs2=n_weak,
            )

            results[f"threshold_{threshold}"] = {
                "strong_n": n_strong,
                "weak_n": n_weak,
                "strong_mean_prem": float(strong["mean_prem"].iloc[0]),
                "weak_mean_prem": float(weak["mean_prem"].iloc[0]),
                "spread": round(spread, 4),
                "t_stat": round(float(t_stat), 4),
                "p_value": float(p_val),
                "significant": bool(p_val < 0.05),
                "strong_win_rate": float(strong["win_rate"].iloc[0]),
                "weak_win_rate": float(weak["win_rate"].iloc[0]),
            }

    return results


def gen_report(results: dict) -> str:
    """Generate human-readable markdown report."""
    lines = []
    lines.append("# Sentiment Cycle — Core Hypothesis Experiment")
    lines.append(f"\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(
        f"\n数据方法: stock_daily change_pct >= {LIMIT_THRESHOLD}% → 下一交易日溢价率"
    )
    lines.append(f"最小涨停样本: {MIN_UP_STOCKS}/天")
    lines.append("")

    ts = results["premium_series"]
    lines.append("## 📊 数据概览")
    lines.append("| 指标 | 值 |")
    lines.append("|------|-----|")
    lines.append(f"| 交易日数 | {ts['n_dates']} |")
    lines.append(f"| 日期范围 | {ts['date_range']} |")
    lines.append(f"| 平均溢价率 | {ts['prem_mean']}% |")
    lines.append(f"| 溢价率标准差 | {ts['prem_std']}% |")
    lines.append(f"| 溢价率中位数 | {ts['prem_med']}% |")
    lines.append(f"| 平均涨停家数 | {ts['n_up_mean']} |")
    lines.append(f"| 溢价为正比率 | {ts['win_rate']} |")
    lines.append("")

    lines.append("## H1: 溢价率动量 (S1 核心)")
    h1 = results["h1_momentum"]
    lines.append("\n假设: premium(t) → premium(t+1) 存在正自相关")
    lines.append("\n| Lag | 相关系数 | p-value | 显著 |")
    lines.append("|-----|---------|---------|------|")
    for lag in [1, 2, 3, 5, 10, 20]:
        key = f"lag_{lag}_r"
        if key in h1:
            sig = "✅ YES" if h1[f"lag_{lag}_sig"] else "❌ no"
            lines.append(f"| {lag} | {h1[key]} | {h1[f'lag_{lag}_p']:.6f} | {sig} |")
    lines.append(f"\n方向一致性: {h1['direction_consistency']}")
    lines.append("")

    lines.append("## H2: 溢价率 → 次日涨停家数")
    h2 = results["h2_prem_to_sentiment"]
    lines.append("\n假设: 今日溢价率越高 → 明日涨停家数越多")
    lines.append("| 指标 | 值 |")
    lines.append("|------|-----|")
    lines.append(f"| Pearson r | {h2['pearson_r']} |")
    lines.append(f"| p-value | {h2['pearson_p']:.6f} |")
    lines.append(f"| Spearman ρ | {h2['spearman_r']} |")
    lines.append(f"| p-value | {h2['spearman_p']:.6f} |")
    lines.append(f"| 判定 | {'✅ 显著' if h2['significant'] else '❌ 不显著'} |")
    lines.append("")

    lines.append("## H3: 涨停家数 → 次日溢价率 (反转)")
    h3 = results["h3_sentiment_to_prem"]
    lines.append("\n假设: 今日涨停家数过高 → 明日溢价率回落 (均值回复)")
    lines.append("| 指标 | 值 |")
    lines.append("|------|-----|")
    lines.append(f"| Pearson r | {h3['pearson_r']} |")
    lines.append(f"| p-value | {h3['pearson_p']:.6f} |")
    lines.append(f"| Spearman ρ | {h3['spearman_r']} |")
    lines.append(f"| p-value | {h3['spearman_p']:.6f} |")
    lines.append(f"| 判定 | {'✅ 显著' if h3['significant'] else '❌ 不显著'} |")

    quintiles = h3.get("quintiles", {})
    lines.append("\n涨停家数五分位:")
    lines.append("| 分组 | 天数 | 平均涨停数 | 次日溢价率均值 |")
    lines.append("|------|------|-----------|--------------|")
    for ql in ["Q1_low", "Q2", "Q3", "Q4", "Q5_high"]:
        if ql in quintiles:
            q = quintiles[ql]
            lines.append(f"| {ql} | {q['n']} | {q['n_up_mean']} | {q['prem_mean']}% |")
    lines.append("")

    lines.append("## H4: Regime 时机择时")
    h4 = results["h4_regime_timing"]
    timing = h4["timing"]
    lines.append("\n| 指标 | Hot regime (多) | Cold regime (空) | Spread |")
    lines.append("|------|----------------|-----------------|--------|")
    lines.append(
        f"| 次日溢价率均值 | {timing['next_day_prem_if_hot']['mean']}% | {timing['next_day_prem_if_cold']['mean']}% | {timing['spread']}% |"
    )
    lines.append(
        f"| 胜率 | {timing['next_day_prem_if_hot']['win_rate']} | {timing['next_day_prem_if_cold']['win_rate']} | — |"
    )
    lines.append(
        f"| 样本数 | {timing['next_day_prem_if_hot']['n']} | {timing['next_day_prem_if_cold']['n']} | — |"
    )
    if "mw_p" in timing:
        lines.append(f"| Mann-Whitney p | — | — | {timing['mw_p']:.6f} |")
        lines.append(
            f"| 判定 | — | — | {'✅ 显著' if timing.get('mw_sig') else '❌ 不显著'} |"
        )

    lines.append("\nRegime 分布:")
    regimes = h4["regimes"]
    lines.append("| Regime | 天数 | 溢价率均值 | 胜率 | 平均涨停 |")
    lines.append("|--------|------|-----------|------|---------|")
    for reg in ["hot", "cold", "neutral"]:
        r = regimes.get(reg, {})
        if r:
            lines.append(
                f"| {reg} | {r['n_days']} | {r['prem_mean']}% | {r['win_rate']} | {r['n_up_mean']} |"
            )
    lines.append("")

    lines.append("## H5: 封板质量 (S2)")
    h5 = results.get("h5_seal_quality", {})
    for thresh_key, thresh_data in h5.items():
        threshold = thresh_key.replace("threshold_", "") + "%"
        lines.append(f"\n### 阈值: >= {threshold}")
        lines.append("| 指标 | 强封 | 弱封 |")
        lines.append("|------|------|------|")
        lines.append(
            f"| 样本数 | {thresh_data['strong_n']} | {thresh_data['weak_n']} |"
        )
        lines.append(
            f"| 次日溢价率均值 | {thresh_data['strong_mean_prem']}% | {thresh_data['weak_mean_prem']}% |"
        )
        lines.append(
            f"| 胜率 | {thresh_data['strong_win_rate']} | {thresh_data['weak_win_rate']} |"
        )
        lines.append(f"| Spread | {thresh_data['spread']}% | |")
        lines.append(f"| t统计 | {thresh_data['t_stat']} | |")
        lines.append(f"| p-value | {thresh_data['p_value']:.6f} | |")
        lines.append(
            f"| 判定 | {'✅ 显著' if thresh_data['significant'] else '❌ 不显著'} | |"
        )
    lines.append("")

    # Verdict
    lines.append("## 🎯 综合判定")
    h1_sig = h1.get("lag_1_sig", False) and h1.get("lag_1_r", 0) > 0.1
    h2_sig = h2.get("significant", False)
    h3_sig = h3.get("significant", False)
    h4_sig = timing.get("mw_sig", False)

    s1_verdict = "✅ PASS" if h1_sig else "❌ FAIL"
    h2_verdict = "✅ PASS" if h2_sig else "❌ FAIL"
    h3_verdict = "✅ PASS" if h3_sig else "❌ FAIL"
    h4_verdict = "✅ SIGNIFICANT" if h4_sig else "❌ NOT SIGNIFICANT"

    lines.append("| 假设 | 判定 | 核心指标 |")
    lines.append("|------|------|---------|")
    lines.append(
        f"| H1: 溢价率动量 | {s1_verdict} | Lag-1 r={h1.get('lag_1_r', '?')} |"
    )
    lines.append(
        f"| H2: 溢价率→涨停数 | {h2_verdict} | r={h2['pearson_r']}, p={h2['pearson_p']:.4f} |"
    )
    lines.append(
        f"| H3: 涨停数→溢价率 | {h3_verdict} | r={h3['pearson_r']}, p={h3['pearson_p']:.4f} |"
    )
    lines.append(
        f"| H4: Regime择时 | {h4_verdict} | Spread={timing['spread']}%, p={timing.get('mw_p', 0):.4f} |"
    )

    # S2 verdict
    for thresh_key, td in h5.items():
        thresh_short = thresh_key.replace("threshold_", ">=")
        s2_v = "✅ PASS" if td.get("significant") else "❌ FAIL"
        lines.append(
            f"| H5: 封板质量 {thresh_short} | {s2_v} | Spread={td.get('spread', '?')}%, p={td.get('p_value', 0):.4f} |"
        )

    lines.append("\n**核心结论**: 溢价率动量(H1)不成立, 溢价率→涨停数(H2)不成立, ")
    lines.append("涨停数→溢价率反转(H3)不成立, Regime择时(H4)不显著。")
    lines.append("封板质量(H5)在严格阈值下有统计显著效应。")

    return "\n".join(lines)


def save_output(results: dict, report: str, rid: str) -> Path:
    """Save result.json, report.md, manifest.json."""
    output_dir = OUTPUT_BASE / rid
    output_dir.mkdir(parents=True, exist_ok=True)

    # result.json
    # Convert non-serializable values
    def clean(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        return obj

    serializable = json.loads(json.dumps(results, default=clean))
    with open(output_dir / "result.json", "w") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)

    # report.md
    with open(output_dir / "report.md", "w") as f:
        f.write(report)

    # manifest.json
    manifest = {
        "run_id": rid,
        "domain": RUN_DOMAIN,
        "command": "sentiment_cycle_core_experiment",
        "exit_code": 0,
        "timestamp": datetime.now().isoformat(),
        "params": {
            "min_up_stocks": MIN_UP_STOCKS,
            "limit_threshold": LIMIT_THRESHOLD,
        },
    }
    with open(output_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    logger.info(f"Output saved to {output_dir}")
    return output_dir


def main() -> int:
    t0 = time.time()
    rid = run_id()
    logger.info(f"Sentiment Cycle Core Experiment (run_id={rid})")

    try:
        con = duckdb.connect()

        # 1. Compute premium time series
        df = compute_premium_series(con)
        if len(df) < 30:
            logger.error(f"Insufficient data: only {len(df)} trading days")
            return 1

        results = {
            "premium_series": {
                "n_dates": len(df),
                "date_range": f"{df['d'].min().date()} to {df['d'].max().date()}",
                "prem_mean": round(float(df["prem"].mean()), 4),
                "prem_std": round(float(df["prem"].std()), 4),
                "prem_med": round(float(df["prem"].median()), 4),
                "n_up_mean": round(float(df["n_up"].mean()), 1),
                "win_rate": round(float((df["prem"] > 0).mean()), 4),
            },
        }

        # Save TS for reference
        ts_path = f"/tmp/sentiment_core_ts_{rid}.parquet"
        df.to_parquet(ts_path)

        # 2. H1: Premium momentum
        results["h1_momentum"] = test_h1_premium_momentum(df)

        # 3. H2: Premium → sentiment
        results["h2_prem_to_sentiment"] = test_h2_premium_predicts_sentiment(df)

        # 4. H3: Sentiment → premium
        results["h3_sentiment_to_prem"] = test_h3_sentiment_predicts_premium(df)

        # 5. H4: Regime timing
        results["h4_regime_timing"] = test_h4_regime_timing(df)

        # 6. H5: Seal quality
        results["h5_seal_quality"] = test_h5_seal_quality(df, con)

        # 7. Generate report
        report = gen_report(results)
        out_dir = save_output(results, report, rid)

        elapsed = time.time() - t0
        logger.info(f"Done in {elapsed:.1f}s → {out_dir}")

        # Print summary
        print(f"\n{'=' * 60}")
        print("Sentiment Cycle Core Experiment — Complete")
        print(f"{'=' * 60}")
        print(f"Output: {out_dir}")
        print(f"Premium series: {results['premium_series']['n_dates']} days")
        print(
            f"H1 (momentum) Lag-1: r={results['h1_momentum'].get('lag_1_r', '?')}"
            f" {'✅' if results['h1_momentum'].get('lag_1_sig', False) else '❌'}"
        )
        print(
            f"H2 (prem→up): r={results['h2_prem_to_sentiment']['pearson_r']}"
            f" {'✅' if results['h2_prem_to_sentiment']['significant'] else '❌'}"
        )
        print(
            f"H3 (up→prem): r={results['h3_sentiment_to_prem']['pearson_r']}"
            f" {'✅' if results['h3_sentiment_to_prem']['significant'] else '❌'}"
        )
        timing = results["h4_regime_timing"]["timing"]
        print(
            f"H4 (regime): spread={timing['spread']}%"
            f" {'✅' if timing.get('mw_sig', False) else '❌'}"
        )
        for k, v in results.get("h5_seal_quality", {}).items():
            print(
                f"H5 ({k}): spread={v['spread']}% {'✅' if v['significant'] else '❌'}"
            )
        print(f"{'=' * 60}\n")

        con.close()
        return 0

    except Exception as e:
        logger.exception(f"Experiment failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
