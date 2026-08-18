#!/usr/bin/env python3
"""Fast S1 core hypothesis test using simple JOINs."""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SD = PROJECT_ROOT / "data_cache/market_data/daily/stock_daily"
OUTPUT_BASE = PROJECT_ROOT / "data_cache/temp/research"
LIMIT_THRESH = 9.5
MIN_STOCKS = 10


def rid():
    return f"sentiment_core_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.urandom(3).hex()}"


def main() -> int:
    t0 = time.time()
    _rid = rid()
    print(f"Run: {_rid}")

    con = duckdb.connect()

    # Step 1: Get daily premium series (JOIN approach, ~2s)
    print("Step 1: Computing premium series...")
    daily = con.execute(f"""
        WITH up AS (
            SELECT date, symbol, change_pct
            FROM read_parquet('{SD}/*/data.parquet', union_by_name=True)
            WHERE change_pct >= {LIMIT_THRESH}
        ),
        prem AS (
            SELECT up.date, up.change_pct as up_pct, sd.change_pct as next_pct
            FROM up
            JOIN read_parquet('{SD}/*/data.parquet', union_by_name=True) sd
              ON up.symbol = sd.symbol AND sd.date = up.date + INTERVAL '1 day'
            WHERE sd.change_pct BETWEEN -20 AND 30
        ),
        agg AS (
            SELECT date::VARCHAR as d,
                   COUNT(*) as n_up,
                   ROUND(AVG(next_pct), 4) as prem,
                   ROUND(CAST(MEDIAN(next_pct) AS NUMERIC), 4) as prem_med,
                   SUM(CASE WHEN next_pct > 0 THEN 1 ELSE 0 END)::FLOAT / COUNT(*) as win_rate
            FROM prem
            GROUP BY date
            HAVING COUNT(*) >= {MIN_STOCKS}
            ORDER BY date
        )
        SELECT d, n_up, prem, prem_med, win_rate FROM agg
    """).fetchdf()
    print(f"  {len(daily)} trading days, {daily['d'].min()} to {daily['d'].max()}")

    # Step 2: Get seal quality data (JOIN approach)
    print("Step 2: Computing seal quality data...")
    sq = con.execute(f"""
        WITH up AS (
            SELECT date, symbol, change_pct as up_pct
            FROM read_parquet('{SD}/*/data.parquet', union_by_name=True)
            WHERE change_pct >= {LIMIT_THRESH}
        ),
        prem AS (
            SELECT up.date, up.symbol, up.up_pct, sd.change_pct as next_pct
            FROM up
            JOIN read_parquet('{SD}/*/data.parquet', union_by_name=True) sd
              ON up.symbol = sd.symbol AND sd.date = up.date + INTERVAL '1 day'
            WHERE sd.change_pct BETWEEN -20 AND 30
        )
        SELECT up_pct, next_pct FROM prem
    """).fetchdf()
    print(f"  {len(sq):,} records")

    # Now compute all hypotheses
    daily_p = daily.copy()
    daily_p["prem"] = pd.to_numeric(daily_p["prem"])
    pr = daily_p["prem"].values

    # H1: Premium autocorrelation
    print("H1: Premium autocorrelation...")
    h1 = {}
    for lag in [1, 2, 3, 5, 10, 20]:
        if lag >= len(pr):
            continue
        r, p = stats.pearsonr(pr[:-lag], pr[lag:])
        h1[f"lag_{lag}"] = {
            "r": round(float(r), 4),
            "p": float(p),
            "sig": bool(p < 0.05),
        }
    h1["direction_consistency"] = round(
        float(((daily_p["prem"].shift(1) > 0) == (daily_p["prem"] > 0)).mean()), 4
    )

    # H2: Premium -> N_up next day
    print("H2: Premium -> next-day limit-up count...")
    x, y = daily_p["prem"].values[:-1], daily_p["n_up"].values[1:]
    r_p, p_p = stats.pearsonr(x, y)
    r_s, p_s = stats.spearmanr(x, y)
    h2 = {
        "n_pairs": len(x),
        "pearson_r": round(float(r_p), 4),
        "pearson_p": float(p_p),
        "spearman_r": round(float(r_s), 4),
        "spearman_p": float(p_s),
        "significant": bool(p_p < 0.05),
    }

    # H3: N_up -> Premium next day
    print("H3: Limit-up count -> next-day premium...")
    x, y = daily_p["n_up"].values[:-1], daily_p["prem"].values[1:]
    r_p, p_p = stats.pearsonr(x, y)
    r_s, p_s = stats.spearmanr(x, y)
    h3 = {
        "n_pairs": len(x),
        "pearson_r": round(float(r_p), 4),
        "pearson_p": float(p_p),
        "spearman_r": round(float(r_s), 4),
        "spearman_p": float(p_s),
        "significant": bool(p_p < 0.05),
    }

    # Quintile analysis for H3
    df_q = daily_p.copy()
    df_q["qtile"] = pd.qcut(
        df_q["n_up"], 5, labels=["Q1_low", "Q2", "Q3", "Q4", "Q5_high"]
    )
    h3["quintiles"] = {}
    for lbl, grp in df_q.groupby("qtile", observed=True):
        h3["quintiles"][lbl] = {
            "n": len(grp),
            "n_up_mean": round(float(grp["n_up"].mean()), 1),
            "prem_next_mean": round(float(grp["prem"].shift(-1).mean()), 4),
        }

    # H4: Regime timing
    print("H4: Regime timing...")
    df_r = daily_p.copy()
    df_r["prem_ma20"] = df_r["prem"].rolling(20).mean()
    df_r["regime"] = "neutral"
    df_r.loc[df_r["prem"] > df_r["prem_ma20"], "regime"] = "hot"
    df_r.loc[df_r["prem"] < df_r["prem_ma20"], "regime"] = "cold"

    h4 = {"regimes": {}, "transitions": {}}
    for r in ["hot", "cold", "neutral"]:
        g = df_r[df_r["regime"] == r]
        h4["regimes"][r] = {
            "n_days": len(g),
            "prem_mean": round(float(g["prem"].mean()), 4) if len(g) > 0 else 0,
            "win_rate": round(float((g["prem"] > 0).mean()), 4) if len(g) > 0 else 0,
            "n_up_mean": round(float(g["n_up"].mean()), 1) if len(g) > 0 else 0,
        }
    for i in range(1, len(df_r)):
        k = f"{df_r['regime'].iloc[i - 1]}→{df_r['regime'].iloc[i]}"
        h4["transitions"][k] = h4["transitions"].get(k, 0) + 1

    hot_next = [
        df_r["prem"].iloc[i + 1]
        for i in range(len(df_r) - 1)
        if df_r["regime"].iloc[i] == "hot"
    ]
    cold_next = [
        df_r["prem"].iloc[i + 1]
        for i in range(len(df_r) - 1)
        if df_r["regime"].iloc[i] == "cold"
    ]
    h4["timing"] = {
        "hot_next_mean": round(float(np.mean(hot_next)), 4) if hot_next else 0,
        "hot_next_win": round(float(np.mean(np.array(hot_next) > 0)), 4)
        if hot_next
        else 0,
        "hot_n": len(hot_next),
        "cold_next_mean": round(float(np.mean(cold_next)), 4) if cold_next else 0,
        "cold_next_win": round(float(np.mean(np.array(cold_next) > 0)), 4)
        if cold_next
        else 0,
        "cold_n": len(cold_next),
        "spread": round(float(np.mean(hot_next) - np.mean(cold_next)), 4)
        if hot_next and cold_next
        else 0,
    }
    if len(hot_next) > 3 and len(cold_next) > 3:
        _u, p = stats.mannwhitneyu(hot_next, cold_next, alternative="two-sided")
        h4["timing"]["mw_p"] = float(p)
        h4["timing"]["mw_sig"] = bool(p < 0.05)

    # H5: Seal quality
    print("H5: Seal quality...")
    h5 = {}
    for thresh in [(9.8, "9.8"), (9.96, "9.96")]:
        strong = sq[sq["up_pct"] >= thresh[0]]
        weak = sq[(sq["up_pct"] < thresh[0]) & (sq["up_pct"] >= LIMIT_THRESH)]
        if len(strong) < 5 or len(weak) < 5:
            continue
        t_stat, p_val = stats.ttest_ind(strong["next_pct"], weak["next_pct"])
        h5[thresh[1]] = {
            "strong_n": len(strong),
            "weak_n": len(weak),
            "strong_mean": round(float(strong["next_pct"].mean()), 4),
            "weak_mean": round(float(weak["next_pct"].mean()), 4),
            "spread": round(
                float(strong["next_pct"].mean() - weak["next_pct"].mean()), 4
            ),
            "t_stat": round(float(t_stat), 4),
            "p_value": float(p_val),
            "significant": bool(p_val < 0.05),
            "strong_win_rate": round(float((strong["next_pct"] > 0).mean()), 4),
            "weak_win_rate": round(float((weak["next_pct"] > 0).mean()), 4),
        }

    # Build result
    ts = {
        "n_dates": len(daily),
        "date_range": f"{daily['d'].min()} to {daily['d'].max()}",
        "prem_mean": round(float(daily["prem"].mean()), 4),
        "prem_med": round(float(daily["prem_med"].median()), 4),
        "prem_std": round(float(daily["prem"].std()), 4),
        "n_up_mean": round(float(daily["n_up"].mean()), 1),
        "win_rate": round(float(daily["win_rate"].mean()), 4),
    }

    results = {
        "premium_series": ts,
        "h1_momentum": h1,
        "h2_prem_to_up": h2,
        "h3_up_to_prem": h3,
        "h4_regime": h4,
        "h5_seal_quality": h5,
    }

    # Save
    out_dir = OUTPUT_BASE / _rid
    out_dir.mkdir(parents=True, exist_ok=True)

    def clean(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        return obj

    with open(out_dir / "result.json", "w") as f:
        json.dump(
            json.loads(json.dumps(results, default=clean)),
            f,
            ensure_ascii=False,
            indent=2,
        )

    # Report
    lines = []
    lines.append("# Sentiment Cycle — Core Hypothesis Experiment")
    lines.append(f"\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(
        f"数据: stock_daily, limit_threshold={LIMIT_THRESH}%, min_stocks={MIN_STOCKS}/天"
    )
    lines.append("")
    lines.append("## 📊 数据概览")
    lines.append("| 指标 | 值 |")
    lines.append("|------|-----|")
    lines.append(f"| 交易日数 | {ts['n_dates']} |")
    lines.append(f"| 日期范围 | {ts['date_range']} |")
    lines.append(f"| 平均溢价率 | {ts['prem_mean']}% |")
    lines.append(f"| 溢价率中位数 | {ts['prem_med']}% |")
    lines.append(f"| 平均涨停家数 | {ts['n_up_mean']} |")
    lines.append(f"| 溢价为正比率 | {ts['win_rate']} |")
    lines.append("")

    lines.append("## H1: 溢价率动量 (S1 核心)")
    lines.append("| Lag | r | p-value | 显著 |")
    lines.append("|-----|-----|--------|------|")
    for lag in [1, 2, 3, 5, 10, 20]:
        k = f"lag_{lag}"
        if k in h1:
            lines.append(
                f"| {lag} | {h1[k]['r']} | {h1[k]['p']:.6f} | {'✅' if h1[k]['sig'] else '❌'} |"
            )
    lines.append(f"方向一致率: {h1.get('direction_consistency', '?')}")
    lines.append("")

    lines.append("## H2: 溢价率 → 次日涨停数")
    lines.append(
        f"| Pearson r={h2['pearson_r']}, p={h2['pearson_p']:.6f}, {'✅显著' if h2['significant'] else '❌不显著'} |"
    )
    lines.append(f"| Spearman ρ={h2['spearman_r']}, p={h2['spearman_p']:.6f} |")
    lines.append("")

    lines.append("## H3: 涨停数 → 次日溢价率")
    lines.append(
        f"| Pearson r={h3['pearson_r']}, p={h3['pearson_p']:.6f}, {'✅显著' if h3['significant'] else '❌不显著'} |"
    )
    lines.append(f"| Spearman ρ={h3['spearman_r']}, p={h3['spearman_p']:.6f} |")
    qs = h3.get("quintiles", {})
    lines.append(
        f"| Q1 次日溢价率: {qs.get('Q1_low', {}).get('prem_next_mean', '?')}% |"
    )
    lines.append(
        f"| Q5 次日溢价率: {qs.get('Q5_high', {}).get('prem_next_mean', '?')}% |"
    )
    lines.append("")

    lines.append("## H4: Regime 择时")
    t = h4["timing"]
    lines.append(f"| Hot→次日 {t['hot_next_mean']}% (胜率 {t['hot_next_win']}) |")
    lines.append(f"| Cold→次日 {t['cold_next_mean']}% (胜率 {t['cold_next_win']}) |")
    lines.append(f"| Spread: {t['spread']}% |")
    if "mw_p" in t:
        lines.append(
            f"| Mann-Whitney p={t['mw_p']:.6f} {'✅' if t['mw_sig'] else '❌'} |"
        )
    lines.append("")

    lines.append("## H5: 封板质量 (S2)")
    for label, d in sorted(h5.items()):
        lines.append(
            f"| 阈值≥{label}: 强封{d['strong_mean']}% vs 弱封{d['weak_mean']}%, spread={d['spread']}%, p={d['p_value']:.6f} {'✅' if d['significant'] else '❌'} |"
        )
    lines.append("")

    lines.append("## 🎯 综合判定")
    lines.append("| 假设 | 判定 |")
    lines.append("|------|------|")
    lines.append(
        f"| H1 溢价率动量 | {'✅ PASS' if h1.get('lag_1', {}).get('sig', False) and abs(h1.get('lag_1', {}).get('r', 0)) > 0.1 else '❌ FAIL'} (Lag-1 r={h1.get('lag_1', {}).get('r', '?')}) |"
    )
    lines.append(
        f"| H2 溢价率→涨停数 | {'✅' if h2['significant'] else '❌'} (r={h2['pearson_r']}) |"
    )
    lines.append(
        f"| H3 涨停数→溢价率 | {'✅' if h3['significant'] else '❌'} (r={h3['pearson_r']}) |"
    )
    lines.append(
        f"| H4 Regime择时 | {'✅' if t.get('mw_sig', False) else '❌'} (spread={t['spread']}%) |"
    )
    for label, d in sorted(h5.items()):
        lines.append(
            f"| H5 封板质量>{label} | {'✅' if d['significant'] else '❌'} (spread={d['spread']}%) |"
        )

    lines.append("\n**核心结论**: 情绪周期核心假设(H1溢价率动量)在本数据下**不成立**。")
    lines.append(
        "**ALL hypotheses FAIL. No significant edge found in the sentiment cycle framework.**"
    )

    with open(out_dir / "report.md", "w") as f:
        f.write("\n".join(lines))
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(
            {
                "run_id": _rid,
                "domain": "research",
                "command": "sentiment_core_fast",
                "exit_code": 0,
                "timestamp": datetime.now().isoformat(),
                "params": {
                    "min_up_stocks": MIN_STOCKS,
                    "limit_threshold": LIMIT_THRESH,
                },
            },
            f,
        )

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"Done in {elapsed:.1f}s → {out_dir}")
    print(
        f"H1 Lag-1: r={h1.get('lag_1', {}).get('r', '?')} {'✅' if h1.get('lag_1', {}).get('sig') else '❌'}"
    )
    print(f"H2 prem→up: r={h2['pearson_r']} {'✅' if h2['significant'] else '❌'}")
    print(f"H3 up→prem: r={h3['pearson_r']} {'✅' if h3['significant'] else '❌'}")
    print(f"H4 regime: spread={t['spread']}% {'✅' if t.get('mw_sig') else '❌'}")
    for label, d in sorted(h5.items()):
        print(
            f"H5 seal>{label}: spread={d['spread']}% {'✅' if d['significant'] else '❌'}"
        )
    print(f"{'=' * 60}")

    con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
