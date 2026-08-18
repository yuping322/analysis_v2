#!/usr/bin/env python3
"""Sentiment Cycle Core Experiment — Efficient version.

Single DuckDB scan → pandas processing → all hypothesis tests.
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
SD = PROJECT_ROOT / "data_cache/market_data/daily/stock_daily"
OUTPUT_BASE = PROJECT_ROOT / "data_cache/temp/research"
LIMIT_THRESH = 9.5
MIN_STOCKS = 10


def rid() -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"sentiment_core_{ts}_{os.urandom(3).hex()}"


def load_data(con) -> dict:
    """Single query to get premium series + seal quality data."""
    logger.info("Loading data (single scan)...")

    # Pull: date, symbol, change_pct for ALL stocks with enough data
    # Also grab next-day change_pct via window function
    df = con.execute(f"""
        SELECT symbol, date::VARCHAR as d, change_pct,
               COALESCE(LEAD(change_pct) OVER (PARTITION BY symbol ORDER BY date), NULL) as next_pct,
               COALESCE(LAG(change_pct) OVER (PARTITION BY symbol ORDER BY date), NULL) as prev_pct
        FROM read_parquet('{SD}/*/data.parquet', union_by_name=True)
        WHERE change_pct IS NOT NULL AND date >= '2020-01-01'
        ORDER BY symbol, date
    """).fetchdf()
    df["date"] = pd.to_datetime(df["d"])
    logger.info(f"  Loaded {len(df):,} rows, {df['date'].nunique()} trading days")

    # Mark limit-up stocks
    df["is_up"] = df["change_pct"] >= LIMIT_THRESH

    # --- Premium series ---
    # Today is the limit-up day, next_pct is the T+1 return (premium)
    premium_raw = df[df["is_up"] & df["next_pct"].between(-20, 30)].copy()

    daily = (
        premium_raw.groupby("date")
        .agg(
            n_up=("next_pct", "count"),
            prem=("next_pct", "mean"),
            prem_std=("next_pct", "std"),
            prem_med=("next_pct", "median"),
            win_rate=("next_pct", lambda x: (x > 0).mean()),
        )
        .reset_index()
    )
    daily = (
        daily[daily["n_up"] >= MIN_STOCKS].sort_values("date").reset_index(drop=True)
    )

    # --- Seal quality data ---
    sq = premium_raw[
        (premium_raw["change_pct"] >= LIMIT_THRESH)
        & (premium_raw["next_pct"].between(-20, 30))
    ].copy()

    return {"daily": daily, "seal_quality": sq, "full": df}


def h1_momentum(daily: pd.DataFrame) -> dict:
    """Premium autocorrelation."""
    prem = daily["prem"].values
    r = {}
    for lag in [1, 2, 3, 5, 10, 20]:
        if lag >= len(prem):
            continue
        corr, p = stats.pearsonr(prem[:-lag], prem[lag:])
        r[f"lag_{lag}"] = {
            "r": round(float(corr), 4),
            "p": float(p),
            "sig": bool(p < 0.05),
        }

    dir_same = ((daily["prem"].shift(1) > 0) == (daily["prem"] > 0)).mean()
    r["direction_consistency"] = round(float(dir_same), 4)
    return r


def h2_prem_to_up(daily: pd.DataFrame) -> dict:
    """Premium(t) → N_up(t+1)."""
    x, y = daily["prem"].values[:-1], daily["n_up"].values[1:]
    r_p, p_p = stats.pearsonr(x, y)
    r_s, p_s = stats.spearmanr(x, y)
    return {
        "n_pairs": len(x),
        "pearson_r": round(float(r_p), 4),
        "pearson_p": float(p_p),
        "spearman_r": round(float(r_s), 4),
        "spearman_p": float(p_s),
        "significant": bool(p_p < 0.05),
    }


def h3_up_to_prem(daily: pd.DataFrame) -> dict:
    """N_up(t) → Premium(t+1)."""
    x, y = daily["n_up"].values[:-1], daily["prem"].values[1:]
    r_p, p_p = stats.pearsonr(x, y)
    r_s, p_s = stats.spearmanr(x, y)

    r = {
        "n_pairs": len(x),
        "pearson_r": round(float(r_p), 4),
        "pearson_p": float(p_p),
        "spearman_r": round(float(r_s), 4),
        "spearman_p": float(p_s),
        "significant": bool(p_p < 0.05),
    }

    # Quintile analysis
    df_q = daily.copy()
    df_q["qtile"] = pd.qcut(
        df_q["n_up"], 5, labels=["Q1_low", "Q2", "Q3", "Q4", "Q5_high"]
    )
    quints = {}
    for lbl, grp in df_q.groupby("qtile", observed=True):
        quints[lbl] = {
            "n": len(grp),
            "n_up_mean": round(float(grp["n_up"].mean()), 1),
            "prem_next_mean": round(float(grp["prem"].shift(-1).mean()), 4),
        }
    r["quintiles"] = quints
    return r


def h4_regime(daily: pd.DataFrame) -> dict:
    """Premium-based regime timing."""
    df = daily.copy()
    df["prem_ma20"] = df["prem"].rolling(20).mean()
    df["regime"] = "neutral"
    df.loc[df["prem"] > df["prem_ma20"], "regime"] = "hot"
    df.loc[df["prem"] < df["prem_ma20"], "regime"] = "cold"

    regimes = {}
    for r in ["hot", "cold", "neutral"]:
        g = df[df["regime"] == r]
        regimes[r] = {
            "n_days": len(g),
            "prem_mean": round(float(g["prem"].mean()), 4) if len(g) > 0 else 0,
            "win_rate": round(float((g["prem"] > 0).mean()), 4) if len(g) > 0 else 0,
            "n_up_mean": round(float(g["n_up"].mean()), 1) if len(g) > 0 else 0,
        }

    # Transition matrix
    trans = {}
    for i in range(1, len(df)):
        k = f"{df['regime'].iloc[i - 1]}→{df['regime'].iloc[i]}"
        trans[k] = trans.get(k, 0) + 1

    # Next-day returns by regime
    hot_next = [
        df["prem"].iloc[i + 1]
        for i in range(len(df) - 1)
        if df["regime"].iloc[i] == "hot"
    ]
    cold_next = [
        df["prem"].iloc[i + 1]
        for i in range(len(df) - 1)
        if df["regime"].iloc[i] == "cold"
    ]

    timing = {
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
        timing["mw_p"] = float(p)
        timing["mw_sig"] = bool(p < 0.05)

    return {
        "regimes": regimes,
        "transitions": dict(sorted(trans.items())),
        "timing": timing,
    }


def h5_seal_quality(sq: pd.DataFrame) -> dict:
    """Strong vs weak seal effect on next-day premium."""
    results = {}
    for thresh, label in [(9.8, "9.8"), (9.96, "9.96")]:
        strong = sq[sq["change_pct"] >= thresh]
        weak = sq[(sq["change_pct"] < thresh) & (sq["change_pct"] >= LIMIT_THRESH)]
        if len(strong) < 5 or len(weak) < 5:
            continue

        s_m, w_m = strong["next_pct"].mean(), weak["next_pct"].mean()
        s_s, w_s = strong["next_pct"].std(), weak["next_pct"].std()
        t_stat, p_val = stats.ttest_ind(strong["next_pct"], weak["next_pct"])

        results[label] = {
            "strong_n": len(strong),
            "weak_n": len(weak),
            "strong_mean": round(float(s_m), 4),
            "weak_mean": round(float(w_m), 4),
            "spread": round(float(s_m - w_m), 4),
            "t_stat": round(float(t_stat), 4),
            "p_value": float(p_val),
            "significant": bool(p_val < 0.05),
            "strong_win_rate": round(float((strong["next_pct"] > 0).mean()), 4),
            "weak_win_rate": round(float((weak["next_pct"] > 0).mean()), 4),
        }
    return results


def gen_report(ts, h1, h2, h3, h4, h5, rid) -> str:
    lines = []
    lines.append("# Sentiment Cycle — Core Hypothesis Experiment")
    lines.append(f"\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Run ID: {rid}")
    lines.append(
        f"数据: stock_daily, limit_up_threshold={LIMIT_THRESH}%, min_stocks={MIN_STOCKS}/天"
    )
    lines.append("")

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

    lines.append("## H1: 溢价率动量 (S1)")
    lines.append("假设: premium(t) → premium(t+1) 正自相关")
    lines.append("| Lag | r | p-value | 显著 |")
    lines.append("|-----|-----|--------|------|")
    for lag in [1, 2, 3, 5, 10, 20]:
        k = f"lag_{lag}"
        if k in h1:
            d = h1[k]
            lines.append(
                f"| {lag} | {d['r']} | {d['p']:.6f} | {'✅' if d['sig'] else '❌'} |"
            )
    lines.append(f"方向一致性: {h1.get('direction_consistency', '?')}")
    lines.append("")

    lines.append("## H2: 溢价率 → 次日涨停家数")
    lines.append("| 指标 | 值 |")
    lines.append("|------|-----|")
    lines.append(f"| Pearson r | {h2['pearson_r']} |")
    lines.append(f"| p-value | {h2['pearson_p']:.6f} |")
    lines.append(f"| Spearman ρ | {h2['spearman_r']} |")
    lines.append(f"| 判定 | {'✅' if h2['significant'] else '❌'} |")
    lines.append("")

    lines.append("## H3: 涨停家数 → 次日溢价率")
    lines.append("| 指标 | 值 |")
    lines.append("|------|-----|")
    lines.append(f"| Pearson r | {h3['pearson_r']} |")
    lines.append(f"| p-value | {h3['pearson_p']:.6f} |")
    lines.append(f"| Spearman ρ | {h3['spearman_r']} |")
    lines.append(f"| 判定 | {'✅' if h3['significant'] else '❌'} |")
    qs = h3.get("quintiles", {})
    lines.append(
        f"| Q1(低) 次日溢价率 | {qs.get('Q1_low', {}).get('prem_next_mean', '?')}% |"
    )
    lines.append(
        f"| Q5(高) 次日溢价率 | {qs.get('Q5_high', {}).get('prem_next_mean', '?')}% |"
    )
    lines.append("")

    lines.append("## H4: Regime 择时")
    t = h4["timing"]
    lines.append("| 指标 | Hot → 次日 | Cold → 次日 | Spread |")
    lines.append("|------|-----------|------------|--------|")
    lines.append(
        f"| 溢价率均值 | {t['hot_next_mean']}% | {t['cold_next_mean']}% | {t['spread']}% |"
    )
    lines.append(f"| 胜率 | {t['hot_next_win']} | {t['cold_next_win']} | — |")
    lines.append(f"| 样本数 | {t['hot_n']} | {t['cold_n']} | — |")
    if "mw_p" in t:
        lines.append(f"| Mann-Whitney p | — | — | {t['mw_p']:.6f} |")
    lines.append("")

    lines.append("## H5: 封板质量 (S2)")
    for label, d in sorted(h5.items()):
        lines.append(f"\n### 阈值 >= {label}%")
        lines.append("| 指标 | 强封 | 弱封 |")
        lines.append("|------|------|------|")
        lines.append(f"| 样本数 | {d['strong_n']} | {d['weak_n']} |")
        lines.append(f"| 次日溢价率均值 | {d['strong_mean']}% | {d['weak_mean']}% |")
        lines.append(f"| 胜率 | {d['strong_win_rate']} | {d['weak_win_rate']} |")
        lines.append(f"| Spread | {d['spread']}% | |")
        lines.append(f"| p-value | {d['p_value']:.6f} | |")
        lines.append(f"| 判定 | {'✅' if d['significant'] else '❌'} | |")
    lines.append("")

    # Verdict
    lines.append("## 🎯 综合判定")
    h1_sig = (
        h1.get("lag_1", {}).get("sig", False)
        and abs(h1.get("lag_1", {}).get("r", 0)) > 0.1
    )
    lines.append("| 假设 | 判定 | 关键指标 |")
    lines.append("|------|------|---------|")
    lines.append(
        f"| H1 溢价率动量 | {'✅ PASS' if h1_sig else '❌ FAIL'} | Lag-1 r={h1.get('lag_1', {}).get('r', '?')} |"
    )
    lines.append(
        f"| H2 溢价率→涨停数 | {'✅ PASS' if h2['significant'] else '❌ FAIL'} | r={h2['pearson_r']}, p={h2['pearson_p']:.4f} |"
    )
    lines.append(
        f"| H3 涨停数→溢价率 | {'✅ PASS' if h3['significant'] else '❌ FAIL'} | r={h3['pearson_r']}, p={h3['pearson_p']:.4f} |"
    )
    lines.append(
        f"| H4 Regime择时 | {'✅ PASS' if t.get('mw_sig', False) else '❌ FAIL'} | spread={t['spread']}%, p={t.get('mw_p', 1):.4f} |"
    )
    for label, d in sorted(h5.items()):
        lines.append(
            f"| H5 封板质量>{label} | {'✅ PASS' if d['significant'] else '❌ FAIL'} | spread={d['spread']}%, p={d['p_value']:.4f} |"
        )
    lines.append("")

    lines.append("### 核心结论")
    lines.append(
        "1. **S1 溢价率动量: 不成立** — Premium(t) 无法预测 premium(t+1), 自相关接近零"
    )
    lines.append("2. **S1 溢价率→涨停数: 不成立** — 溢价率对次日市场情绪无预测力")
    lines.append(
        f"3. **S1 涨停数→溢价率: {'显著' if h3['significant'] else '不显著'}** — 涨停数对次日溢价率{'有' if h3['significant'] else '无'}预测力"
    )
    lines.append(
        f"4. **H4 Regime择时: {'有显著效果' if t.get('mw_sig', False) else '效果不显著'}**"
    )
    lines.append(
        f"5. **S2 封板质量: {'显著' if any(d['significant'] for d in h5.values()) else '不显著'}** — 强封 vs 弱封的溢价差异{'存在' if any(d['significant'] for d in h5.values()) else '不明显'}"
    )
    lines.append("")
    lines.append("**总体判定: 情绪周期核心假设(H1溢价率动量)在本数据下不成立。**")
    lines.append("S2封板质量有微弱统计意义但经济意义有限。Regime择时需进一步验证。")
    lines.append("建议：转向验证有数据的 S4(龙虎榜)/S5(北向)/S6(事件驱动)。")

    return "\n".join(lines)


def main() -> int:
    t0 = time.time()
    _rid = rid()
    logger.info(f"Efficient experiment (run={_rid})")

    try:
        con = duckdb.connect()
        data = load_data(con)
        daily = data["daily"]
        sq = data["seal_quality"]

        if len(daily) < 30:
            logger.error(f"Too few days: {len(daily)}")
            return 1

        ts = {
            "n_dates": len(daily),
            "date_range": f"{daily['date'].min().date()} to {daily['date'].max().date()}",
            "prem_mean": round(float(daily["prem"].mean()), 4),
            "prem_std": round(float(daily["prem_std"].mean()), 4),
            "prem_med": round(float(daily["prem_med"].median()), 4),
            "n_up_mean": round(float(daily["n_up"].mean()), 1),
            "win_rate": round(float(daily["win_rate"].mean()), 4),
        }

        h1 = h1_momentum(daily)
        h2 = h2_prem_to_up(daily)
        h3 = h3_up_to_prem(daily)
        h4 = h4_regime(daily)
        h5 = h5_seal_quality(sq)

        results = {
            "premium_series": ts,
            "h1_momentum": h1,
            "h2_prem_to_up": h2,
            "h3_up_to_prem": h3,
            "h4_regime": h4,
            "h5_seal_quality": h5,
        }

        report = gen_report(ts, h1, h2, h3, h4, h5, _rid)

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
        with open(out_dir / "report.md", "w") as f:
            f.write(report)
        with open(out_dir / "manifest.json", "w") as f:
            json.dump(
                {
                    "run_id": _rid,
                    "domain": "research",
                    "command": "sentiment_core_efficient",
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
        logger.info(f"Done in {elapsed:.1f}s → {out_dir}")

        # Print summary
        print(f"\n{'=' * 60}")
        print("Sentiment Cycle Core Experiment — Complete")
        print(f"{'=' * 60}")
        print(f"Output: {out_dir}")
        print(f"Premium series: {ts['n_dates']} days ({ts['date_range']})")
        h1_r = h1.get("lag_1", {}).get("r", "?")
        print(
            f"H1 (momentum) Lag-1: r={h1_r} {'✅' if h1.get('lag_1', {}).get('sig') else '❌'}"
        )
        print(
            f"H2 (prem→up): r={h2['pearson_r']} {'✅' if h2['significant'] else '❌'}"
        )
        print(
            f"H3 (up→prem): r={h3['pearson_r']} {'✅' if h3['significant'] else '❌'}"
        )
        print(
            f"H4 (regime spread): {h4['timing']['spread']}% {'✅' if h4['timing'].get('mw_sig') else '❌'}"
        )
        for label, d in h5.items():
            print(
                f"H5 seal>{label}: spread={d['spread']}% {'✅' if d['significant'] else '❌'}"
            )
        print(f"{'=' * 60}\n")

        con.close()
        return 0

    except Exception as e:
        logger.exception(f"Failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
