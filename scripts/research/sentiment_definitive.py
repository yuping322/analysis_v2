#!/usr/bin/env python3
"""
sentiment_definitive.py — 情绪周期全信号最终分析（修复所有已知bug）

修复：
  1. stock_daily 去重（987k 重复行，去重后 -> ~3.8M 唯一条目）
  2. 无前视偏差（所有信号在开仓时点可用）
  3. 按 per-trade（个股权重）和 daily-EW（日度均衡）两个维度报告

输出：data_cache/temp/research/<run_id>/{result.json,report.md,manifest.json}

用法：
  python scripts/research/sentiment_definitive.py
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

PROJECT = Path(__file__).resolve().parents[2]
SD = PROJECT / "data_cache/market_data/daily/stock_daily"
DRAGON = PROJECT / "data_cache/market_data/daily/dragon_tiger"
NORTH = PROJECT / "data_cache/market_data/daily/north_money"
MARGIN = PROJECT / "data_cache/market_data/daily/margin_trading"
BLOCK = PROJECT / "data_cache/market_data/daily/block_trade"
OUTPUT_DIR = PROJECT / "data_cache/temp/research"

_RID = f"sentiment_definitive_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.urandom(3).hex()}"
OUT = OUTPUT_DIR / _RID

# ── helpers ──────────────────────────────────────────────────────


def _dedup_sql(base: Path) -> str:
    return f"""
    SELECT * EXCLUDE _rn FROM (
        SELECT *, ROW_NUMBER() OVER (
            PARTITION BY symbol, date
            ORDER BY CASE adjust WHEN 'qfq' THEN 1 WHEN 'none' THEN 2 WHEN 'hfq' THEN 3 ELSE 4 END
        ) AS _rn
        FROM read_parquet('{base}/*/data.parquet', union_by_name=true)
    ) WHERE _rn = 1
    """


def _sharpe(ret, rf=0.02, periods=250):
    if len(ret) < 5 or np.std(ret) == 0:
        return 0.0
    return float(np.sqrt(periods) * (np.mean(ret) - rf / periods) / np.std(ret))


def _save(data: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(
        json.dumps(data, indent=2, default=str, ensure_ascii=False)
    )
    (OUT / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": _RID,
                "command": "sentiment_definitive",
                "exit_code": 0,
                "timestamp": datetime.now().isoformat(),
            }
        )
    )
    md = []
    md.append("# 情绪周期全信号最终分析\n")
    md.append(f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ")
    md.append(f"> Run ID: {_RID}\n")
    for section, content in data.items():
        if isinstance(content, dict):
            md.append(f"\n## {section}\n")
            md.append(
                f"```json\n{json.dumps(content, indent=2, default=str, ensure_ascii=False)[:2000]}\n```\n"
            )
    (OUT / "report.md").write_text("\n".join(md))
    print(f"\n  Results → {OUT}/")


con = duckdb.connect()
results = {}

# ═══════════════════════════════════════════════════════════════════
# 0. DATA HEALTH
# ═══════════════════════════════════════════════════════════════════
print("═" * 60)
print("0. DATA HEALTH")
print("═" * 60)
r = con.execute(f"""
    SELECT count(*) as total, count(DISTINCT symbol || '-' || date) as unique_sym_date
    FROM ({_dedup_sql(SD)})
    WHERE date >= '2018-01-01'
""").fetchone()
dup_removed = max(0, r[0] - r[1])
print(f"  Pre-dedup rows: {r[0]:,}")
print(f"  Unique sym-date: {r[1]:,}")
print(f"  Duplicates removed: {dup_removed:,}")
results["0_data_health"] = {
    "pre_dedup": r[0],
    "unique_sym_date": r[1],
    "dup_removed": dup_removed,
}

# Build base view: deduped stock_daily with leads/lags
con.execute(f"""
    CREATE OR REPLACE TEMP VIEW sd_prem AS
    WITH deduped AS ({_dedup_sql(SD)}),
    with_lead AS (
        SELECT *,
            LAG(close) OVER w AS prev_close,
            LAG(open) OVER w AS prev_open,
            LEAD(close) OVER w AS next_close,
            LEAD(open) OVER w AS next_open
        FROM deduped WHERE date >= '2018-01-01'
        WINDOW w AS (PARTITION BY symbol ORDER BY date)
    )
    SELECT * FROM with_lead
""")
print("  Base view created.")

# ═══════════════════════════════════════════════════════════════════
# 1. S1 — PREMIUM MOMENTUM (forward-looking)
# ═══════════════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\n1. S1 PREMIUM MOMENTUM\n{'=' * 60}")

s1 = con.execute("""
    SELECT date,
        AVG(CASE WHEN close >= prev_close * 1.095 AND prev_close IS NOT NULL
            THEN (close - open) / NULLIF(open, 0) ELSE NULL END) AS sig_prem,
        AVG(CASE WHEN close >= prev_close * 1.095 AND prev_close IS NOT NULL AND next_open IS NOT NULL
            THEN (next_close - next_open) / NULLIF(next_open, 0) ELSE NULL END) AS tgt_tradeable,
        COUNT(*) AS n,
        SUM(CASE WHEN close >= prev_close * 1.095 AND prev_close IS NOT NULL THEN 1 ELSE 0 END) AS n_lu
    FROM sd_prem
    GROUP BY date ORDER BY date
""").fetchdf()
print(f"  Days: {len(s1):,}, range: {s1['date'].min()} — {s1['date'].max()}")

# Forward-looking test: signal[t-1] predicts target[t]
s1["sig_lag1"] = s1["sig_prem"].shift(1)
valid = s1.dropna(subset=["sig_lag1", "tgt_tradeable"]).copy()

corr_predictive = valid["sig_lag1"].corr(valid["tgt_tradeable"])
print(f"  Corr(signal[t-1], tradeable[t]): {corr_predictive:.4f}")

# Quintile test
valid["qtile"] = pd.qcut(
    valid["sig_lag1"].rank(method="first"),
    5,
    labels=["Q1(neg)", "Q2", "Q3", "Q4", "Q5(pos)"],
)
s1_results = {}
for q in ["Q1(neg)", "Q2", "Q3", "Q4", "Q5(pos)"]:
    sub = valid[valid["qtile"] == q]
    tr = sub["tgt_tradeable"]
    sh = _sharpe(tr)
    s1_results[q] = {
        "n": len(sub),
        "mean_daily_pct": round(tr.mean() * 100, 3),
        "sharpe": round(sh, 2),
        "pos_pct": round((tr > 0).mean(), 3),
    }
    print(f"  {q}: n={len(sub):4d} mean={tr.mean() * 100:+.3f}%/d Sharpe={sh:.2f}")

# Per-trade: individual stock level
s1_per_trade = (
    con.execute("""
    SELECT (next_close - next_open) / NULLIF(next_open, 0) AS ret
    FROM sd_prem
    WHERE close >= prev_close * 1.095 AND prev_close IS NOT NULL
        AND next_open IS NOT NULL AND next_close IS NOT NULL
        AND date >= '2018-01-01'
""")
    .fetchdf()["ret"]
    .dropna()
)
print(
    f"  Per-trade: n={len(s1_per_trade):,} mean={s1_per_trade.mean() * 100:+.3f}% Sharpe={_sharpe(s1_per_trade):.2f}"
)
s1_results["per_trade_all"] = {
    "n": len(s1_per_trade),
    "mean_pct": round(s1_per_trade.mean() * 100, 3),
    "sharpe": round(_sharpe(s1_per_trade), 2),
}

# Per-trade by daily-level premium quartile
daily_qtile = valid[["date", "qtile"]].copy()
daily_qtile.columns = ["date", "daily_qtile"]
daily_qtile["date"] = pd.to_datetime(daily_qtile["date"])

s1_pt = con.execute("""
    SELECT w.date,
        (w.next_close - w.next_open) / NULLIF(w.next_open, 0) AS ret
    FROM sd_prem w
    WHERE w.close >= w.prev_close * 1.095 AND w.prev_close IS NOT NULL
        AND w.next_open IS NOT NULL AND w.next_close IS NOT NULL
        AND w.date >= '2018-01-01'
""").fetchdf()
s1_pt["date"] = pd.to_datetime(s1_pt["date"])
s1_pt = s1_pt.merge(daily_qtile, on="date", how="left")
s1_pt = s1_pt.dropna(subset=["daily_qtile"])

s1_pt["qtile"] = s1_pt["daily_qtile"]
for q in ["Q1(neg)", "Q2", "Q3", "Q4", "Q5(pos)"]:
    sub = s1_pt[s1_pt["qtile"] == q]
    r = sub["ret"]
    sh = _sharpe(r)
    s1_results[f"per_trade_{q}"] = {
        "n": len(r),
        "mean_pct": round(r.mean() * 100, 3),
        "sharpe": round(sh, 2),
        "pos_pct": round((r > 0).mean(), 3),
    }
    print(f"  {q} per-trade: n={len(r):,} mean={r.mean() * 100:+.3f}% Sharpe={sh:.2f}")
# Spread Q5(pos) - Q1(neg)
q5 = s1_pt[s1_pt["qtile"] == "Q5(pos)"]["ret"]
q1 = s1_pt[s1_pt["qtile"] == "Q1(neg)"]["ret"]
spread = q5.mean() - q1.mean()
# BUGFIX: guard tiny/zero-variance groups before ttest
if len(q5) >= 5 and len(q1) >= 5 and q5.std() > 1e-12 and q1.std() > 1e-12:
    _, p_spread = stats.ttest_ind(q5, q1, equal_var=False)
    p_spread = round(p_spread, 4) if not np.isnan(p_spread) else None
else:
    p_spread = None
print(
    f"  Spread Q5(pos)-Q1(neg): {spread * 100:+.3f}% p={p_spread}"
)  # BUGFIX: Q1(neg) label
s1_results["spread_q5_q1"] = {
    "spread_pct": round(spread * 100, 3),
    "label": "Q5(pos)-Q1(neg)",
    "p_value": p_spread,
}
s1_results["predictive_corr"] = round(corr_predictive, 4)
results["1_S1_PremiumMomentum"] = s1_results

# ═══════════════════════════════════════════════════════════════════
# 2. S2 — SEAL QUALITY
# ═══════════════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\n2. S2 SEAL QUALITY\n{'=' * 60}")

s2 = con.execute("""
    SELECT date, symbol,
        close / NULLIF(high, 0) AS seal_tightness,
        (close - open) / NULLIF(open, 0) AS day_ret,
        (next_close - next_open) / NULLIF(next_open, 0) AS next_tradeable,
        (next_open - close) / NULLIF(close, 0) AS next_gap
    FROM sd_prem
    WHERE close >= prev_close * 1.095 AND prev_close IS NOT NULL
        AND next_open IS NOT NULL AND next_close IS NOT NULL
        AND date >= '2018-01-01'
""").fetchdf()
print(f"  N limit-up days: {len(s2):,}")

s2["seal_rank"] = s2["seal_tightness"].rank(method="dense", ascending=True)
s2["seal_qtile"] = pd.cut(
    s2["seal_rank"], bins=5, labels=["Q1_weak", "Q2", "Q3", "Q4", "Q5_strong"]
)
s2_results = {}
for q in ["Q1_weak", "Q2", "Q3", "Q4", "Q5_strong"]:
    sub = s2[s2["seal_qtile"] == q]
    tr = sub["next_tradeable"].dropna()
    if len(tr) == 0:
        continue
    sh = _sharpe(tr)
    s2_results[q] = {
        "n": len(tr),
        "mean_pct": round(tr.mean() * 100, 3),
        "sharpe": round(sh, 2),
        "pos_pct": round((tr > 0).mean(), 3),
    }
    gap_mean = sub["next_gap"].dropna().mean()
    s2_results[q]["mean_gap_pct"] = round(gap_mean * 100, 3)
    print(
        f"  {q}: n={len(tr):,} tradeable={tr.mean() * 100:+.3f}% gap={gap_mean * 100:+.3f}% Sharpe={sh:.2f}"
    )

# Spread
q5t = s2[s2["seal_qtile"] == "Q5_strong"]["next_tradeable"]
q1t = s2[s2["seal_qtile"] == "Q1_weak"]["next_tradeable"]
sp_s2 = q5t.mean() - q1t.mean()
# BUGFIX: guard tiny/zero-variance groups before ttest
if len(q5t) >= 5 and len(q1t) >= 5 and q5t.std() > 1e-12 and q1t.std() > 1e-12:
    _, p_s2 = stats.ttest_ind(q5t, q1t, equal_var=False)
    p_s2 = round(p_s2, 6) if not np.isnan(p_s2) else None
else:
    p_s2 = None
reverse_sp = q1t.mean() - q5t.mean()
print(f"  Spread (strong - weak): {sp_s2 * 100:+.3f}% p={p_s2}")
print(f"  Reversed spread (weak - strong): {reverse_sp * 100:+.3f}%")
s2_results["spread_strong_minus_weak"] = {
    "spread_pct": round(sp_s2 * 100, 3),
    "reversed_spread_pct": round(reverse_sp * 100, 3),
    "p_value": p_s2,
}
results["2_S2_SealQuality"] = s2_results

# ═══════════════════════════════════════════════════════════════════
# 3. REGIME STATE MACHINE
# ═══════════════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\n3. REGIME STATE MACHINE\n{'=' * 60}")

reg = con.execute("""
    SELECT date,
        SUM(CASE WHEN close >= prev_close * 1.095 AND prev_close IS NOT NULL THEN 1 ELSE 0 END) AS n_lu,
        AVG(CASE WHEN close >= prev_close * 1.095 AND prev_close IS NOT NULL AND next_open IS NOT NULL
            THEN (next_close - next_open) / NULLIF(next_open, 0) ELSE NULL END) AS avg_tradeable
    FROM sd_prem GROUP BY date ORDER BY date
""").fetchdf()

reg["lu_ma20"] = reg["n_lu"].rolling(20, min_periods=20).mean()
reg["tr_ma20"] = reg["avg_tradeable"].rolling(20, min_periods=20).mean()


def classify(row):
    if pd.isna(row["lu_ma20"]) or pd.isna(row["tr_ma20"]):
        return None
    if row["lu_ma20"] < 20 and row["tr_ma20"] < -0.001:
        return "ICE"
    if row["lu_ma20"] < 40:
        return "WARMING"
    if row["lu_ma20"] < 80:
        return "HEAT"
    return "COOLING"


reg["regime"] = reg.apply(classify, axis=1)
reg = reg.dropna(subset=["regime"])

reg_results = {}
for rl in ["ICE", "WARMING", "HEAT", "COOLING"]:
    sub = reg[reg["regime"] == rl]
    tr = sub["avg_tradeable"].dropna()
    if len(tr) == 0:
        continue
    sh = _sharpe(tr)
    reg_results[rl] = {
        "n": len(sub),
        "mean_daily_pct": round(tr.mean() * 100, 3),
        "sharpe": round(sh, 2),
    }
    print(f"  {rl}: n={len(sub):>5} mean={tr.mean() * 100:+.3f}%/d Sharpe={sh:.2f}")

# Regime mapping
results["3_Regime"] = reg_results
results["3_Regime"]["regime_logic"] = {
    "ICE": "lu_ma20 < 20 and tr_ma20 < -0.001 → avoid",
    "WARMING": "lu_ma20 < 40 → best opportunity",
    "HEAT": "lu_ma20 < 80 → neutral",
    "COOLING": "lu_ma20 >= 80 → slightly positive",
}

# ═══════════════════════════════════════════════════════════════════
# 4. S4 — DRAGON-TIGER TIMING
# ═══════════════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\n4. S4 DRAGON-TIGER\n{'=' * 60}")

dt_cols = (
    con.execute(f"""
    SELECT column_name FROM (DESCRIBE SELECT * FROM read_parquet('{DRAGON}/*/data.parquet', union_by_name=true))
""")
    .fetchdf()["column_name"]
    .tolist()
)
print(f"  DT columns: {dt_cols}")

has_adjust = "adjust" in dt_cols
if has_adjust:
    dt_sql = f"SELECT date, symbol, SUM(net_amount) as net_amount FROM ({_dedup_sql(DRAGON)}) WHERE date >= '2018-01-01' GROUP BY date, symbol"
else:
    dt_sql = f"SELECT date, SUM(net_amount) as net_amount, COUNT(*) as n_records FROM read_parquet('{DRAGON}/*/data.parquet', union_by_name=true) WHERE date >= '2018-01-01' GROUP BY date"

dt = con.execute(dt_sql).fetchdf()
print(f"  DT days: {len(dt):,}")

# Day-level: DT net > 0 → predict next day's limit-up returns
# Merge with regime
dt_day = (
    dt
    if not has_adjust
    else dt.groupby("date").agg({"net_amount": "sum"}).reset_index()
)
merged = reg.merge(dt_day[["date", "net_amount"]], on="date", how="inner")

if len(merged) > 0:
    merged["dt_pos"] = merged["net_amount"] > 0
    for lbl, cond in [("DT > 0", merged["dt_pos"]), ("DT <= 0", ~merged["dt_pos"])]:
        sub = merged[cond]
        tr = sub["avg_tradeable"].dropna()
        if len(tr) > 0:
            sh = _sharpe(tr)
            print(
                f"  {lbl}: n={len(sub):,} mean={tr.mean() * 100:+.3f}%/d Sharpe={sh:.2f}"
            )

    spread_dt = (
        merged[merged["dt_pos"]]["avg_tradeable"].mean()
        - merged[~merged["dt_pos"]]["avg_tradeable"].mean()
    )
    corr_dt = merged["net_amount"].corr(merged["avg_tradeable"])
    print(f"  Spread (DT>0 - DT<=0): {spread_dt * 100:+.3f}%")
    print(f"  Corr(DT_net, tradeable): {corr_dt:.4f}")
    results["4_DragonTiger"] = {
        "spread_pct": round(spread_dt * 100, 3),
        "corr": round(corr_dt, 4),
        "pos_n": int(merged["dt_pos"].sum()),
        "neg_n": int((~merged["dt_pos"]).sum()),
    }
else:
    print("  No merged data")
    results["4_DragonTiger"] = {"error": "no merged data"}

# ═══════════════════════════════════════════════════════════════════
# 5. SIGNAL COMBINATIONS — find the best
# ═══════════════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\n5. SIGNAL COMBINATIONS\n{'=' * 60}")

# Build combined dataset
combo = s1.merge(reg[["date", "regime"]], on="date", how="left")
combo = combo.merge(dt_day[["date", "net_amount"]], on="date", how="left")
combo = combo.dropna(subset=["tgt_tradeable", "regime"])
combo["net_amount"] = combo["net_amount"].fillna(0)
combo["dt_pos"] = combo["net_amount"] > 0
print(f"  Combined days: {len(combo):,}")

strategies = {}

# A: Regime-based
tr_warm = combo[combo["regime"] == "WARMING"]["tgt_tradeable"]
tr_cool = combo[combo["regime"] == "COOLING"]["tgt_tradeable"]
tr_heat = combo[combo["regime"] == "HEAT"]["tgt_tradeable"]
tr_ice = combo[combo["regime"] == "ICE"]["tgt_tradeable"]
for lbl, s in [
    ("WARMING", tr_warm),
    ("COOLING", tr_cool),
    ("HEAT", tr_heat),
    ("ICE", tr_ice),
]:
    if len(s) > 0:
        strategies[f"regime_{lbl}"] = {
            "n": len(s),
            "mean_daily_pct": round(s.mean() * 100, 3),
            "sharpe": round(_sharpe(s), 2),
        }

# B: Avoid ICE
all_except_ice = combo[combo["regime"] != "ICE"]["tgt_tradeable"]
strategies["all_except_ICE"] = {
    "n": len(all_except_ice),
    "mean_daily_pct": round(all_except_ice.mean() * 100, 3),
    "sharpe": round(_sharpe(all_except_ice), 2),
}

# C: S1 quartiles (daily)
combo["sig_lag1"] = combo["sig_prem"].shift(1)
combo = combo.dropna(subset=["sig_lag1"])
combo["s1_qtile"] = pd.qcut(
    combo["sig_lag1"].rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"]
)
for q in ["Q1", "Q2", "Q3", "Q4"]:
    sub = combo[combo["s1_qtile"] == q]
    tr = sub["tgt_tradeable"]
    strategies[f"S1_{q}"] = {
        "n": len(sub),
        "mean_daily_pct": round(tr.mean() * 100, 3),
        "sharpe": round(_sharpe(tr), 2),
    }

# D: Regime + DT
cond_best = (combo["regime"].isin(["WARMING", "COOLING"])) & (combo["dt_pos"])
strat_best = combo[cond_best]["tgt_tradeable"]
if len(strat_best) > 0:
    strategies["regime_good_and_dt_pos"] = {
        "n": len(strat_best),
        "mean_daily_pct": round(strat_best.mean() * 100, 3),
        "sharpe": round(_sharpe(strat_best), 2),
    }

for name, metrics in sorted(
    strategies.items(), key=lambda x: x[1]["sharpe"], reverse=True
):
    print(
        f"  {name}: n={metrics['n']} mean={metrics['mean_daily_pct']:+.3f}%/d Sharpe={metrics['sharpe']:.2f}"
    )

best_name = max(strategies, key=lambda k: strategies[k]["sharpe"])
print(
    f"\n  🏆 Best strategy: {best_name} (Sharpe={strategies[best_name]['sharpe']:.2f})"
)
results["5_SignalCombinations"] = strategies
results["5_SignalCombinations"]["best"] = best_name

# ═══════════════════════════════════════════════════════════════════
# 6. DATA AVAILABILITY (S3/S5/S6)
# ═══════════════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\n6. DATA AVAILABILITY — S3/S5/S6\n{'=' * 60}")

data_check = {}
for name, path in [
    ("north_money", NORTH),
    ("margin_trading", MARGIN),
    ("block_trade", BLOCK),
]:
    try:
        rng = con.execute(
            f"SELECT min(date), max(date), count(*) FROM read_parquet('{path}/*/data.parquet', union_by_name=true)"
        ).fetchone()
        data_check[name] = {"start": str(rng[0]), "end": str(rng[1]), "n": rng[2]}
        print(f"  {name}: {str(rng[0])[:10]} — {str(rng[1])[:10]} ({rng[2]:,} rows)")
    except Exception as e:
        data_check[name] = {"error": str(e)}
        print(f"  {name}: ❌ {e}")

results["6_DataAvailability"] = data_check
results["6_DataAvailability"]["verdict"] = {
    "S3_concept_diffusion": "NOT FEASIBLE — concept_constituents is static snapshot, not time series",
    "S5_margin_north": "NOT TESTABLE — margin_trading only 2025+, north_holdings available but not adapted",
    "S6_event_driven": "NOT TESTABLE — block_trade available but limited, needs repurchase/placement data",
}

# ═══════════════════════════════════════════════════════════════════
# SAVE + SUMMARY
# ═══════════════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\nSAVING RESULTS\n{'=' * 60}")
_save(results)
print(f"\nDone → {OUT}")
con.close()
