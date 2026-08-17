#!/usr/bin/env python3
"""
sentiment_s5_s6.py — 情绪周期 S5/S6 信号分析与组合

测试：
  S5a: 资金流 (money_flow) — 市场级超级大单/大单净流入作为择时
  S5b: 北向持仓变化 (north_holdings) — 北向资金边际变化
  S5c: 融资融券变化 (margin_trading) — 杠杆资金边际变化
  S6:  大宗交易 (block_trade) — 折溢价、大宗净买入

组合测试所有信号，找到最佳策略

输出：data_cache/temp/research/<run_id>/{result.json,report.md,manifest.json}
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

# ── paths ──────────────────────────────────────────────────
PROJECT = Path(__file__).resolve().parents[2]
SD = PROJECT / "data_cache/market_data/daily/stock_daily"
DRAGON = PROJECT / "data_cache/market_data/daily/dragon_tiger"
NORTH = PROJECT / "data_cache/market_data/daily/north_holdings"
MARGIN = PROJECT / "data_cache/market_data/daily/margin_trading"
MONEY_FLOW = PROJECT / "data_cache/market_data/daily/money_flow"
BLOCK = PROJECT / "data_cache/market_data/daily/block_trade"
OUTPUT_DIR = PROJECT / "data_cache/temp/research"

_RID = (
    f"sentiment_s5_s6_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.urandom(3).hex()}"
)
OUT = OUTPUT_DIR / _RID


# ── helpers ────────────────────────────────────────────────
def _sharpe(ret, rf=0.02, periods=250) -> float:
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
                "command": "sentiment_s5_s6",
                "exit_code": 0,
                "timestamp": datetime.now().isoformat(),
            }
        )
    )
    md = [
        f"# 情绪周期 S5/S6 综合分析\n> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"> Run ID: {_RID}\n",
    ]
    for section, content in data.items():
        if isinstance(content, dict) and any(
            isinstance(v, dict) for v in content.values()
        ):
            md.append(f"\n## {section}")
            text = json.dumps(content, indent=2, default=str, ensure_ascii=False)
            md.append(f"```json\n{text[:3000]}\n```\n")
    (OUT / "report.md").write_text("\n".join(md))
    print(f"\n  Results → {OUT}/")


con = duckdb.connect()

# ── stock_daily base view ──────────────────────────────────
SD_SQL = f"""
    SELECT * EXCLUDE _rn FROM (
        SELECT sd.*, ROW_NUMBER() OVER (
            PARTITION BY sd.symbol, sd.date
            ORDER BY CASE sd.adjust WHEN 'qfq' THEN 1 WHEN 'none' THEN 2 WHEN 'hfq' THEN 3 ELSE 4 END
        ) AS _rn
        FROM read_parquet('{SD}/*/data.parquet', union_by_name=true) sd
    ) WHERE _rn = 1
"""

print("═" * 60 + "\n0. BUILD BASE VIEW\n" + "═" * 60)

con.execute(f"""
    CREATE OR REPLACE TEMP VIEW sd_vw AS
    SELECT *,
        LAG(close) OVER w AS prev_close,
        LAG(open) OVER w AS prev_open,
        LEAD(close) OVER w AS next_close,
        LEAD(open) OVER w AS next_open
    FROM ({SD_SQL})
    WHERE date >= '2018-01-01'
    WINDOW w AS (PARTITION BY symbol ORDER BY date)
""")

# ── market-level daily aggregation ─────────────────────────
market_daily = con.execute("""
    SELECT date,
        SUM(CASE WHEN close >= prev_close * 1.095 AND prev_close IS NOT NULL THEN 1 ELSE 0 END) AS n_limit_up,
        AVG(CASE WHEN close >= prev_close * 1.095 AND prev_close IS NOT NULL AND next_open IS NOT NULL
            THEN (next_close - next_open) / NULLIF(next_open, 0) ELSE NULL END) AS avg_tradeable
    FROM sd_vw GROUP BY date ORDER BY date
""").fetchdf()
market_daily["date"] = pd.to_datetime(market_daily["date"])
market_daily["lu_ma20"] = market_daily["n_limit_up"].rolling(20, min_periods=20).mean()
market_daily["tr_ma20"] = (
    market_daily["avg_tradeable"].rolling(20, min_periods=20).mean()
)


def _regime(row):
    if pd.isna(row["lu_ma20"]) or pd.isna(row["tr_ma20"]):
        return None
    if row["lu_ma20"] < 20 and row["tr_ma20"] < -0.001:
        return "ICE"
    if row["lu_ma20"] < 40:
        return "WARMING"
    if row["lu_ma20"] < 80:
        return "HEAT"
    return "COOLING"


market_daily["regime"] = market_daily.apply(_regime, axis=1)
print(f"  Market daily: {len(market_daily):,} days")

# ═══════════════════════════════════════════════════════════
# 1. S5a — MONEY FLOW (market-level institutional flow)
# ═══════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\n1. S5a — MONEY FLOW\n{'=' * 60}")

mf_raw = con.execute(f"""
    SELECT date,
        SUM(super_large_net_inflow) AS super_large_total,
        SUM(large_net_inflow) AS large_total,
        SUM(medium_net_inflow) AS medium_total,
        SUM(small_net_inflow) AS small_total,
        SUM(net_inflow) AS net_total,
        AVG(net_inflow_pct * 100) AS avg_net_pct_bps,
        COUNT(DISTINCT symbol) AS n_stocks
    FROM read_parquet('{MONEY_FLOW}/*/data.parquet', union_by_name=true)
    WHERE net_inflow IS NOT NULL
    GROUP BY date ORDER BY date
""").fetchdf()
mf_raw["date"] = pd.to_datetime(mf_raw["date"])
mf_raw["inst_flow"] = mf_raw["super_large_total"] + mf_raw["large_total"]
mf_raw["retail_flow"] = mf_raw["medium_total"] + mf_raw["small_total"]

print(
    f"  Money flow: {len(mf_raw):,} days, {mf_raw['date'].min().date()} — {mf_raw['date'].max().date()}"
)
print(
    f"  Inst flow range: {mf_raw['inst_flow'].min():.2e} to {mf_raw['inst_flow'].max():.2e}"
)

# Merge with market with 1-day lag (signal[t-1] predicts target[t])
s5a = market_daily.merge(mf_raw, on="date", how="inner", suffixes=("", "_mf")).dropna(
    subset=["avg_tradeable"]
)
# Lag: today's money flow predicts tomorrow's tradeable
s5a["inst_pos"] = s5a["inst_flow"] > 0
s5a["net_pos"] = s5a["net_total"] > 0
s5a["retail_pos"] = s5a["retail_flow"] > 0

s5a_res = {}
for lbl, cond in [
    ("inst_pos", s5a["inst_pos"]),
    ("inst_neg", ~s5a["inst_pos"]),
    ("net_pos", s5a["net_pos"]),
    ("net_neg", ~s5a["net_pos"]),
]:
    sub = s5a[cond]
    tr = sub["avg_tradeable"]
    if len(tr) == 0:
        continue
    s5a_res[lbl] = {
        "n": len(sub),
        "mean_daily_pct": round(tr.mean() * 100, 3),
        "sharpe": round(_sharpe(tr), 2),
    }
    print(
        f"  {lbl}: n={len(sub):,} mean={tr.mean() * 100:+.3f}%/d Sharpe={_sharpe(tr):.2f}"
    )

s5a_res["corr_inst_flow"] = round(s5a["inst_flow"].corr(s5a["avg_tradeable"]), 4)
s5a_res["corr_net_total"] = round(s5a["net_total"].corr(s5a["avg_tradeable"]), 4)

# Quintile by institutional flow intensity
s5a = s5a.dropna(subset=["avg_net_pct_bps"])
s5a["flow_q"] = pd.qcut(
    s5a["avg_net_pct_bps"].rank(method="first"),
    5,
    labels=["Q1_selloff", "Q2", "Q3", "Q4", "Q5_buying"],
)
for q in ["Q1_selloff", "Q2", "Q3", "Q4", "Q5_buying"]:
    sub = s5a[s5a["flow_q"] == q]
    tr = sub["avg_tradeable"]
    if len(tr) < 5:
        continue
    s5a_res[f"flow_{q}"] = {
        "n": len(sub),
        "mean_daily_pct": round(tr.mean() * 100, 3),
        "sharpe": round(_sharpe(tr), 2),
    }

# Spread Q5-Q1
q5 = s5a[s5a["flow_q"] == "Q5_buying"]["avg_tradeable"]
q1 = s5a[s5a["flow_q"] == "Q1_selloff"]["avg_tradeable"]
if len(q5) >= 5 and len(q1) >= 5:
    spread = q5.mean() - q1.mean()
    _, p = stats.ttest_ind(q5, q1, equal_var=False)
    s5a_res["spread_Q5_Q1"] = {
        "spread_pct": round(spread * 100, 3),
        "p_value": round(p, 4) if not np.isnan(p) else None,
    }
    print(f"  Spread Q5-Q1: {spread * 100:+.3f}% p={p:.4f}")

results = {"1_S5a_MoneyFlow": s5a_res}

# ═══════════════════════════════════════════════════════════
# 2. S5b — NORTH HOLDINGS
# ═══════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\n2. S5b — NORTH HOLDINGS\n{'=' * 60}")

nh = con.execute(f"""
    SELECT date,
        COUNT(DISTINCT symbol) AS n_stocks,
        AVG(hold_ratio) AS avg_hold_ratio,
        SUM(hold_amount) AS total_hold_amount
    FROM read_parquet('{NORTH}/*/data.parquet', union_by_name=true)
    WHERE hold_shares > 0
    GROUP BY date ORDER BY date
""").fetchdf()
nh["date"] = pd.to_datetime(nh["date"])
print(
    f"  North: {len(nh):,} days, {nh['date'].min().date()} — {nh['date'].max().date()}"
)

s5b = market_daily.merge(nh, on="date", how="inner").dropna(subset=["avg_tradeable"])
s5b["ratio_chg"] = s5b["avg_hold_ratio"].diff()
s5b["ratio_up"] = s5b["ratio_chg"] > 0
s5b = s5b.dropna(subset=["ratio_chg"])

s5b_res = {}
for lbl, cond in [("ratio_up", s5b["ratio_up"]), ("ratio_down", ~s5b["ratio_up"])]:
    sub = s5b[cond]
    tr = sub["avg_tradeable"]
    if len(tr) == 0:
        continue
    s5b_res[lbl] = {
        "n": len(sub),
        "mean_daily_pct": round(tr.mean() * 100, 3),
        "sharpe": round(_sharpe(tr), 2),
    }
    print(
        f"  {lbl}: n={len(sub):,} mean={tr.mean() * 100:+.3f}%/d Sharpe={_sharpe(tr):.2f}"
    )

s5b_res["corr_ratio_chg"] = round(s5b["ratio_chg"].corr(s5b["avg_tradeable"]), 4)
results["2_S5b_NorthHoldings"] = s5b_res

# ═══════════════════════════════════════════════════════════
# 3. S5c — MARGIN TRADING (leverage sentiment)
# ═══════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\n3. S5c — MARGIN\n{'=' * 60}")

mg = con.execute(f"""
    SELECT date,
        SUM(margin_buy) AS tot_buy, SUM(margin_repay) AS tot_repay,
        SUM(margin_balance) AS tot_balance,
        SUM(short_balance) AS tot_short,
        COUNT(DISTINCT symbol) AS n_stocks
    FROM read_parquet('{MARGIN}/*/data.parquet', union_by_name=true)
    WHERE margin_balance IS NOT NULL
    GROUP BY date ORDER BY date
""").fetchdf()
mg["date"] = pd.to_datetime(mg["date"])
mg["net_buy"] = mg["tot_buy"] - mg["tot_repay"]
mg["net_buy_ratio"] = mg["net_buy"] / mg["tot_balance"].clip(lower=1e8)
print(
    f"  Margin: {len(mg):,} days, {mg['date'].min().date()} — {mg['date'].max().date()}"
)

s5c = market_daily.merge(mg, on="date", how="inner").dropna(
    subset=["avg_tradeable", "net_buy_ratio"]
)
s5c["net_buy_pos"] = s5c["net_buy"] > 0
s5c["mg_q"] = pd.qcut(
    s5c["net_buy_ratio"].rank(method="first"),
    5,
    labels=["Q1_repay", "Q2", "Q3", "Q4", "Q5_lever"],
)

s5c_res = {}
for lbl, cond in [
    ("net_buy_pos", s5c["net_buy_pos"]),
    ("net_buy_neg", ~s5c["net_buy_pos"]),
]:
    sub = s5c[cond]
    tr = sub["avg_tradeable"]
    if len(tr) == 0:
        continue
    s5c_res[lbl] = {
        "n": len(sub),
        "mean_daily_pct": round(tr.mean() * 100, 3),
        "sharpe": round(_sharpe(tr), 2),
    }
    print(
        f"  {lbl}: n={len(sub):,} mean={tr.mean() * 100:+.3f}%/d Sharpe={_sharpe(tr):.2f}"
    )

for q in ["Q1_repay", "Q2", "Q3", "Q4", "Q5_lever"]:
    sub = s5c[s5c["mg_q"] == q]
    tr = sub["avg_tradeable"]
    if len(tr) < 5:
        continue
    s5c_res[f"mg_{q}"] = {
        "n": len(sub),
        "mean_daily_pct": round(tr.mean() * 100, 3),
        "sharpe": round(_sharpe(tr), 2),
    }

s5c_res["corr_net_buy_ratio"] = round(
    s5c["net_buy_ratio"].corr(s5c["avg_tradeable"]), 4
)
results["3_S5c_Margin"] = s5c_res

# ═══════════════════════════════════════════════════════════
# 4. S6 — BLOCK TRADE (event-driven)
# ═══════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\n4. S6 — BLOCK TRADE\n{'=' * 60}")

bt = con.execute(f"""
    SELECT date,
        COUNT(*) AS n_trades,
        SUM(amount) AS total_amount,
        AVG(premium_rate) AS avg_premium,
        SUM(CASE WHEN premium_rate < 0 THEN amount ELSE 0 END) AS discount_amt,
        SUM(CASE WHEN premium_rate > 0 THEN amount ELSE 0 END) AS premium_amt
    FROM read_parquet('{BLOCK}/*/data.parquet', union_by_name=true)
    WHERE date >= '2018-01-01'
    GROUP BY date ORDER BY date
""").fetchdf()
bt["date"] = pd.to_datetime(bt["date"])
bt["prem_ratio"] = bt["premium_amt"] / bt["total_amount"].clip(lower=1)
print(
    f"  Block trade: {len(bt):,} days, {bt['date'].min().date()} — {bt['date'].max().date()}"
)

s6 = market_daily.merge(bt, on="date", how="inner").dropna(subset=["avg_tradeable"])
s6["prem_heavy"] = s6["prem_ratio"] > 0.5
s6["amt_high"] = s6["total_amount"] > s6["total_amount"].median()

s6_res = {}
for lbl, cond in [
    ("prem_heavy", s6["prem_heavy"]),
    ("prem_light", ~s6["prem_heavy"]),
    ("amt_high", s6["amt_high"]),
    ("amt_low", ~s6["amt_high"]),
]:
    sub = s6[cond]
    tr = sub["avg_tradeable"]
    if len(tr) == 0:
        continue
    s6_res[lbl] = {
        "n": len(sub),
        "mean_daily_pct": round(tr.mean() * 100, 3),
        "sharpe": round(_sharpe(tr), 2),
    }
    print(
        f"  {lbl}: n={len(sub):,} mean={tr.mean() * 100:+.3f}%/d Sharpe={_sharpe(tr):.2f}"
    )

s6_res["corr_prem_ratio"] = round(s6["prem_ratio"].corr(s6["avg_tradeable"]), 4)
s6_res["corr_amount"] = round(s6["total_amount"].corr(s6["avg_tradeable"]), 4)
results["4_S6_BlockTrade"] = s6_res

# ═══════════════════════════════════════════════════════════
# 5. COMBINED SIGNALS
# ═══════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\n5. COMBINED\n{'=' * 60}")

# ── DT signal ──
try:
    dt = con.execute(f"""
        SELECT date, SUM(net_amount) AS net_amount
        FROM read_parquet('{DRAGON}/*/data.parquet', union_by_name=true) WHERE date >= '2018-01-01'
        GROUP BY date
    """).fetchdf()
    dt["date"] = pd.to_datetime(dt["date"])
except Exception:
    dt = pd.DataFrame()

# ── S1 signal ──
s1 = con.execute("""
    SELECT date,
        AVG(CASE WHEN close >= prev_close * 1.095 AND prev_close IS NOT NULL
            THEN (close - open) / NULLIF(open, 0) ELSE NULL END) AS sig_prem
    FROM sd_vw GROUP BY date ORDER BY date
""").fetchdf()
s1["date"] = pd.to_datetime(s1["date"])
s1["sig_lag1"] = s1["sig_prem"].shift(1)

# ── Build composite ──
combo = market_daily.dropna(subset=["regime", "avg_tradeable"]).copy()

# Merge S1
combo = combo.merge(s1[["date", "sig_lag1"]], on="date", how="left")
combo = combo.dropna(subset=["sig_lag1"])

# Merge MF
c_mf = mf_raw[["date", "inst_flow", "net_total"]].copy()
combo = combo.merge(c_mf, on="date", how="left")
combo["inst_pos"] = combo["inst_flow"].fillna(0) > 0
combo["net_pos"] = combo["net_total"].fillna(0) > 0

# Merge DT
if len(dt) > 0:
    combo = combo.merge(dt, on="date", how="left")
    combo["dt_pos"] = combo["net_amount"].fillna(0) > 0
else:
    combo["dt_pos"] = False

# S1 quartile
combo["s1_q"] = pd.qcut(
    combo["sig_lag1"].rank(method="first"),
    5,
    labels=["Q1(neg)", "Q2", "Q3", "Q4", "Q5(pos)"],
)

print(f"  Combined: {len(combo):,} days")

strategies = {}
regime_names = ["WARMING", "COOLING", "HEAT", "ICE"]
good_regimes = ["WARMING", "COOLING"]

# A: Pure regime
for rl in regime_names:
    sub = combo[combo["regime"] == rl]
    tr = sub["avg_tradeable"]
    if len(tr) > 0:
        strategies[f"regime_{rl}"] = {
            "n": len(sub),
            "mean_daily_pct": round(tr.mean() * 100, 3),
            "sharpe": round(_sharpe(tr), 2),
        }

aei = combo[combo["regime"] != "ICE"]
strategies["all_except_ICE"] = {
    "n": len(aei),
    "mean_daily_pct": round(aei["avg_tradeable"].mean() * 100, 3),
    "sharpe": round(_sharpe(aei["avg_tradeable"]), 2),
}

# B: S1 quintile
for q in ["Q1(neg)", "Q2", "Q3", "Q4", "Q5(pos)"]:
    sub = combo[combo["s1_q"] == q]
    tr = sub["avg_tradeable"]
    if len(tr) > 0:
        strategies[f"S1_{q}"] = {
            "n": len(sub),
            "mean_daily_pct": round(tr.mean() * 100, 3),
            "sharpe": round(_sharpe(tr), 2),
        }

# C: Regime + DT
for grp in [good_regimes, ["WARMING"]]:
    lbl = "_".join(grp) if len(grp) < 3 else "good"
    cond = combo["regime"].isin(grp) & combo["dt_pos"]
    sub = combo[cond]
    if len(sub) > 0:
        strategies[f"regime_{lbl}_and_dt_pos"] = {
            "n": len(sub),
            "mean_daily_pct": round(sub["avg_tradeable"].mean() * 100, 3),
            "sharpe": round(_sharpe(sub["avg_tradeable"]), 2),
        }

# D: Regime + Inst flow
for grp in [good_regimes, ["WARMING"]]:
    lbl = "_".join(grp) if len(grp) < 3 else "good"
    cond = combo["regime"].isin(grp) & combo["inst_pos"]
    sub = combo[cond]
    if len(sub) > 0:
        strategies[f"regime_{lbl}_and_inst_pos"] = {
            "n": len(sub),
            "mean_daily_pct": round(sub["avg_tradeable"].mean() * 100, 3),
            "sharpe": round(_sharpe(sub["avg_tradeable"]), 2),
        }

# E: Regime + DT + Inst (triple)
cond = combo["regime"].isin(good_regimes) & combo["dt_pos"] & combo["inst_pos"]
sub = combo[cond]
if len(sub) > 0:
    strategies["regime_good_and_dt_and_inst"] = {
        "n": len(sub),
        "mean_daily_pct": round(sub["avg_tradeable"].mean() * 100, 3),
        "sharpe": round(_sharpe(sub["avg_tradeable"]), 2),
    }

# F: S1 Q5(pos) + Regime
for rl in regime_names:
    sub = combo[(combo["regime"] == rl) & (combo["s1_q"] == "Q5(pos)")]
    tr = sub["avg_tradeable"]
    if len(tr) > 0:
        strategies[f"S1_Q5_regime_{rl}"] = {
            "n": len(sub),
            "mean_daily_pct": round(tr.mean() * 100, 3),
            "sharpe": round(_sharpe(tr), 2),
        }

# Print sorted
for name, m in sorted(strategies.items(), key=lambda x: x[1]["sharpe"], reverse=True):
    print(
        f"  {name:40s} n={m['n']:4d} mean={m['mean_daily_pct']:+.3f}%/d Sharpe={m['sharpe']:.2f}"
    )

best = max(strategies, key=lambda k: strategies[k]["sharpe"])
print(f"\n  🏆 Best: {best} (Sharpe={strategies[best]['sharpe']:.2f})")
results["5_SignalCombinations"] = strategies
results["5_SignalCombinations"]["best"] = best

# ═══════════════════════════════════════════════════════════
# 6. DATA HEALTH + SAVE
# ═══════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\n6. SAVE\n{'=' * 60}")
_save(results)
print(f"\nDone → {OUT}")
con.close()
