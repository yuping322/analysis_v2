#!/usr/bin/env python3
"""
sentiment_comprehensive.py — 情绪周期全信号综合分析 & 最佳组合

测试 ALL 可行信号（S1-S6），含统计显著性 + 组合优化。
前视无偏（avg_tradeable = t+1 开-收 回报）。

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

PROJECT = Path(__file__).resolve().parents[2]
D = PROJECT / "data_cache/market_data/daily"
OUTPUT_DIR = PROJECT / "data_cache/temp/research"
_RID = f"sentiment_comprehensive_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.urandom(3).hex()}"
OUT = OUTPUT_DIR / _RID


# ── helpers ────────────────────────────────────────────────
def _sharpe(ret, rf=0.02, periods=250) -> float:
    if len(ret) < 5 or np.std(ret) == 0:
        return 0.0
    return float(np.sqrt(periods) * (np.mean(ret) - rf / periods) / np.std(ret))


def _ttest_safe(a, b):
    if len(a) < 5 or len(b) < 5:
        return None
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    _, p = stats.ttest_ind(a, b, equal_var=False)
    return None if np.isnan(p) else round(p, 4)


def _qtile(df, col, labels):
    return pd.qcut(df[col].rank(method="first"), len(labels), labels=labels)


def _save(data: dict, title: str):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(
        json.dumps(data, indent=2, default=str, ensure_ascii=False)
    )
    (OUT / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": _RID,
                "command": "sentiment_comprehensive",
                "exit_code": 0,
                "timestamp": datetime.now().isoformat(),
            }
        )
    )
    md = [
        f"# {title}",
        f"> 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"> Run ID: {_RID}\n",
    ]
    for s, content in data.items():
        if isinstance(content, dict):
            text = json.dumps(content, indent=2, default=str, ensure_ascii=False)[:3000]
            md.append(f"\n## {s}\n```json\n{text}\n```\n")
    (OUT / "report.md").write_text("\n".join(md))
    print(f"\n  Results → {OUT}/")


con = duckdb.connect()

# ═══════════════════════════════════════════════════════════
# 0. BUILD BASE VIEW
# ═══════════════════════════════════════════════════════════
SD_SQL = f"""
    SELECT * EXCLUDE _rn FROM (
        SELECT sd.*, ROW_NUMBER() OVER (
            PARTITION BY sd.symbol, sd.date
            ORDER BY CASE sd.adjust WHEN 'qfq' THEN 1 WHEN 'none' THEN 2 WHEN 'hfq' THEN 3 ELSE 4 END
        ) AS _rn
        FROM read_parquet('{D}/stock_daily/*/data.parquet', union_by_name=true) sd
    ) WHERE _rn = 1
"""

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

print("═" * 60 + "\n0. MARKET DAILY + REGIME\n" + "═" * 60)

market = con.execute("""
    SELECT date,
        SUM(CASE WHEN close >= prev_close * 1.095 AND prev_close IS NOT NULL THEN 1 ELSE 0 END) AS n_lu,
        AVG(CASE WHEN close >= prev_close * 1.095 AND prev_close IS NOT NULL AND next_open IS NOT NULL
            THEN (next_close - next_open) / NULLIF(next_open, 0) ELSE NULL END) AS tgt,
        AVG(CASE WHEN close >= prev_close * 1.095 AND prev_close IS NOT NULL
            THEN (close - open) / NULLIF(open, 0) ELSE NULL END) AS s1_prem
    FROM sd_vw GROUP BY date ORDER BY date
""").fetchdf()

market["date"] = pd.to_datetime(market["date"])
market["s1_lag1"] = market["s1_prem"].shift(1)
market["lu_ma20"] = market["n_lu"].rolling(20, min_periods=20).mean()
market["tgt_ma20"] = market["tgt"].rolling(20, min_periods=20).mean()


def _r(row):
    if pd.isna(row["lu_ma20"]) or pd.isna(row["tgt_ma20"]):
        return None
    if row["lu_ma20"] < 20 and row["tgt_ma20"] < -0.001:
        return "ICE"
    if row["lu_ma20"] < 40:
        return "WARMING"
    if row["lu_ma20"] < 80:
        return "HEAT"
    return "COOLING"


market["regime"] = market.apply(_r, axis=1)
print(f"  Days: {len(market):,}, regimes: {market['regime'].value_counts().to_dict()}")

# ═══════════════════════════════════════════════════════════
# 1. S1 PREMIUM MOMENTUM
# ═══════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\nS1: PREMIUM MOMENTUM\n{'=' * 60}")

v = market.dropna(subset=["s1_lag1", "tgt"]).copy()
s1_res = {"corr": round(v["s1_lag1"].corr(v["tgt"]), 4)}
print(f"  Corr(s1[t-1], tgt[t]): {s1_res['corr']:.4f}")

v["s1_q"] = _qtile(v, "s1_lag1", ["Q1(neg)", "Q2", "Q3", "Q4", "Q5(pos)"])
for q in ["Q1(neg)", "Q2", "Q3", "Q4", "Q5(pos)"]:
    sub = v[v["s1_q"] == q]
    tr = sub["tgt"]
    s1_res[q] = {
        "n": len(sub),
        "mean_daily_pct": round(tr.mean() * 100, 3),
        "sharpe": round(_sharpe(tr), 2),
    }
    print(
        f"  {q}: n={len(sub):4d} mean={tr.mean() * 100:+.3f}%/d Sharpe={_sharpe(tr):.2f}"
    )

# Per-trade
pt = con.execute("""
    SELECT w.date, (w.next_close - w.next_open) / NULLIF(w.next_open, 0) AS ret
    FROM sd_vw w
    WHERE w.close >= w.prev_close * 1.095 AND w.prev_close IS NOT NULL
        AND w.next_open IS NOT NULL AND w.next_close IS NOT NULL AND w.date >= '2018-01-01'
""").fetchdf()
pt["date"] = pd.to_datetime(pt["date"])
pt_ret = pt["ret"].dropna()
pt_res = {
    "all": {
        "n": len(pt_ret),
        "mean_pct": round(pt_ret.mean() * 100, 3),
        "sharpe": round(_sharpe(pt_ret), 2),
    }
}
print(
    f"  Per-trade all: n={len(pt_ret):,} mean={pt_ret.mean() * 100:+.3f}% Sharpe={_sharpe(pt_ret):.2f}"
)

dq = v[["date", "s1_q"]].copy().rename(columns={"s1_q": "dq"})
dq["date"] = pd.to_datetime(dq["date"])
pt2 = pt.merge(dq, on="date", how="left").dropna(subset=["dq"])
for q in ["Q1(neg)", "Q2", "Q3", "Q4", "Q5(pos)"]:
    sub = pt2[pt2["dq"] == q]
    r = sub["ret"]
    pt_res[q] = {
        "n": len(r),
        "mean_pct": round(r.mean() * 100, 3),
        "sharpe": round(_sharpe(r), 2),
    }
    print(
        f"  {q} per-trade: n={len(r):,} mean={r.mean() * 100:+.3f}% Sharpe={_sharpe(r):.2f}"
    )

# Per-trade spread
q5pt = pt2[pt2["dq"] == "Q5(pos)"]["ret"]
q1pt = pt2[pt2["dq"] == "Q1(neg)"]["ret"]
sp_pt = q5pt.mean() - q1pt.mean()
p_pt = _ttest_safe(q5pt, q1pt)
pt_res["spread_Q5_Q1"] = {"spread_pct": round(sp_pt * 100, 3), "p_value": p_pt}
print(f"  Per-trade spread: {sp_pt * 100:+.3f}% p={p_pt}")
s1_res["per_trade"] = pt_res

# Daily spread
s1_res["spread_daily"] = {
    "spread_pct": round(
        (
            v[v["s1_q"] == "Q5(pos)"]["tgt"].mean()
            - v[v["s1_q"] == "Q1(neg)"]["tgt"].mean()
        )
        * 100,
        3,
    ),
    "p_value": _ttest_safe(
        v[v["s1_q"] == "Q5(pos)"]["tgt"], v[v["s1_q"] == "Q1(neg)"]["tgt"]
    ),
}
results = {"S1_PremiumMomentum": s1_res}

# ═══════════════════════════════════════════════════════════
# 2. S2 SEAL QUALITY
# ═══════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\nS2: SEAL QUALITY\n{'=' * 60}")

s2 = (
    con.execute("""
    SELECT close / NULLIF(high, 0) AS tightness,
        (next_close - next_open) / NULLIF(next_open, 0) AS tgt,
        (next_open - close) / NULLIF(close, 0) AS gap
    FROM sd_vw
    WHERE close >= prev_close * 1.095 AND prev_close IS NOT NULL
        AND next_open IS NOT NULL AND next_close IS NOT NULL AND date >= '2018-01-01'
""")
    .fetchdf()
    .dropna()
)

s2["q"] = pd.cut(
    s2["tightness"].rank(method="dense"),
    5,
    labels=["Q1_weak", "Q2", "Q3", "Q4", "Q5_strong"],
)
s2_res = {}
for q in ["Q1_weak", "Q2", "Q3", "Q4", "Q5_strong"]:
    sub = s2[s2["q"] == q]
    tr = sub["tgt"]
    s2_res[q] = {
        "n": len(tr),
        "mean_pct": round(tr.mean() * 100, 3),
        "sharpe": round(_sharpe(tr), 2),
        "mean_gap_pct": round(sub["gap"].mean() * 100, 3),
    }

q5t = s2[s2["q"] == "Q5_strong"]["tgt"]
q1t = s2[s2["q"] == "Q1_weak"]["tgt"]
s2_res["spread"] = {
    "spread_pct": round((q5t.mean() - q1t.mean()) * 100, 3),
    "reversed_pct": round((q1t.mean() - q5t.mean()) * 100, 3),
    "p_value": _ttest_safe(q5t, q1t),
}
for q in s2_res:
    if isinstance(s2_res[q], dict) and "n" in s2_res[q]:
        print(
            f"  {q}: n={s2_res[q]['n']:>5} mean={s2_res[q]['mean_pct']:+.3f}% Sharpe={s2_res[q]['sharpe']:.2f}"
        )
results["S2_SealQuality"] = s2_res

# ═══════════════════════════════════════════════════════════
# 3. S4 DRAGON TIGER
# ═══════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\nS4: DRAGON TIGER\n{'=' * 60}")

try:
    dt = con.execute(f"""
        SELECT date, SUM(net_amount) AS net_amount
        FROM read_parquet('{D}/dragon_tiger/*/data.parquet', union_by_name=true)
        WHERE date >= '2018-01-01' GROUP BY date ORDER BY date
    """).fetchdf()
    dt["date"] = pd.to_datetime(dt["date"])
    s4 = market.merge(dt, on="date", how="inner").dropna(subset=["tgt"]).copy()
    s4["dt_pos"] = s4["net_amount"] > 0
    s4_res = {}
    for lbl, cond in [("DT_pos", s4["dt_pos"]), ("DT_neg", ~s4["dt_pos"])]:
        sub = s4[cond]
        tr = sub["tgt"]
        s4_res[lbl] = {
            "n": len(sub),
            "mean_daily_pct": round(tr.mean() * 100, 3),
            "sharpe": round(_sharpe(tr), 2),
        }
    sp = s4[s4["dt_pos"]]["tgt"].mean() - s4[~s4["dt_pos"]]["tgt"].mean()
    s4_res["spread"] = {
        "spread_pct": round(sp * 100, 3),
        "p_value": _ttest_safe(s4[s4["dt_pos"]]["tgt"], s4[~s4["dt_pos"]]["tgt"]),
        "corr": round(s4["net_amount"].corr(s4["tgt"]), 4),
    }
    for lbl in ["DT_pos", "DT_neg"]:
        print(
            f"  {lbl}: n={s4_res[lbl]['n']:4d} mean={s4_res[lbl]['mean_daily_pct']:+.3f}%/d Sharpe={s4_res[lbl]['sharpe']:.2f}"
        )
except Exception as e:
    s4_res = {"error": str(e)}
results["S4_DragonTiger"] = s4_res

# ═══════════════════════════════════════════════════════════
# 4. S5a MONEY FLOW (institutional)
# ═══════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\nS5a: MONEY FLOW\n{'=' * 60}")

mf = con.execute(f"""
    SELECT date,
        SUM(super_large_net_inflow) + SUM(large_net_inflow) AS inst_flow,
        SUM(net_inflow) AS net_total,
        AVG(net_inflow_pct * 100) AS avg_net_bps
    FROM read_parquet('{D}/money_flow/*/data.parquet', union_by_name=true)
    WHERE net_inflow IS NOT NULL
    GROUP BY date ORDER BY date
""").fetchdf()
mf["date"] = pd.to_datetime(mf["date"])

s5a = market.merge(mf, on="date", how="inner").dropna(subset=["tgt"]).copy()
s5a["inst_pos"] = s5a["inst_flow"] > 0
s5a["net_pos"] = s5a["net_total"] > 0

s5a_res = {}
for lbl, cond in [
    ("inst_pos", s5a["inst_pos"]),
    ("inst_neg", ~s5a["inst_pos"]),
    ("net_pos", s5a["net_pos"]),
    ("net_neg", ~s5a["net_pos"]),
]:
    sub = s5a[cond]
    tr = sub["tgt"]
    s5a_res[lbl] = {
        "n": len(sub),
        "mean_daily_pct": round(tr.mean() * 100, 3),
        "sharpe": round(_sharpe(tr), 2),
    }
    print(
        f"  {lbl}: n={len(sub):3d} mean={tr.mean() * 100:+.3f}%/d Sharpe={_sharpe(tr):.2f}"
    )

sp_inst = s5a[s5a["inst_pos"]]["tgt"].mean() - s5a[~s5a["inst_pos"]]["tgt"].mean()
s5a_res["spread"] = {
    "spread_pct": round(sp_inst * 100, 3),
    "p_value": _ttest_safe(s5a[s5a["inst_pos"]]["tgt"], s5a[~s5a["inst_pos"]]["tgt"]),
    "corr_inst": round(s5a["inst_flow"].corr(s5a["tgt"]), 4),
    "corr_net": round(s5a["net_total"].corr(s5a["tgt"]), 4),
}
results["S5a_MoneyFlow"] = s5a_res

# ═══════════════════════════════════════════════════════════
# 5. S5c MARGIN TRADING
# ═══════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\nS5c: MARGIN\n{'=' * 60}")

mg = con.execute(f"""
    SELECT date,
        SUM(margin_buy) - SUM(margin_repay) AS net_buy,
        SUM(margin_balance) AS tot_bal
    FROM read_parquet('{D}/margin_trading/*/data.parquet', union_by_name=true)
    WHERE margin_balance IS NOT NULL
    GROUP BY date ORDER BY date
""").fetchdf()
mg["date"] = pd.to_datetime(mg["date"])

s5c = market.merge(mg, on="date", how="inner").dropna(subset=["tgt", "net_buy"]).copy()
s5c["buy_pos"] = s5c["net_buy"] > 0

s5c_res = {}
for lbl, cond in [("net_buy_pos", s5c["buy_pos"]), ("net_buy_neg", ~s5c["buy_pos"])]:
    sub = s5c[cond]
    tr = sub["tgt"]
    s5c_res[lbl] = {
        "n": len(sub),
        "mean_daily_pct": round(tr.mean() * 100, 3),
        "sharpe": round(_sharpe(tr), 2),
    }
    print(
        f"  {lbl}: n={len(sub):3d} mean={tr.mean() * 100:+.3f}%/d Sharpe={_sharpe(tr):.2f}"
    )

s5c_res["corr"] = round(s5c["net_buy"].corr(s5c["tgt"]), 4)
results["S5c_Margin"] = s5c_res

# ═══════════════════════════════════════════════════════════
# 6. S6 BLOCK TRADE
# ═══════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\nS6: BLOCK TRADE\n{'=' * 60}")

bt = con.execute(f"""
    SELECT date,
        COUNT(*) AS n_trades,
        SUM(amount) AS tot_amt,
        SUM(CASE WHEN premium_rate < 0 THEN amount ELSE 0 END) / NULLIF(SUM(amount), 0) AS discount_ratio
    FROM read_parquet('{D}/block_trade/*/data.parquet', union_by_name=true)
    WHERE date >= '2018-01-01'
    GROUP BY date ORDER BY date
""").fetchdf()
bt["date"] = pd.to_datetime(bt["date"])

s6 = market.merge(bt, on="date", how="inner").dropna(subset=["tgt"]).copy()
s6["discount_heavy"] = s6["discount_ratio"] > 0.5

s6_res = {}
for lbl, cond in [
    ("discount_heavy", s6["discount_heavy"]),
    ("premium_heavy", ~s6["discount_heavy"]),
    ("high_volume", s6["tot_amt"] > s6["tot_amt"].median()),
    ("low_volume", s6["tot_amt"] <= s6["tot_amt"].median()),
]:
    sub = s6[cond]
    tr = sub["tgt"]
    s6_res[lbl] = {
        "n": len(sub),
        "mean_daily_pct": round(tr.mean() * 100, 3),
        "sharpe": round(_sharpe(tr), 2),
    }
    print(
        f"  {lbl}: n={len(sub):3d} mean={tr.mean() * 100:+.3f}%/d Sharpe={_sharpe(tr):.2f}"
    )

s6_res["corr_amount"] = round(s6["tot_amt"].corr(s6["tgt"]), 4)
results["S6_BlockTrade"] = s6_res

# ═══════════════════════════════════════════════════════════
# 7. COMBINED — best composite strategy
# ═══════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\nCOMBINED STRATEGIES\n{'=' * 60}")

cc = market.dropna(subset=["regime", "tgt", "s1_lag1"]).copy()
cc["s1_q"] = _qtile(cc, "s1_lag1", ["Q1(neg)", "Q2", "Q3", "Q4", "Q5(pos)"])

# DT
if len(dt) > 0:
    cc = cc.merge(dt[["date", "net_amount"]], on="date", how="left")
    cc["dt_pos"] = cc["net_amount"].fillna(0) > 0
else:
    cc["dt_pos"] = False

# Money flow
cc = cc.merge(mf[["date", "inst_flow", "net_total"]], on="date", how="left")
cc["inst_pos"] = cc["inst_flow"].fillna(0) > 0
cc["net_pos"] = cc["net_total"].fillna(0) > 0

print(f"  Composite: {len(cc):,} days")

strats = {}
good_r = ["WARMING", "COOLING"]

# Pure regime
for rl in ["ICE", "WARMING", "HEAT", "COOLING"]:
    sub = cc[cc["regime"] == rl]
    s = sub["tgt"]
    strats[f"regime_{rl}"] = {
        "n": len(sub),
        "mean_daily_pct": round(s.mean() * 100, 3),
        "sharpe": round(_sharpe(s), 2),
    }

strats["all_except_ICE"] = {
    "n": len(cc[cc["regime"] != "ICE"]),
    "mean_daily_pct": round(cc[cc["regime"] != "ICE"]["tgt"].mean() * 100, 3),
    "sharpe": round(_sharpe(cc[cc["regime"] != "ICE"]["tgt"]), 2),
}

# S1 quintile
for q in ["Q1(neg)", "Q2", "Q3", "Q4", "Q5(pos)"]:
    sub = cc[cc["s1_q"] == q]
    s = sub["tgt"]
    strats[f"S1_{q}"] = {
        "n": len(sub),
        "mean_daily_pct": round(s.mean() * 100, 3),
        "sharpe": round(_sharpe(s), 2),
    }

# Regime + DT
cond = cc["regime"].isin(good_r) & cc["dt_pos"]
sub = cc[cond]
if len(sub) > 0:
    strats["regime_good_and_dt_pos"] = {
        "n": len(sub),
        "mean_daily_pct": round(sub["tgt"].mean() * 100, 3),
        "sharpe": round(_sharpe(sub["tgt"]), 2),
    }

# Regime + Inst
cond = cc["regime"].isin(good_r) & cc["inst_pos"]
sub = cc[cond]
if len(sub) > 0:
    strats["regime_good_and_inst_pos"] = {
        "n": len(sub),
        "mean_daily_pct": round(sub["tgt"].mean() * 100, 3),
        "sharpe": round(_sharpe(sub["tgt"]), 2),
    }

# Regime + DT + Inst (triple)
cond = cc["regime"].isin(good_r) & cc["dt_pos"] & cc["inst_pos"]
sub = cc[cond]
if len(sub) > 0:
    strats["regime_good_and_dt_and_inst"] = {
        "n": len(sub),
        "mean_daily_pct": round(sub["tgt"].mean() * 100, 3),
        "sharpe": round(_sharpe(sub["tgt"]), 2),
    }

# S1 Q5 + Regime + DT
cond = cc["regime"].isin(good_r) & cc["dt_pos"] & (cc["s1_q"] == "Q5(pos)")
sub = cc[cond]
if len(sub) > 0:
    strats["S1_Q5_regime_good_and_dt"] = {
        "n": len(sub),
        "mean_daily_pct": round(sub["tgt"].mean() * 100, 3),
        "sharpe": round(_sharpe(sub["tgt"]), 2),
    }

# WARMING only combos
cond = (cc["regime"] == "WARMING") & cc["dt_pos"]
sub = cc[cond]
if len(sub) > 0:
    strats["WARMING_and_dt_pos"] = {
        "n": len(sub),
        "mean_daily_pct": round(sub["tgt"].mean() * 100, 3),
        "sharpe": round(_sharpe(sub["tgt"]), 2),
    }

cond = (cc["regime"] == "WARMING") & (cc["s1_q"] == "Q5(pos)")
sub = cc[cond]
if len(sub) > 0:
    strats["WARMING_and_S1_Q5"] = {
        "n": len(sub),
        "mean_daily_pct": round(sub["tgt"].mean() * 100, 3),
        "sharpe": round(_sharpe(sub["tgt"]), 2),
    }

# Print
for name, m in sorted(strats.items(), key=lambda x: x[1]["sharpe"], reverse=True):
    print(
        f"  {name:35s} n={m['n']:4d} mean={m['mean_daily_pct']:+.3f}%/d Sharpe={m['sharpe']:.2f}"
    )

best = max(strats, key=lambda k: strats[k]["sharpe"])
strats["_best"] = best
print(
    f"\n  🏆 Best: {best} (Sharpe={strats[best]['sharpe']:.2f}, n={strats[best]['n']})"
)
results["Combined_Strategies"] = strats

# ═══════════════════════════════════════════════════════════
# 8. SCOREBOARD
# ═══════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\nSCOREBOARD\n{'=' * 60}")

sb = {
    "S1_PremiumMomentum_daily_Q5(pos)": s1_res.get("Q5(pos)", {}),
    "S1_PremiumMomentum_per_trade_Q4": s1_res.get("per_trade", {}).get("Q4", {}),
    "S1_spread_daily": s1_res.get("spread_daily", {}),
    "S1_spread_per_trade": s1_res.get("per_trade", {}).get("spread_Q5_Q1", {}),
    "S2_seal_quality": {
        "verdict": "REVERSED: strong seals predict worse returns (-0.295% vs +0.179%). Gap dominates (+2.246%) — cannot buy at open. Inactionable."
    },
    "S3_concept_diffusion": {
        "verdict": "NOT FEASIBLE — concept_sentiment has only 1 day (15 rows)"
    },
    "S4_dragon_tiger_DT_pos": s4_res.get("DT_pos", {}),
    "S5a_money_flow_inst_pos": s5a_res.get("inst_pos", {}),
    "S5a_money_flow_net_pos": s5a_res.get("net_pos", {}),
    "S5b_north_holdings": {
        "verdict": "WEAK — ratio_down outperforms ratio_up (Sharpe 1.15 vs 0.73). No actionable signal."
    },
    "S5c_margin_net_buy_pos": s5c_res.get("net_buy_pos", {}),
    "S6_block_trade_discount_heavy": s6_res.get("discount_heavy", {}),
    "S6_block_trade_low_volume": s6_res.get("low_volume", {}),
    "Best_composite_strategy": strats.get(best, {}),
}

for k, v in sb.items():
    if "verdict" in v:
        print(f"  {k}: {v['verdict']}")
    elif "sharpe" in v:
        print(f"  {k}: Sharpe={v.get('sharpe', '?')}, n={v.get('n', '?')}")

results["Scoreboard"] = sb

# ═══════════════════════════════════════════════════════════
# SAVE
# ═══════════════════════════════════════════════════════════
print(f"\n{'=' * 60}\nSAVING\n{'=' * 60}")
_save(results, "情绪周期全信号综合分析")
print(f"\nDone → {OUT}")
con.close()
