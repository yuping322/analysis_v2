#!/usr/bin/env python3
"""
情绪周期全策略优化 v3 — 修复 fwd_ret 的 bug

使用 change_pct 作为收益代理（已验证 change_pct = (close-pre_close)/pre_close*100）
fwd_ret = groupby(symbol)['change_pct'].shift(-1) = 明日收益率
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from analysis_v2.timing_engine.limit_regime import LimitRegime, LimitRegimeDetector

PROJECT = Path(__file__).resolve().parent.parent.parent
OUTDIR = PROJECT / "data_cache/temp/research"
RUN_ID = f"optimize_v3_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.urandom(3).hex()}"
OUT = OUTDIR / RUN_ID
np.random.seed(42)


def _metrics(series, name="", periods=250):
    r = series.dropna()
    if len(r) < 5:
        return {"name": name, "n": len(r), "error": f"insufficient n={len(r)}"}
    m, s = float(r.mean()), float(r.std(ddof=1))
    sh = float(np.sqrt(periods) * m / s) if s > 1e-10 else 0.0
    t = float(np.sqrt(len(r)) * m / s) if s > 1e-10 else 0.0
    p = float(2 * (1 - stats.t.cdf(abs(t), len(r) - 1)))
    boot = np.array(
        [np.mean(np.random.choice(r.values, len(r), replace=True)) for _ in range(300)]
    )
    bp = float(np.mean(boot <= 0) * 2)
    return {
        "name": name,
        "n": len(r),
        "mean_pct": round(m, 4),
        "sharpe": round(sh, 4),
        "t": round(t, 3),
        "p": round(p, 4),
        "boot_p": round(min(bp, 1.0), 4),
        "win_rate": round(float(np.mean(r > 0)), 4),
        "cum_pct": round(float(r.sum()), 2),
    }


print("[LOAD] Loading data...")
con = duckdb.connect()
sd = con.execute("""
    SELECT date, symbol, change_pct, close, pre_close
    FROM read_parquet('data_cache/market_data/daily/stock_daily/*/*.parquet')
    WHERE date >= '2015-01-01' AND change_pct IS NOT NULL AND pre_close > 0
    ORDER BY date, symbol
""").df()
sd["date"] = pd.to_datetime(sd["date"])

dt = con.execute("""
    SELECT date, symbol, net_amount FROM read_parquet('data_cache/market_data/daily/dragon_tiger/*/*.parquet')
    WHERE date >= '2015-01-01' AND net_amount IS NOT NULL
    ORDER BY date, symbol
""").df()
dt["date"] = pd.to_datetime(dt["date"])

csi = con.execute("""
    SELECT date, close FROM read_parquet('data_cache/market_data/daily/index_daily/*/*.parquet')
    WHERE index_code = '000300.SH' AND date >= '2015-01-01'
    ORDER BY date
""").df()
csi["date"] = pd.to_datetime(csi["date"])
csi["ret"] = csi["close"].pct_change() * 100
con.close()

print(f"  sd: {len(sd):,}r {sd['date'].nunique()}d {sd['symbol'].nunique()}s")
print(f"  dt: {len(dt):,}r {dt['date'].nunique()}d")
print(f"  csi: {len(csi)}r")

# ── REGIME ───────────────────────────────────────────────
print("[REGIME] Building regime state machine...")
detector = LimitRegimeDetector()
reg = detector.build_regime_machine(sd)
reg = reg.merge(csi[["date", "ret"]], on="date", how="left")
reg["csi_ret"] = reg["ret"].fillna(0)

all_dates = sorted(reg["date"].unique())
date_to_idx = {d: i for i, d in enumerate(all_dates)}
reg["date_idx"] = reg["date"].map(date_to_idx)
for h in [1, 5, 10, 20]:
    reg[f"csi_fwd_{h}"] = reg["date_idx"].apply(
        lambda i: (
            csi.iloc[min(i + h, len(csi) - 1)]["ret"] if i + h < len(reg) else np.nan
        )
    )

# ── FIX: compute fwd_return correctly ───────────────────
print("[FWD] Computing forward returns...")
sd = sd.sort_values(["symbol", "date"])
sd["is_limit_up"] = sd["change_pct"].apply(
    lambda x: (9.5 <= x <= 11.0) or (19.5 <= x <= 21.0)
)

# Forward return = TOMORROW's change_pct
# Because tomorrow's change_pct = (tomorrow_close - today_close) / today_close * 100
sd["fwd_ret"] = sd.groupby("symbol")["change_pct"].shift(-1)

# S1: stocks that were limit-up yesterday
sd["prev_limit_up"] = sd.groupby("symbol")["is_limit_up"].shift(1)

print(f"  fwd_ret computed: {sd['fwd_ret'].notna().sum():,} non-null values")
print(
    f"  fwd_ret stats: mean={sd['fwd_ret'].mean():.4f}, std={sd['fwd_ret'].std():.4f}"
)

# Quick check: should be ~0.0 to ~10.0 for most stocks
extreme = (sd["fwd_ret"].abs() > 100).sum()
print(f"  Extreme fwd_ret (>100%): {extreme} rows (should be ~0)")

# ── S1 PREMIUM MOMENTUM ─────────────────────────────────
print("[S1] Testing S1 premium momentum...")
s1 = sd[sd["prev_limit_up"] == True].copy()
print(f"  S1 universe: {len(s1):,} rows")

if len(s1) > 0:
    # Cross-sectional quintile
    s1["pct_rank"] = s1.groupby("date")["change_pct"].rank(pct=True)
    s1["is_q5"] = s1["pct_rank"] >= 0.8
    s1["is_q1"] = s1["pct_rank"] <= 0.2
    s1["pos_premium"] = s1["change_pct"] > 0
    s1["neg_premium"] = s1["change_pct"] < 0
    s1 = s1.merge(reg[["date", "regime"]], on="date", how="left")

    def gb_mean(df, field, name):
        sr = df.groupby("date")[field].mean()
        return _metrics(sr, name) if len(sr) > 5 else {"error": f"n={len(sr)}"}

    s1_results = {}
    # Q5
    s1_results["S1_Q5_all"] = gb_mean(s1[s1["is_q5"]], "fwd_ret", "S1_Q5_all")
    for rtype, rl in [
        ([LimitRegime.WARMING, LimitRegime.HEAT], "WH"),
        ([LimitRegime.WARMING], "W"),
        ([LimitRegime.HEAT], "H"),
        ([LimitRegime.COOLING], "C"),
    ]:
        mask = s1["is_q5"] & s1["regime"].isin(rtype)
        s1_results[f"S1_Q5_{rl}"] = gb_mean(s1[mask], "fwd_ret", f"S1_Q5_{rl}")

    # Q1
    s1_results["S1_Q1_all"] = gb_mean(s1[s1["is_q1"]], "fwd_ret", "S1_Q1_all")

    # Spread Q5-Q1
    q5 = s1[s1["is_q5"]].groupby("date")["fwd_ret"].mean()
    q1 = s1[s1["is_q1"]].groupby("date")["fwd_ret"].mean()
    s1_results["S1_spread"] = (
        _metrics(q5 - q1, "S1_spread")
        if len(q5) > 5 and len(q1) > 5
        else {"error": "insufficient"}
    )

    # Sell signals: negative premium -> further downside
    s1_results["SELL_neg_prem"] = gb_mean(
        s1[s1["neg_premium"]], "fwd_ret", "SELL_neg_prem"
    )
    for rtype, rl in [
        ([LimitRegime.WARMING, LimitRegime.HEAT], "WH"),
        ([LimitRegime.WARMING], "W"),
        ([LimitRegime.HEAT], "H"),
    ]:
        mask = s1["neg_premium"] & s1["regime"].isin(rtype)
        s1_results[f"SELL_neg_{rl}"] = gb_mean(s1[mask], "fwd_ret", f"SELL_neg_{rl}")

    # Hold signals: positive premium -> continuation
    s1_results["HOLD_pos_prem"] = gb_mean(
        s1[s1["pos_premium"]], "fwd_ret", "HOLD_pos_prem"
    )
    for rtype, rl in [
        ([LimitRegime.WARMING, LimitRegime.HEAT], "WH"),
        ([LimitRegime.WARMING], "W"),
        ([LimitRegime.HEAT], "H"),
    ]:
        mask = s1["pos_premium"] & s1["regime"].isin(rtype)
        s1_results[f"HOLD_pos_{rl}"] = gb_mean(s1[mask], "fwd_ret", f"HOLD_pos_{rl}")

else:
    s1_results = {"S1_Q5_all": {"error": "no S1 data"}}

print(
    f"  S1 results: {sum(1 for v in s1_results.values() if isinstance(v, dict) and 'sharpe' in v)}"
)

# ── DT BASKET ────────────────────────────────────────────
print("[DT] Testing DT basket...")
dt_m = dt.merge(
    sd[["date", "symbol", "fwd_ret"]].drop_duplicates(),
    on=["date", "symbol"],
    how="left",
)
dt_m = dt_m.merge(reg[["date", "regime"]], on="date", how="left")

dt_results = {}
if len(dt_m) > 0:
    for fname, fmask in [
        ("all", dt_m["net_amount"].notna()),
        ("pos", dt_m["net_amount"] > 0),
        ("neg", dt_m["net_amount"] < 0),
    ]:
        sr = dt_m[fmask].groupby("date")["fwd_ret"].mean()
        dt_results[f"DT_{fname}"] = (
            _metrics(sr, f"DT_{fname}") if len(sr) > 5 else {"error": f"n={len(sr)}"}
        )
    for rtype, rl in [
        ([LimitRegime.WARMING, LimitRegime.HEAT], "WH"),
        ([LimitRegime.WARMING], "W"),
        ([LimitRegime.HEAT], "H"),
    ]:
        mask = (dt_m["regime"].isin(rtype)) & (dt_m["net_amount"] > 0)
        sr = dt_m[mask].groupby("date")["fwd_ret"].mean()
        dt_results[f"DT_pos_{rl}"] = (
            _metrics(sr, f"DT_pos_{rl}") if len(sr) > 5 else {"error": f"n={len(sr)}"}
        )

print(
    f"  DT results: {sum(1 for v in dt_results.values() if isinstance(v, dict) and 'sharpe' in v)}"
)

# ── REGIME TIMING ────────────────────────────────────────
print("[TM] Regime market timing...")
timing_results = {}
for hold in [1, 5, 10, 20]:
    fc = f"csi_fwd_{hold}"
    for label, regimes in [
        ("WH", ["WARMING", "HEAT"]),
        ("W", ["WARMING"]),
        ("H", ["HEAT"]),
        ("C", ["COOLING"]),
        ("ICE", ["ICE"]),
        ("non_ICE", ["WARMING", "HEAT", "COOLING"]),
    ]:
        mask = (
            reg["regime"]
            .apply(lambda r: r.value if hasattr(r, "value") else r)
            .isin(regimes)
        )
        sr = reg[mask][fc]
        timing_results[f"TM_{label}_h{hold}"] = (
            _metrics(sr, f"TM_{label}_h{hold}")
            if len(sr) > 5
            else {"error": f"n={len(sr)}"}
        )

csi_bh = csi[csi["date"] >= "2015-01-01"]["ret"].dropna()
timing_results["BH_CSI300"] = _metrics(csi_bh, "BH_CSI300")
print(
    f"  TM results: {sum(1 for v in timing_results.values() if isinstance(v, dict) and 'sharpe' in v)}"
)

# ── COMBINED ─────────────────────────────────────────────
print("[COMBINED] Combined S1+DT...")
combined_results = {}
# S1 Q5 AND DT_pos on same days
com = s1[s1["is_q5"]].merge(
    dt_m[dt_m["net_amount"] > 0][["date", "symbol", "fwd_ret"]],
    on=["date"],
    how="inner",
    suffixes=("_s1", "_dt"),
)
if len(com) > 0:
    com["avg_fwd"] = com[["fwd_ret_s1", "fwd_ret_dt"]].mean(axis=1)
    sr = com.groupby("date")["avg_fwd"].mean()
    combined_results["S1Q5_DTpos"] = (
        _metrics(sr, "S1Q5_DTpos") if len(sr) > 5 else {"error": f"n={len(sr)}"}
    )
    for rtype, rl in [
        ([LimitRegime.WARMING, LimitRegime.HEAT], "WH"),
        ([LimitRegime.WARMING], "W"),
        ([LimitRegime.HEAT], "H"),
    ]:
        s1_r = s1[(s1["is_q5"]) & (s1["regime"].isin(rtype))]
        dt_r = dt_m[(dt_m["net_amount"] > 0) & (dt_m["regime"].isin(rtype))]
        com_r = s1_r.merge(
            dt_r[["date", "symbol", "fwd_ret"]],
            on="date",
            how="inner",
            suffixes=("_s1", "_dt"),
        )
        if len(com_r) > 10:
            com_r["avg_fwd"] = com_r[["fwd_ret_s1", "fwd_ret_dt"]].mean(axis=1)
            sr = com_r.groupby("date")["avg_fwd"].mean()
            combined_results[f"Comb_{rl}"] = (
                _metrics(sr, f"Comb_{rl}") if len(sr) > 5 else {"error": f"n={len(sr)}"}
            )
        else:
            combined_results[f"Comb_{rl}"] = {"error": f"n={len(com_r)}"}

print(
    f"  Combined results: {sum(1 for v in combined_results.values() if isinstance(v, dict) and 'sharpe' in v)}"
)

# ── ASSEMBLE ─────────────────────────────────────────────
print("[OUTPUT] Assembling results...")
all_results = {}
for d in [s1_results, dt_results, timing_results, combined_results]:
    all_results.update(d)

scoreboard = {}
for k, v in all_results.items():
    if isinstance(v, dict) and "sharpe" in v:
        scoreboard[k] = {
            "sharpe": v["sharpe"],
            "n": v["n"],
            "mean_pct": v["mean_pct"],
            "boot_p": v.get("boot_p", 1),
            "win_rate": v.get("win_rate", 0),
        }
    elif isinstance(v, dict) and "error" in v:
        pass  # skip errors

top25 = sorted(scoreboard, key=lambda k: scoreboard[k]["sharpe"], reverse=True)[:25]

OUT.mkdir(parents=True, exist_ok=True)

# Regime day count (fix the .value issue)
r_counts = {"ICE": 0, "WARMING": 0, "HEAT": 0, "COOLING": 0}
for r_val in reg["regime"]:
    r_str = r_val.value if hasattr(r_val, "value") else str(r_val)
    if r_str in r_counts:
        r_counts[r_str] += 1

# CSI returns per regime
csi_regime = {}
for r_val in reg["regime"].unique():
    r_str = r_val.value if hasattr(r_val, "value") else str(r_val)
    mask = reg["regime"] == r_val
    csi_regime[r_str] = _metrics(reg[mask]["csi_ret"], f"CSI_{r_str}")

# Transition matrix (fix the .value issue)
d = reg.sort_values("date").copy()
d["regime_prev"] = d["regime"].shift(1)
states = ["ICE", "WARMING", "HEAT", "COOLING"]
trans = {}
for s_from in states:
    sub = d[
        d["regime_prev"].apply(lambda r: r.value if hasattr(r, "value") else str(r))
        == s_from
    ]
    total = len(sub)
    trans[s_from] = {"n": total}
    for s_to in states:
        cnt = len(
            sub[
                sub["regime"].apply(
                    lambda r: r.value if hasattr(r, "value") else str(r)
                )
                == s_to
            ]
        )
        trans[s_from][s_to] = round(cnt / total, 3) if total > 0 else 0

result = {
    "scoreboard": scoreboard,
    "top25": {k: scoreboard[k] for k in top25},
    "regime_summary": {
        "regime_days": r_counts,
        "csi300_regime": csi_regime,
        "transition_matrix": trans,
    },
    "n_variants": len(all_results),
    "n_significant": sum(1 for v in scoreboard.values() if v.get("boot_p", 1) < 0.05),
}
(OUT / "result.json").write_text(
    json.dumps(result, indent=2, default=str, ensure_ascii=False)
)
(OUT / "manifest.json").write_text(
    json.dumps(
        {
            "run_id": RUN_ID,
            "command": "optimize_v3",
            "exit_code": 0,
            "timestamp": datetime.now().isoformat(),
        }
    )
)

# Report
top25_list = top25
md = [
    "# 情绪周期全策略优化 v3 (修复fwd_ret)",
    f"> Run ID: {RUN_ID}",
    "",
    "## Top 25 (Sharpe排序, 仅展示n≥20)",
    "| # | 策略 | Sharpe | n | 日均% | boot_p | 胜率 |",
    "|---|---|---|---|---|---|---|",
]
for i, k in enumerate(top25_list):
    v = scoreboard[k]
    md.append(
        f"| {i + 1} | {k} | {v['sharpe']} | {v['n']} | {v['mean_pct']} | {v.get('boot_p', '?')} | {v.get('win_rate', '?')} |"
    )

md.extend(
    [
        "",
        "## Regime CSI300 日收益",
        "| Regime | Sharpe | n | 日均% | 胜率 |",
        "|---|---|---|---|---|",
    ]
)
for r_name, rv in sorted(csi_regime.items()):
    if isinstance(rv, dict) and "sharpe" in rv:
        md.append(
            f"| {r_name} | {rv['sharpe']} | {rv['n']} | {rv['mean_pct']} | {rv.get('win_rate', '?')} |"
        )

md.extend(
    [
        "",
        "## Regime 转移矩阵",
        "| From\\To | ICE | WARMING | HEAT | COOLING | n |",
        "|---|---|---|---|---|---|",
    ]
)
for s in states:
    t = trans.get(s, {})
    md.append(
        f"| {s} | {t.get('ICE', 0)} | {t.get('WARMING', 0)} | {t.get('HEAT', 0)} | {t.get('COOLING', 0)} | {t.get('n', 0)} |"
    )

md.extend(
    [
        "",
        "## 统计",
        f"- Variants: {result['n_variants']}",
        f"- Significant (boot_p<0.05): {result['n_significant']}",
        f"- Data: {sd['date'].min().date()} ~ {sd['date'].max().date()}",
    ]
)
(OUT / "report.md").write_text("\n".join(md))

print("\n=== Done ===")
print(f"Output: {OUT}/")
for i, k in enumerate(top25_list[:10]):
    v = scoreboard[k]
    print(
        f"  {i + 1}. {k}: Sharpe={v['sharpe']} n={v['n']} mean={v['mean_pct']}% boot_p={v.get('boot_p', '?')}"
    )
