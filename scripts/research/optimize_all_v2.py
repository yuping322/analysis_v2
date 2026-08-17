#!/usr/bin/env python3
"""
情绪周期全策略优化 v2 — 高效版，用向量化代替循环。

测试 ALL 可验证策略方向:
  A. S1 溢价率动量截面 (多持有期, multi-regime)
  B. Regime 市场择时 (CSI300)
  C. DT 篮子 (龙虎榜)
  D. S1 卖出信号 (溢价转负)
  E. Regime-conditional S1 + DT 组合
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
DATA = PROJECT / "data_cache/market_data/daily"
OUTDIR = PROJECT / "data_cache/temp/research"
RUN_ID = (
    f"optimize_all_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.urandom(3).hex()}"
)
OUT = OUTDIR / RUN_ID
np.random.seed(42)


# ── HELPERS ──────────────────────────────────────────────
def _sharpe(ret, periods=250):
    r = ret.dropna()
    if len(r) < 5 or r.std() < 1e-10:
        return 0.0
    return float(np.sqrt(periods) * r.mean() / r.std())


def _metrics(series, name="", periods=250):
    r = series.dropna()
    if len(r) < 5:
        return {"name": name, "n": len(r), "error": "insufficient"}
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
        "std_pct": round(s, 4),
        "sharpe": round(sh, 4),
        "t": round(t, 3),
        "p": round(p, 4),
        "boot_p": round(min(bp, 1.0), 4),
        "win_rate": round(float(np.mean(r > 0)), 4),
        "cum_pct": round(float(r.sum()), 2),
    }


# ── LOAD ─────────────────────────────────────────────────
print("[1] Loading data...")
con = duckdb.connect()
sd = con.execute("""
    SELECT date, symbol, change_pct, open, close, pre_close, volume, amount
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

# CSI300 from index_daily
csi = con.execute("""
    SELECT date, close FROM read_parquet('data_cache/market_data/daily/index_daily/*/*.parquet')
    WHERE index_code = '000300.SH' AND date >= '2015-01-01'
    ORDER BY date
""").df()
csi["date"] = pd.to_datetime(csi["date"])
csi["ret"] = csi["close"].pct_change() * 100
con.close()

print(
    f"  sd: {len(sd):,} rows, {sd['date'].nunique()}d, {sd['symbol'].nunique()} stocks"
)
print(f"  dt: {len(dt):,} rows, {dt['date'].nunique()}d")
print(f"  csi: {len(csi)} rows")

# ── REGIME ───────────────────────────────────────────────
print("[2] Regime state machine...")
detector = LimitRegimeDetector()
reg = detector.build_regime_machine(sd)
reg = reg.merge(csi[["date", "ret"]], on="date", how="left")
reg["csi_ret"] = reg["ret"].fillna(0)

# Build future CSI returns for hold-period
all_dates = sorted(reg["date"].unique())
date_to_idx = {d: i for i, d in enumerate(all_dates)}
reg["date_idx"] = reg["date"].map(date_to_idx)
for h in [1, 5, 10, 20]:
    reg[f"csi_fwd_{h}"] = reg["date_idx"].apply(
        lambda i: reg.iloc[i + h]["csi_ret"] if i + h < len(reg) else np.nan
    )

# Build next-day close for S1/DT tests
sd_sorted = sd.sort_values(["symbol", "date"]).copy()
future = sd_sorted[["symbol", "date", "close", "change_pct"]].copy()
future.columns = ["symbol", "date", "future_close", "future_change_pct"]
future["date"] = future.groupby("symbol")["date"].shift(-1)
sd_sorted = sd_sorted.merge(future, on=["symbol", "date"], how="left")

# Mark limit-up
sd_sorted["is_limit_up"] = sd_sorted["change_pct"].apply(
    lambda x: (9.5 <= x <= 11.0) or (19.5 <= x <= 21.0)
)

# Future return
sd_sorted["fwd_ret"] = (
    (sd_sorted["future_close"] - sd_sorted["close"]) / sd_sorted["close"] * 100
)

# S1: stocks that were limit-up yesterday
sd_sorted["prev_limit_up"] = sd_sorted.groupby("symbol")["is_limit_up"].shift(1)

print(f"  Stock daily with fwd returns: {len(sd_sorted):,} rows")

# ── S1 PREMIUM MOMENTUM (vectorized) ─────────────────────
print("[3] S1 Premium Momentum (vectorized)...")
s1 = sd_sorted[sd_sorted["prev_limit_up"] == True].copy()
if len(s1) > 0:
    s1["premium_pct_rank"] = s1.groupby("date")["change_pct"].rank(pct=True)
    s1["is_q5"] = s1["premium_pct_rank"] >= 0.8  # top quintile
    s1["is_q1"] = s1["premium_pct_rank"] <= 0.2  # bottom quintile
    # Positive premium (hold winners)
    s1["pos_premium"] = s1["change_pct"] > 0
    # Negative premium (sell signal)
    s1["neg_premium"] = s1["change_pct"] < 0

    # Merge regime
    s1 = s1.merge(reg[["date", "regime"]], on="date", how="left")

    def s1_daily_avg_ret(field, date_col="date"):
        """Average future return of selected stocks per day."""
        return s1[s1[field]].groupby(date_col)["fwd_ret"].mean()

    s1_results = {}
    # S1 Q5 (all)
    for h, _h_col in [("1d", "fwd_ret")]:
        sr = s1[s1["is_q5"]].groupby("date")["fwd_ret"].mean()
        s1_results["S1_Q5_all_day"] = _metrics(sr, "S1_Q5_all_day")

    # S1 Q5 per regime
    for regime_type, regime_label in [
        ([LimitRegime.WARMING, LimitRegime.HEAT], "WH"),
        ([LimitRegime.WARMING], "W"),
        ([LimitRegime.HEAT], "H"),
        ([LimitRegime.COOLING], "C"),
    ]:
        mask = s1["regime"].isin(regime_type) & s1["is_q5"]
        sr = s1[mask].groupby("date")["fwd_ret"].mean()
        s1_results[f"S1_Q5_{regime_label}"] = _metrics(sr, f"S1_Q5_{regime_label}")

    # S1 Q1 (worst performers)
    sr = s1[s1["is_q1"]].groupby("date")["fwd_ret"].mean()
    s1_results["S1_Q1_all"] = _metrics(sr, "S1_Q1_all")

    # S1 spread Q5-Q1
    q5 = s1[s1["is_q5"]].groupby("date")["fwd_ret"].mean()
    q1 = s1[s1["is_q1"]].groupby("date")["fwd_ret"].mean()
    spread = (q5 - q1).dropna()
    s1_results["S1_spread_Q5_Q1"] = _metrics(spread, "S1_spread_Q5_Q1")
else:
    s1_results = {"S1_Q5_all_day": {"error": "no S1 data"}}

print(
    f"  S1: {sum(1 for v in s1_results.values() if isinstance(v, dict) and 'sharpe' in v)} variants"
)

# ── DT BASKET (vectorized) ──────────────────────────────
print("[4] DT Basket (vectorized)...")
dt_merged = dt.merge(
    sd_sorted[["date", "symbol", "fwd_ret", "close"]].drop_duplicates(),
    on=["date", "symbol"],
    how="left",
)
dt_merged = dt_merged.merge(reg[["date", "regime"]], on="date", how="left")

dt_results = {}
if len(dt_merged) > 0:
    for filt_name, filt_mask in [
        ("all", dt_merged["net_amount"].notna()),
        ("pos", dt_merged["net_amount"] > 0),
        ("neg", dt_merged["net_amount"] < 0),
    ]:
        sr = dt_merged[filt_mask].groupby("date")["fwd_ret"].mean()
        dt_results[f"DT_{filt_name}"] = _metrics(sr, f"DT_{filt_name}")

    # Regime-conditional
    for regime_type, regime_label in [
        ([LimitRegime.WARMING, LimitRegime.HEAT], "WH"),
        ([LimitRegime.WARMING], "W"),
        ([LimitRegime.HEAT], "H"),
    ]:
        mask = (dt_merged["regime"].isin(regime_type)) & (dt_merged["net_amount"] > 0)
        sr = dt_merged[mask].groupby("date")["fwd_ret"].mean()
        dt_results[f"DT_pos_{regime_label}"] = _metrics(sr, f"DT_pos_{regime_label}")

print(
    f"  DT: {sum(1 for v in dt_results.values() if isinstance(v, dict) and 'sharpe' in v)} variants"
)

# ── REGIME TIMING ────────────────────────────────────────
print("[5] Regime Market Timing (CSI300)...")
timing_results = {}
for hold in [1, 5, 10, 20]:
    fwd_col = f"csi_fwd_{hold}"
    if fwd_col not in reg.columns:
        continue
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
        sr = reg[mask][fwd_col]
        timing_results[f"TM_{label}_h{hold}"] = _metrics(sr, f"TM_{label}_h{hold}")

# CSI300 buy-hold benchmark
csi_bh = csi[csi["date"] >= "2015-01-01"]["ret"].dropna()
timing_results["BH_CSI300"] = _metrics(csi_bh, "BH_CSI300")

print(
    f"  TM: {sum(1 for v in timing_results.values() if isinstance(v, dict) and 'sharpe' in v)} variants"
)

# ── SELL SIGNALS ────────────────────────────────────────
print("[6] S1 Sell/Exit signals...")
sell_results = {}
# Negative premium stocks (sell candidates)
neg = s1[s1["neg_premium"] == True]
if len(neg) > 0:
    sr = neg.groupby("date")["fwd_ret"].mean()
    sell_results["SELL_neg_prem"] = _metrics(sr, "SELL_neg_prem")
    # Per regime
    for regime_type, rl in [
        ([LimitRegime.WARMING, LimitRegime.HEAT], "WH"),
        ([LimitRegime.WARMING], "W"),
        ([LimitRegime.HEAT], "H"),
    ]:
        m = s1[s1["neg_premium"] & s1["regime"].isin(regime_type)]
        sr = (
            m.groupby("date")["fwd_ret"].mean()
            if len(m) > 0
            else pd.Series(dtype=float)
        )
        sell_results[f"SELL_neg_{rl}"] = (
            _metrics(sr, f"SELL_neg_{rl}")
            if len(sr) > 5
            else {"error": f"insufficient n={len(m)}"}
        )

# Positive premium stocks (hold/continuation)
pos = s1[s1["pos_premium"] == True]
if len(pos) > 0:
    sr = pos.groupby("date")["fwd_ret"].mean()
    sell_results["HOLD_pos_prem"] = _metrics(sr, "HOLD_pos_prem")
    for regime_type, rl in [
        ([LimitRegime.WARMING, LimitRegime.HEAT], "WH"),
        ([LimitRegime.WARMING], "W"),
        ([LimitRegime.HEAT], "H"),
    ]:
        m = s1[s1["pos_premium"] & s1["regime"].isin(regime_type)]
        sr = (
            m.groupby("date")["fwd_ret"].mean()
            if len(m) > 0
            else pd.Series(dtype=float)
        )
        sell_results[f"HOLD_pos_{rl}"] = (
            _metrics(sr, f"HOLD_pos_{rl}")
            if len(sr) > 5
            else {"error": f"insufficient n={len(m)}"}
        )

print(
    f"  Sell: {sum(1 for v in sell_results.values() if isinstance(v, dict) and 'sharpe' in v)} variants"
)

# ── COMBINED ─────────────────────────────────────────────
print("[7] Combined strategies...")
# Regime-conditional S1 + DT combined
combined_results = {}

# On days when both S1 Q5 and DT_pos are available, compute combined portfolio
combined = s1[s1["is_q5"]].merge(
    dt_merged[dt_merged["net_amount"] > 0],
    on=["date", "regime"],
    how="inner",
    suffixes=("_s1", "_dt"),
)
if len(combined) > 0:
    # Equal weight: average of S1 return and DT return
    combined["avg_fwd_ret"] = combined[["fwd_ret_s1", "fwd_ret_dt"]].mean(axis=1)
    sr = combined.groupby("date")["avg_fwd_ret"].mean()
    combined_results["S1_Q5_DT_pos"] = _metrics(sr, "S1_Q5_DT_pos")

    # Regime-conditional
    for regime_type, rl in [
        ([LimitRegime.WARMING, LimitRegime.HEAT], "WH"),
        ([LimitRegime.WARMING], "W"),
        ([LimitRegime.HEAT], "H"),
    ]:
        m = combined[combined["regime"].isin(regime_type)]
        sr = (
            m.groupby("date")["avg_fwd_ret"].mean()
            if len(m) > 0
            else pd.Series(dtype=float)
        )
        combined_results[f"Combined_{rl}"] = (
            _metrics(sr, f"Combined_{rl}")
            if len(sr) > 5
            else {"error": f"insufficient n={len(m)}"}
        )

print(
    f"  Combined: {sum(1 for v in combined_results.values() if isinstance(v, dict) and 'sharpe' in v)} variants"
)

# ── ASSEMBLE ─────────────────────────────────────────────
print("[8] Assembling results...")
all_results = {}
for d in [s1_results, timing_results, dt_results, sell_results, combined_results]:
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

top20 = sorted(scoreboard, key=lambda k: scoreboard[k]["sharpe"], reverse=True)[:20]
cat_best = {}
for k in scoreboard:
    cat = k.split("_")[0]
    if cat not in cat_best or scoreboard[k]["sharpe"] > cat_best[cat]["sharpe"]:
        cat_best[cat] = {**scoreboard[k], "key": k}

# ── SAVE ─────────────────────────────────────────────────
OUT.mkdir(parents=True, exist_ok=True)
result = {
    "scoreboard": scoreboard,
    "top20": {k: scoreboard[k] for k in top20},
    "best_by_category": cat_best,
    "regime_summary": {
        "transition_matrix": detector.transition_matrix(reg),
        "regime_days": {
            str(LimitRegime.ICE): int((reg["regime"] == LimitRegime.ICE).sum()),
            str(LimitRegime.WARMING): int((reg["regime"] == LimitRegime.WARMING).sum()),
            str(LimitRegime.HEAT): int((reg["regime"] == LimitRegime.HEAT).sum()),
            str(LimitRegime.COOLING): int((reg["regime"] == LimitRegime.COOLING).sum()),
        },
        "csi300_regime_returns": {
            str(r): _metrics(reg[reg["regime"] == r]["csi_ret"], f"CSI_{r}")
            for r in reg["regime"].unique()
        },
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
            "command": "optimize_all_v2",
            "exit_code": 0,
            "timestamp": datetime.now().isoformat(),
        }
    )
)

# Report
md = [
    "# 情绪周期全策略优化结果",
    f"> Run ID: {RUN_ID}",
    "",
    "## Top 20 (按 Sharpe)",
    "| # | 策略 | Sharpe | n | 日均% | boot_p | 胜率 |",
    "|---|---|---|---|---|---|---|",
]
for i, k in enumerate(top20):
    v = scoreboard[k]
    md.append(
        f"| {i + 1} | {k} | {v['sharpe']} | {v['n']} | {v['mean_pct']} | {v.get('boot_p', '?')} | {v.get('win_rate', '?')} |"
    )
md.extend(
    [
        "",
        "## 各类别最佳",
        "| 类别 | 最佳策略 | Sharpe | n | 日均% |",
        "|---|---|---|---|---|",
    ]
)
for cat, v in sorted(cat_best.items()):
    md.append(
        f"| {cat} | {v.get('key', '?')} | {v['sharpe']} | {v['n']} | {v['mean_pct']} |"
    )
md.extend(
    [
        "",
        "## Regime CSI300 收益",
        "| Regime | Sharpe | n | 日均% | 胜率 |",
        "|---|---|---|---|---|",
    ]
)
for rk, rv in result.get("regime_summary", {}).get("csi300_regime_returns", {}).items():
    if isinstance(rv, dict) and "sharpe" in rv:
        md.append(
            f"| {rk} | {rv['sharpe']} | {rv['n']} | {rv['mean_pct']} | {rv.get('win_rate', '?')} |"
        )
md.extend(
    [
        "",
        "## Regime 转移矩阵",
        "| From\\To | ICE | WARMING | HEAT | COOLING | n |",
        "|---|---|---|---|---|---|",
    ]
)
trans = result.get("regime_summary", {}).get("transition_matrix", {})
for s in ["ICE", "WARMING", "HEAT", "COOLING"]:
    if s in trans:
        t = trans[s]
        md.append(
            f"| {s} | {t.get('ICE', 0)} | {t.get('WARMING', 0)} | {t.get('HEAT', 0)} | {t.get('COOLING', 0)} | {t.get('n', 0)} |"
        )
md.extend(
    [
        "",
        "## 统计",
        f"- 测试变体: {result['n_variants']}",
        f"- 显著(boot_p<0.05): {result['n_significant']}",
        f"- 数据: {sd['date'].min().date()} ~ {sd['date'].max().date()}",
    ]
)
(OUT / "report.md").write_text("\n".join(md))

print("\n=== DONE ===")
print(f"Results: {OUT}/")
for i, k in enumerate(top20[:10]):
    print(
        f"  {i + 1}. {k}: Sharpe={scoreboard[k]['sharpe']}, boot_p={scoreboard[k].get('boot_p', '?')}"
    )
