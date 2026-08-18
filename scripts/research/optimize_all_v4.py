#!/usr/bin/env python3
"""
情绪周期全策略优化 v4 — 成本模型 + winsorize + buyable ratio

相对于 v3 的改进:
1. Winsorize fwd_ret at ±20% (去掉极端值)
2. Gap 成本建模: 用 intraday_ret = (close-open)/pre_close*100 (在开仓买入)
3. 交易成本: 佣金 0.1% + 印花税 0.1%
4. Buyable ratio: gap < 9.5% 才能买入
5. 报告 raw / intraday / net 三层指标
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
RUN_ID = f"optimize_v4_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.urandom(3).hex()}"
OUT = OUTDIR / RUN_ID
np.random.seed(42)

COMMISSION = 0.001  # 0.1%
STAMP = 0.001  # 0.1%
COST_BPS = (COMMISSION + STAMP) * 100  # 0.2% in percentage points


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


def _gb_mean_simple(df, field, name):
    sr = df.groupby("date")[field].mean()
    return _metrics(sr, name) if len(sr) > 5 else {"error": f"n={len(sr)}"}


# ── LOAD DATA ──
print("[LOAD] Loading data...")
con = duckdb.connect()

sd = con.execute("""
    SELECT date, symbol, change_pct, open, close, pre_close
    FROM read_parquet('data_cache/market_data/daily/stock_daily/*/*.parquet')
    WHERE date >= '2015-01-01'
      AND change_pct IS NOT NULL AND pre_close > 0 AND open > 0
    ORDER BY date, symbol
""").df()
sd["date"] = pd.to_datetime(sd["date"])

dt = con.execute("""
    SELECT date, symbol, net_amount
    FROM read_parquet('data_cache/market_data/daily/dragon_tiger/*/*.parquet')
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

# ── REGIME STATE MACHINE ──
print("[REGIME] Building regime state machine...")
detector = LimitRegimeDetector()
reg = detector.build_regime_machine(sd)
reg["regime_str"] = reg["regime"].apply(lambda r: r.value)
reg = reg.merge(csi[["date", "ret"]], on="date", how="left")
reg["csi_ret"] = reg["ret"].fillna(0)

all_dates = sorted(reg["date"].unique())
date_to_idx = {d: i for i, d in enumerate(all_dates)}
reg["date_idx"] = reg["date"].map(date_to_idx)
for h in [1, 5, 10, 20]:
    reg[f"csi_fwd_{h}"] = reg["date_idx"].apply(
        lambda i, h=h: (
            csi.iloc[min(i + h, len(csi) - 1)]["ret"] if i + h < len(reg) else np.nan
        )
    )

# ── COMPUTE FWD RETURNS + GAP ──
print("[FWD] Computing forward returns and gaps...")
sd = sd.sort_values(["symbol", "date"])
sd["is_limit_up"] = ((sd["change_pct"] >= 9.5) & (sd["change_pct"] <= 11.0)) | (
    (sd["change_pct"] >= 19.5) & (sd["change_pct"] <= 21.0)
)

sd["fwd_ret"] = sd.groupby("symbol")["change_pct"].shift(-1)
sd["fwd_ret_winsor"] = sd["fwd_ret"].clip(-20, 20)
sd["gap_pct"] = (sd["open"] - sd["pre_close"]) / sd["pre_close"] * 100
sd["fwd_gap"] = sd.groupby("symbol")["gap_pct"].shift(-1)
sd["intraday_ret"] = sd["fwd_ret_winsor"] - sd["fwd_gap"]
sd["net_ret"] = sd["intraday_ret"] - COST_BPS
sd["buyable"] = sd["fwd_gap"] < 9.5

sd["prev_limit_up"] = sd.groupby("symbol")["is_limit_up"].shift(1)

extreme = (sd["fwd_ret"].abs() > 100).sum()
extreme20 = (sd["fwd_ret"].abs() > 20).sum()
print(
    f"  fwd_ret >100%: {extreme} rows | >|20|%: {extreme20} ({extreme20 / max(len(sd), 1) * 100:.4f}%)"
)

# ── S1 PREMIUM MOMENTUM ──
print("[S1] Testing S1 premium momentum...")
s1 = sd[sd["prev_limit_up"] == True].copy()
print(f"  S1 universe: {len(s1):,} rows")

if len(s1) > 0:
    s1 = s1.merge(reg[["date", "regime_str"]], on="date", how="left")
    s1["pct_rank"] = s1.groupby("date")["change_pct"].rank(pct=True)
    s1["is_q5"] = s1["pct_rank"] >= 0.8
    s1["is_q1"] = s1["pct_rank"] <= 0.2
    s1["pos_premium"] = s1["change_pct"] > 0
    s1["neg_premium"] = s1["change_pct"] < 0

    s1_results = {}

    # ── RAW / INTRADAY / NET variants ──
    for fname, field in [
        ("raw", "fwd_ret_winsor"),
        ("intraday", "intraday_ret"),
        ("net", "net_ret"),
    ]:
        # Q5
        s1_results[f"{fname}_Q5_all"] = _gb_mean_simple(
            s1[s1["is_q5"]], field, f"{fname}_Q5_all"
        )
        for rtype, rl in [
            ([LimitRegime.WARMING, LimitRegime.HEAT], "WH"),
            ([LimitRegime.WARMING], "W"),
            ([LimitRegime.HEAT], "H"),
            ([LimitRegime.COOLING], "C"),
        ]:
            mask = s1["is_q5"] & s1["regime_str"].isin([r.value for r in rtype])
            s1_results[f"{fname}_Q5_{rl}"] = _gb_mean_simple(
                s1[mask], field, f"{fname}_Q5_{rl}"
            )

        # Q1
        s1_results[f"{fname}_Q1_all"] = _gb_mean_simple(
            s1[s1["is_q1"]], field, f"{fname}_Q1_all"
        )

        # Spread Q5-Q1
        q5 = s1[s1["is_q5"]].groupby("date")[field].mean()
        q1 = s1[s1["is_q1"]].groupby("date")[field].mean()
        spread = q5 - q1
        s1_results[f"spread_{fname}"] = (
            _metrics(spread, f"spread_{fname}")
            if len(spread) > 5
            else {"error": "insufficient"}
        )

    # ── BUYABLE-ONLY ──
    for fname, field in [
        ("raw_bo", "fwd_ret_winsor"),
        ("intraday_bo", "intraday_ret"),
        ("net_bo", "net_ret"),
    ]:
        sub = s1[s1["is_q5"] & s1["buyable"]]
        s1_results[f"{fname}_Q5_all"] = _gb_mean_simple(sub, field, f"{fname}_Q5_all")
        for rtype, rl in [
            ([LimitRegime.WARMING, LimitRegime.HEAT], "WH"),
            ([LimitRegime.WARMING], "W"),
            ([LimitRegime.HEAT], "H"),
            ([LimitRegime.COOLING], "C"),
        ]:
            mask = sub["regime_str"].isin([r.value for r in rtype])
            s1_results[f"{fname}_Q5_{rl}"] = _gb_mean_simple(
                sub[mask], field, f"{fname}_Q5_{rl}"
            )

    # ── HOLD POSITIVE ──
    for fname, field in [
        ("raw", "fwd_ret_winsor"),
        ("intraday", "intraday_ret"),
        ("net", "net_ret"),
    ]:
        s1_results[f"hold_{fname}_all"] = _gb_mean_simple(
            s1[s1["pos_premium"]], field, f"hold_{fname}_all"
        )
        for rtype, rl in [
            ([LimitRegime.WARMING, LimitRegime.HEAT], "WH"),
            ([LimitRegime.WARMING], "W"),
            ([LimitRegime.HEAT], "H"),
        ]:
            mask = (
                s1["pos_premium"]
                & s1["buyable"]
                & s1["regime_str"].isin([r.value for r in rtype])
            )
            s1_results[f"hold_{fname}_{rl}"] = _gb_mean_simple(
                s1[mask], field, f"hold_{fname}_{rl}"
            )

    # ── SELL NEGATIVE ──
    for fname, field in [("raw", "fwd_ret_winsor"), ("net", "net_ret")]:
        s1_results[f"sell_{fname}_all"] = _gb_mean_simple(
            s1[s1["neg_premium"]], field, f"sell_{fname}_all"
        )
        for rtype, rl in [
            ([LimitRegime.WARMING, LimitRegime.HEAT], "WH"),
            ([LimitRegime.WARMING], "W"),
            ([LimitRegime.HEAT], "H"),
        ]:
            mask = s1["neg_premium"] & s1["regime_str"].isin([r.value for r in rtype])
            s1_results[f"sell_{fname}_{rl}"] = _gb_mean_simple(
                s1[mask], field, f"sell_{fname}_{rl}"
            )

    # ── Buyable ratios ──
    for reg_str in [None, "ICE", "WARMING", "HEAT", "COOLING"]:
        label = reg_str or "ALL"
        if reg_str:
            mask = s1["is_q5"] & (s1["regime_str"] == reg_str)
        else:
            mask = s1["is_q5"]
        sub = s1[mask]
        s1_results[f"br_{label}"] = {
            "n": len(sub),
            "buyable_ratio": round(float(sub["buyable"].mean()), 4)
            if len(sub) > 0
            else 0,
        }

else:
    s1_results = {"raw_Q5_all": {"error": "no S1 data"}}

print(
    f"  S1 results: {sum(1 for v in s1_results.values() if isinstance(v, dict) and 'sharpe' in v)}"
)

# ── DT BASKET ──
print("[DT] Testing DT basket...")
dt_m = dt.merge(
    sd[
        [
            "date",
            "symbol",
            "fwd_ret_winsor",
            "fwd_gap",
            "intraday_ret",
            "net_ret",
            "buyable",
        ]
    ].drop_duplicates(),
    on=["date", "symbol"],
    how="left",
)
dt_m = dt_m.merge(reg[["date", "regime_str"]], on="date", how="left")

dt_results = {}
if len(dt_m) > 0:
    for fname, field in [
        ("raw", "fwd_ret_winsor"),
        ("intraday", "intraday_ret"),
        ("net", "net_ret"),
    ]:
        sr = dt_m[dt_m["net_amount"] > 0].groupby("date")[field].mean()
        dt_results[f"dt_pos_{fname}"] = (
            _metrics(sr, f"dt_pos_{fname}")
            if len(sr) > 5
            else {"error": f"n={len(sr)}"}
        )
        for rtype, rl in [
            ([LimitRegime.WARMING, LimitRegime.HEAT], "WH"),
            ([LimitRegime.WARMING], "W"),
            ([LimitRegime.HEAT], "H"),
        ]:
            mask = (
                dt_m["regime_str"].isin([r.value for r in rtype])
                & (dt_m["net_amount"] > 0)
                & dt_m["buyable"]
            )
            sr = dt_m[mask].groupby("date")[field].mean()
            dt_results[f"dt_pos_{fname}_{rl}"] = (
                _metrics(sr, f"dt_pos_{fname}_{rl}")
                if len(sr) > 5
                else {"error": f"n={len(sr)}"}
            )

        sr = dt_m[dt_m["net_amount"] < 0].groupby("date")[field].mean()
        dt_results[f"dt_neg_{fname}"] = (
            _metrics(sr, f"dt_neg_{fname}")
            if len(sr) > 5
            else {"error": f"n={len(sr)}"}
        )

print(
    f"  DT results: {sum(1 for v in dt_results.values() if isinstance(v, dict) and 'sharpe' in v)}"
)

# ── REGIME TIMING ──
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
        mask = reg["regime_str"].isin(regimes)
        sr = reg[mask][fc]
        timing_results[f"tm_{label}_h{hold}"] = (
            _metrics(sr, f"tm_{label}_h{hold}")
            if len(sr) > 5
            else {"error": f"n={len(sr)}"}
        )

csi_bh = csi[csi["date"] >= "2015-01-01"]["ret"].dropna()
timing_results["bh_csi300"] = _metrics(csi_bh, "bh_csi300")
print(
    f"  TM results: {sum(1 for v in timing_results.values() if isinstance(v, dict) and 'sharpe' in v)}"
)

# ── COMBINED ──
print("[COMBINED] Combined S1+DT...")
combined_results = {}
s1_buyable = s1[s1["is_q5"] & s1["buyable"]].copy() if len(s1) > 0 else pd.DataFrame()
dt_pos_buyable = (
    dt_m[(dt_m["net_amount"] > 0) & dt_m["buyable"]].copy()
    if len(dt_m) > 0
    else pd.DataFrame()
)

if len(s1_buyable) > 0 and len(dt_pos_buyable) > 0:
    for fname, field in [
        ("raw", "fwd_ret_winsor"),
        ("intraday", "intraday_ret"),
        ("net", "net_ret"),
    ]:
        com = s1_buyable.merge(
            dt_pos_buyable[["date", field]],
            on="date",
            how="inner",
            suffixes=("_s1", "_dt"),
        )
        if len(com) > 10:
            com["avg"] = com[[f"{field}_s1", f"{field}_dt"]].mean(axis=1)
            sr = com.groupby("date")["avg"].mean()
            combined_results[f"comb_{fname}_all"] = (
                _metrics(sr, f"comb_{fname}_all")
                if len(sr) > 5
                else {"error": f"n={len(sr)}"}
            )

            for rtype, rl in [
                ([LimitRegime.WARMING, LimitRegime.HEAT], "WH"),
                ([LimitRegime.WARMING], "W"),
                ([LimitRegime.HEAT], "H"),
            ]:
                s1_r = s1_buyable[
                    s1_buyable["regime_str"].isin([r.value for r in rtype])
                ]
                dt_r = dt_pos_buyable[
                    dt_pos_buyable["regime_str"].isin([r.value for r in rtype])
                ]
                com_r = s1_r.merge(
                    dt_r[["date", field]],
                    on="date",
                    how="inner",
                    suffixes=("_s1", "_dt"),
                )
                if len(com_r) > 10:
                    com_r["avg"] = com_r[[f"{field}_s1", f"{field}_dt"]].mean(axis=1)
                    sr = com_r.groupby("date")["avg"].mean()
                    combined_results[f"comb_{fname}_{rl}"] = (
                        _metrics(sr, f"comb_{fname}_{rl}")
                        if len(sr) > 5
                        else {"error": f"n={len(sr)}"}
                    )

print(
    f"  Combined results: {sum(1 for v in combined_results.values() if isinstance(v, dict) and 'sharpe' in v)}"
)

# ── SCOREBOARD ──
print("[OUTPUT] Building scoreboard...")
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

OUT.mkdir(parents=True, exist_ok=True)

result = {
    "scoreboard": scoreboard,
    "buyable_ratios": {
        k: v
        for k, v in s1_results.items()
        if isinstance(v, dict) and "buyable_ratio" in v
    },
    "regime_summary": {
        "regime_days": {
            s: int((reg["regime_str"] == s).sum())
            for s in ["ICE", "WARMING", "HEAT", "COOLING"]
        },
        "csi300_regime": {
            s: _metrics(reg[reg["regime_str"] == s]["csi_ret"], f"CSI_{s}")
            for s in ["ICE", "WARMING", "HEAT", "COOLING"]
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
            "command": "optimize_v4",
            "exit_code": 0,
            "timestamp": datetime.now().isoformat(),
            "params": {"cost": f"comm={COMMISSION} stamp={STAMP}", "winsor": 20},
        }
    )
)

# ── REPORT ──
# Categorize by layer
net_results = [
    (k, v)
    for k, v in scoreboard.items()
    if "sharpe" in v and v["n"] >= 20 and ("net" in k or "intraday" in k)
]
net_results.sort(key=lambda x: x[1]["sharpe"], reverse=True)

md = [
    "# 情绪周期全策略优化 v4 — 成本模型 + Winsorize",
    f"> Run ID: {RUN_ID}",
    "",
    "## 参数",
    "- Winsorize: |fwd_ret| < 20%",
    f"- 佣金: {COMMISSION * 100}% | 印花税: {STAMP * 100}% | 总双边成本: {COST_BPS}%",
    "- Gap 处理: intraday_ret = fwd_ret - gap (买在开盘, 卖在收盘)",
    "- Buyable: gap < 9.5%",
    "",
    "## Top 20 (净收益, buyable-only + 含成本)",
    "| # | 策略 | Sharpe | n | 日均% | boot_p | 胜率 |",
    "|---|---|---|---|---|---|---|",
]

for i, (k, v) in enumerate(net_results):
    if (
        "net_bo" not in k
        and "intraday_bo" not in k
        and "comb_" not in k
        and "hold_" not in k
    ):
        continue
    md.append(
        f"| {i + 1} | {k} | {v['sharpe']} | {v['n']} | {v['mean_pct']} | {v.get('boot_p', '?')} | {v.get('win_rate', '?')} |"
    )

md.extend(
    [
        "",
        "### S1 Q5 三层收益对比 (HEAT regime)",
        "| 收益层 | Sharpe | n | 日均% | boot_p | 胜率 |",
        "|---|---|---|---|---|---|",
    ]
)
for ftype, label in [
    ("raw_Q5_H", "Raw (close-to-close)"),
    ("intraday_Q5_H", "Intraday (开仓卖出)"),
    ("net_Q5_H", "Net (含成本+buyable)"),
    ("intraday_bo_Q5_H", "Intraday buyable-only"),
    ("net_bo_Q5_H", "Net buyable-only"),
]:
    v = scoreboard.get(f"{ftype}", {})
    if isinstance(v, dict) and "sharpe" in v:
        md.append(
            f"| {label} | {v['sharpe']} | {v['n']} | {v['mean_pct']}% | {v.get('boot_p', '?')} | {v.get('win_rate', '?')} |"
        )

md.extend(["", "### S1 Q5 三层收益对比 (WARMING regime)"])
md.append("| 收益层 | Sharpe | n | 日均% | boot_p | 胜率 |")
md.append("|---|---|---|---|---|---|")
for ftype, label in [
    ("raw_Q5_W", "Raw (close-to-close)"),
    ("intraday_Q5_W", "Intraday"),
    ("net_Q5_W", "Net"),
    ("intraday_bo_Q5_W", "Intraday buyable-only"),
    ("net_bo_Q5_W", "Net buyable-only"),
]:
    v = scoreboard.get(f"{ftype}", {})
    if isinstance(v, dict) and "sharpe" in v:
        md.append(
            f"| {label} | {v['sharpe']} | {v['n']} | {v['mean_pct']}% | {v.get('boot_p', '?')} | {v.get('win_rate', '?')} |"
        )

md.extend(["", "### S1 Q5 三层收益对比 (WARMING+HEAT regime)"])
md.append("| 收益层 | Sharpe | n | 日均% | boot_p | 胜率 |")
md.append("|---|---|---|---|---|---|")
for ftype, label in [
    ("raw_Q5_WH", "Raw (close-to-close)"),
    ("intraday_Q5_WH", "Intraday"),
    ("net_Q5_WH", "Net"),
    ("intraday_bo_Q5_WH", "Intraday buyable-only"),
    ("net_bo_Q5_WH", "Net buyable-only"),
]:
    v = scoreboard.get(f"{ftype}", {})
    if isinstance(v, dict) and "sharpe" in v:
        md.append(
            f"| {label} | {v['sharpe']} | {v['n']} | {v['mean_pct']}% | {v.get('boot_p', '?')} | {v.get('win_rate', '?')} |"
        )

md.extend(
    [
        "",
        "### Buyable Ratio (S1 Q5)",
        "| Regime | Buyable Ratio | stock-days |",
        "|---|---|---|",
    ]
)
for label in ["ALL", "ICE", "WARMING", "HEAT", "COOLING"]:
    v = s1_results.get(f"br_{label}", {})
    if isinstance(v, dict) and "buyable_ratio" in v:
        md.append(f"| {label} | {v['buyable_ratio'] * 100:.1f}% | {v['n']:,} |")

md.extend(
    [
        "",
        "### Spread (Q5-Q1)",
        "| 收益层 | Sharpe | n | 日均% | boot_p |",
        "|---|---|---|---|---|",
    ]
)
for ftype, label in [
    ("spread_raw", "Raw"),
    ("spread_intraday", "Intraday"),
    ("spread_net", "Net"),
]:
    v = scoreboard.get(ftype, {})
    if isinstance(v, dict) and "sharpe" in v:
        md.append(
            f"| {label} | {v['sharpe']} | {v['n']} | {v['mean_pct']}% | {v.get('boot_p', '?')} |"
        )

md.extend(
    [
        "",
        "### Regime Timing on CSI300",
        "| Regime | Sharpe | n | 日均% | 胜率 |",
        "|---|---|---|---|---|",
    ]
)
for s in ["ICE", "WARMING", "HEAT", "COOLING"]:
    ri = result["regime_summary"]["csi300_regime"].get(s, {})
    if isinstance(ri, dict) and "sharpe" in ri:
        md.append(
            f"| {s} | {ri['sharpe']} | {ri['n']} | {ri['mean_pct']}% | {ri.get('win_rate', '?')} |"
        )

md.extend(["", "### 最佳策略", "基于净收益 + buyable-only 过滤的最佳策略:"])
best_net = sorted(
    [
        (k, v)
        for k, v in scoreboard.items()
        if "net_bo" in k and v["n"] >= 20 and "sharpe" in v
    ],
    key=lambda x: x[1]["sharpe"],
    reverse=True,
)
for i, (k, v) in enumerate(best_net[:5]):
    md.append(
        f"{i + 1}. **{k}**: Sharpe={v['sharpe']}, n={v['n']}, mean={v['mean_pct']}%, boot_p={v.get('boot_p', '?')}"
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

print("\nTop 10 (net_bo, buyable-only + cost):")
net_bo = [
    (k, v)
    for k, v in scoreboard.items()
    if "net_bo" in k and "sharpe" in v and v["n"] >= 20
]
net_bo.sort(key=lambda x: x[1]["sharpe"], reverse=True)
for i, (k, v) in enumerate(net_bo[:10]):
    print(
        f"  {i + 1}. {k}: Sharpe={v['sharpe']} n={v['n']} mean={v['mean_pct']}% boot_p={v.get('boot_p', '?')}"
    )

print("\nTop 10 (intraday, all):")
id_all = [
    (k, v)
    for k, v in scoreboard.items()
    if "intraday" in k and "bo" not in k and "sharpe" in v and v["n"] >= 20
]
id_all.sort(key=lambda x: x[1]["sharpe"], reverse=True)
for i, (k, v) in enumerate(id_all[:10]):
    print(
        f"  {i + 1}. {k}: Sharpe={v['sharpe']} n={v['n']} mean={v['mean_pct']}% boot_p={v.get('boot_p', '?')}"
    )
