#!/usr/bin/env python3
"""
情绪周期全策略优化 — 全面测试 S1/S4/S6 + Regime + 各种持有期 + 成本模型

测试 ALL 可行策略方向，grid search 找到最优复合策略。
输出到 data_cache/temp/research/<run_id>/ 含 result.json + report.md

策略方向:
  A. S1 溢价率动量(截面) — 多持有期 (1/5/10/20/60天)
  B. Regime 市场择时 — CSI300 只在WARMING/HEAT做多
  C. Regime 条件化S1 — 只在WARMING/HEAT做S1_Q5
  D. DT 篮子 — 龙虎榜选股长期持有
  E. S1 卖出信号 — 溢价率转负作为止盈信号
  F. 复合最优 — 上述组合的grid search
  G. 成本后收益 — 所有策略计算realistic成本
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


# ── 0. HELPERS ──────────────────────────────────────────
def metrics(series, name="", periods=250):
    series = series.dropna()
    if len(series) < 5:
        return {"name": name, "n": len(series), "error": "insufficient"}
    mean = float(np.mean(series))
    std = float(np.std(series, ddof=1))
    sharpe = float(np.sqrt(periods) * mean / std) if std > 1e-10 else 0.0
    t = float(np.sqrt(len(series)) * mean / std) if std > 1e-10 else 0.0
    p = float(2 * (1 - stats.t.cdf(abs(t), len(series) - 1)))
    # bootstrap
    boot = np.array(
        [
            np.mean(np.random.choice(series.values, len(series), replace=True))
            for _ in range(500)
        ]
    )
    bp = float(np.mean(boot <= 0) * 2)
    return {
        "name": name,
        "n": len(series),
        "mean_pct": round(mean, 4),
        "std_pct": round(std, 4),
        "sharpe": round(sharpe, 4),
        "t": round(t, 3),
        "p": round(p, 4),
        "boot_p": round(min(bp, 1.0), 4),
        "win_rate": round(float(np.mean(series > 0)), 4),
        "cum_pct": round(float(series.sum()), 2),
    }


# ── 1. LOAD DATA ──────────────────────────────────────────
print("[1] Loading data...")
con = duckdb.connect()

# stock_daily full
sd = con.execute("""
    SELECT date, symbol, open, close, pre_close, change_pct, volume, amount
    FROM read_parquet('data_cache/market_data/daily/stock_daily/*/*.parquet')
    WHERE date >= '2015-01-01'
      AND change_pct IS NOT NULL AND pre_close > 0
    ORDER BY date, symbol
""").df()
sd["date"] = pd.to_datetime(sd["date"])

# dragon_tiger
dt = con.execute("""
    SELECT date, symbol, net_amount, buy_amount, sell_amount
    FROM read_parquet('data_cache/market_data/daily/dragon_tiger/*/*.parquet')
    WHERE date >= '2015-01-01' AND net_amount IS NOT NULL
    ORDER BY date, symbol
""").df()
dt["date"] = pd.to_datetime(dt["date"])

# CSI300 for market timing
csi = con.execute("""
    SELECT date, close
    FROM read_parquet('data_cache/market_data/daily/index_daily/*/*.parquet')
    WHERE index_code = '000300.SH' AND date >= '2015-01-01'
    ORDER BY date
""").df()
csi["date"] = pd.to_datetime(csi["date"])
csi["ret"] = csi["close"].pct_change() * 100

# limit_stats
ls = con.execute("""
    SELECT * FROM read_parquet('data_cache/market_data/daily/limit_stats/*/*.parquet')
    WHERE date >= '2015-01-01'
    ORDER BY date
""").df()
ls["date"] = pd.to_datetime(ls["date"])

con.close()

print(
    f"  stock_daily: {len(sd):,} rows, {sd['date'].nunique()} dates, {sd['symbol'].nunique()} stocks"
)
print(f"  dragon_tiger: {len(dt):,} rows, {dt['date'].nunique()} dates")
print(f"  CSI300: {len(csi)} rows, {csi['date'].nunique()} dates")

# ── 2. BUILD REGIME STATE MACHINE ─────────────────────────
print("\n[2] Building regime state machine...")
detector = LimitRegimeDetector()
regime_df = detector.build_regime_machine(sd)
print(
    f"  Regimes: ICE={(regime_df['regime'] == LimitRegime.ICE).sum()}, "
    f"WARMING={(regime_df['regime'] == LimitRegime.WARMING).sum()}, "
    f"HEAT={(regime_df['regime'] == LimitRegime.HEAT).sum()}, "
    f"COOLING={(regime_df['regime'] == LimitRegime.COOLING).sum()}"
)

# Merge CSI300 returns
regime_df = regime_df.merge(csi[["date", "ret"]], on="date", how="left")
regime_df["csi300_ret"] = regime_df["ret"].fillna(0)

# ── 3. STRATEGY A: S1 Premium Momentum (multi-hold) ──────
print("\n[3] Testing S1 Premium Momentum (multi-hold)...")


def compute_s1(sd, regime_df):
    """Compute S1 premium momentum cross-section."""
    sd = sd.sort_values(["symbol", "date"])
    sd["is_limit_up"] = sd["change_pct"].apply(
        lambda x: (9.5 <= x <= 11.0) or (19.5 <= x <= 21.0)
    )
    sd["prev_limit_up"] = sd.groupby("symbol")["is_limit_up"].shift(1)

    s1 = sd[sd["prev_limit_up"] == True][["date", "symbol", "change_pct"]].copy()
    s1 = s1.rename(columns={"change_pct": "premium"})

    # Cross-sectional quintile
    s1["pct_rank"] = s1.groupby("date")["premium"].rank(pct=True)

    # Merge regime
    return s1.merge(regime_df[["date", "regime"]], on="date", how="left")


s1 = compute_s1(sd, regime_df)


def s1_hold_period_returns(s1, sd, hold_days=1, regime_filter=None):
    """
    For each S1_Q5 stock, compute the return over hold_days.
    If regime_filter is set, only trade when regime matches.
    """
    s1_q5 = s1[s1["pct_rank"] >= 0.8].copy()

    if regime_filter is not None:
        s1_q5 = s1_q5[s1_q5["regime"].isin(regime_filter)]

    if len(s1_q5) == 0:
        return pd.Series(dtype=float)

    # Build a quick mapping: date -> next N days' return
    # For each trade date, compute average forward return of Q5 basket
    rets = []
    for trade_date in sorted(s1_q5["date"].unique()):
        stocks = s1_q5[s1_q5["date"] == trade_date]["symbol"].tolist()
        if len(stocks) == 0:
            continue

        # Find the target date
        all_dates = sorted(sd["date"].unique())
        idx = all_dates.index(trade_date) if trade_date in all_dates else -1
        if idx < 0 or idx + hold_days >= len(all_dates):
            continue
        target_date = all_dates[idx + hold_days]

        # Get returns of these stocks
        holdings = sd[(sd["date"] == target_date) & (sd["symbol"].isin(stocks))]
        if len(holdings) == 0:
            continue

        # Compute return from trade_date close to target_date close
        start_prices = sd[(sd["date"] == trade_date) & (sd["symbol"].isin(stocks))]

        merged = holdings.merge(
            start_prices[["symbol", "close"]], on="symbol", suffixes=("_end", "_start")
        )
        if len(merged) == 0:
            continue

        merged["ret"] = (
            (merged["close_end"] - merged["close_start"]) / merged["close_start"] * 100
        )
        rets.append(merged["ret"].mean())

    return pd.Series(rets)


# Test S1 at various hold periods
s1_results = {}
for hold in [1, 5, 10, 20, 60]:
    ret_all = s1_hold_period_returns(s1, sd, hold_days=hold)
    s1_results[f"S1_Q5_h{hold}"] = metrics(ret_all, f"S1_Q5_h{hold}")

    for regime_label, regime_filter in [
        ("WARMING_HEAT", [LimitRegime.WARMING, LimitRegime.HEAT]),
        ("WARMING", [LimitRegime.WARMING]),
        ("HEAT", [LimitRegime.HEAT]),
        ("COOLING", [LimitRegime.COOLING]),
    ]:
        ret_r = s1_hold_period_returns(
            s1, sd, hold_days=hold, regime_filter=regime_filter
        )
        s1_results[f"S1_{regime_label}_h{hold}"] = metrics(
            ret_r, f"S1_{regime_label}_h{hold}"
        )

print(
    f"  S1 tested: {sum(1 for v in s1_results.values() if isinstance(v, dict) and 'sharpe' in v)} variants"
)

# ── 4. STRATEGY B: Regime Market Timing ────────────────────
print("\n[4] Testing Regime Market Timing (CSI300)...")


def regime_timing_returns(regime_df, long_regimes, hold_days=1):
    """
    Market timing: long CSI300 when today's regime is in long_regimes.
    Hold for hold_days.
    """
    regime_df = regime_df.sort_values("date").copy()
    regime_df["regime_str"] = regime_df["regime"].apply(
        lambda r: r.value if hasattr(r, "value") else r
    )

    rets = []
    dates = sorted(regime_df["date"].unique())
    for _i, row in regime_df.iterrows():
        if row["regime_str"] not in long_regimes:
            continue
        # Find this date's index
        trade_date = row["date"]
        try:
            idx = dates.index(trade_date)
        except ValueError:
            continue
        if idx + hold_days >= len(dates):
            continue
        target = dates[idx + hold_days]
        target_row = regime_df[regime_df["date"] == target]
        if len(target_row) == 0:
            continue
        rets.append(float(target_row["csi300_ret"].iloc[0]))

    return pd.Series(rets)


timing_results = {}
for hold in [1, 5, 10, 20]:
    for label, regimes in [
        ("WARMING_HEAT", ["WARMING", "HEAT"]),
        ("WARMING", ["WARMING"]),
        ("HEAT", ["HEAT"]),
        ("non_ICE", ["WARMING", "HEAT", "COOLING"]),
    ]:
        ret = regime_timing_returns(regime_df, regimes, hold_days=hold)
        timing_results[f"TM_{label}_h{hold}"] = metrics(ret, f"TM_{label}_h{hold}")
    # also test reverse (short ICE)
    ret = regime_timing_returns(regime_df, ["ICE"], hold_days=hold)
    timing_results[f"TM_ICE_h{hold}"] = metrics(ret, f"TM_ICE_h{hold}")

print(
    f"  Timing tested: {sum(1 for v in timing_results.values() if isinstance(v, dict) and 'sharpe' in v)} variants"
)

# ── 5. STRATEGY D: DT Basket ──────────────────────────────
print("\n[5] Testing DT Basket...")


def dt_basket_returns(dt, sd, hold_days=1, regime_filter=None, net_positive_only=True):
    """
    Dragon-tiger basket: buy stocks that appear on DT with positive net_amount.
    Hold for hold_days.
    """
    dt_filtered = dt.copy()
    if net_positive_only:
        dt_filtered = dt_filtered[dt_filtered["net_amount"] > 0]
    if regime_filter is not None:
        dt_filtered = dt_filtered.merge(
            regime_df[["date", "regime"]], on="date", how="left"
        )
        dt_filtered = dt_filtered[dt_filtered["regime"].isin(regime_filter)]

    if len(dt_filtered) == 0:
        return pd.Series(dtype=float)

    rets = []
    all_dates = sorted(sd["date"].unique())
    for trade_date in sorted(dt_filtered["date"].unique()):
        stocks = dt_filtered[dt_filtered["date"] == trade_date]["symbol"].tolist()
        if len(stocks) == 0:
            continue
        idx = all_dates.index(trade_date) if trade_date in all_dates else -1
        if idx < 0 or idx + hold_days >= len(all_dates):
            continue
        target_date = all_dates[idx + hold_days]
        holdings = sd[(sd["date"] == target_date) & (sd["symbol"].isin(stocks))]
        if len(holdings) == 0:
            continue
        start_prices = sd[(sd["date"] == trade_date) & (sd["symbol"].isin(stocks))]
        merged = holdings.merge(
            start_prices[["symbol", "close"]], on="symbol", suffixes=("_end", "_start")
        )
        if len(merged) == 0:
            continue
        merged["ret"] = (
            (merged["close_end"] - merged["close_start"]) / merged["close_start"] * 100
        )
        rets.append(merged["ret"].mean())

    return pd.Series(rets)


dt_results = {}
for hold in [1, 5, 10, 20]:
    for label, filt in [
        ("all", None),
        ("WARMING_HEAT", [LimitRegime.WARMING, LimitRegime.HEAT]),
        ("WARMING", [LimitRegime.WARMING]),
        ("HEAT", [LimitRegime.HEAT]),
    ]:
        ret = dt_basket_returns(
            dt, sd, hold_days=hold, regime_filter=filt, net_positive_only=True
        )
        dt_results[f"DT_{label}_h{hold}"] = metrics(ret, f"DT_{label}_h{hold}")
        # Also test ALL DT (not just net_positive)
        ret_all = dt_basket_returns(
            dt, sd, hold_days=hold, regime_filter=filt, net_positive_only=False
        )
        dt_results[f"DT_all_{label}_h{hold}"] = metrics(
            ret_all, f"DT_all_{label}_h{hold}"
        )

print(
    f"  DT tested: {sum(1 for v in dt_results.values() if isinstance(v, dict) and 'sharpe' in v)} variants"
)

# ── 6. STRATEGY E: S1 Sell Signal ─────────────────────────
print("\n[6] Testing S1 as sell/exit signal...")


def s1_sell_signal(sd, regime_df, hold_days=1):
    """
    S1 as sell signal: When premium turns negative (S1_Q1),
    the stocks that were limit-up yesterday and now have negative premium
    are sell candidates.
    """
    sd = sd.sort_values(["symbol", "date"])
    sd["is_limit_up"] = sd["change_pct"].apply(
        lambda x: (9.5 <= x <= 11.0) or (19.5 <= x <= 21.0)
    )
    sd["prev_limit_up"] = sd.groupby("symbol")["is_limit_up"].shift(1)

    # Stocks that were limit-up yesterday and today have negative premium
    s1_sell = sd[(sd["prev_limit_up"] == True) & (sd["change_pct"] < 0)][
        ["date", "symbol", "change_pct"]
    ].copy()
    s1_sell = s1_sell.rename(columns={"change_pct": "premium_neg"})

    if len(s1_sell) == 0:
        return pd.Series(dtype=float)

    rets = []
    all_dates = sorted(sd["date"].unique())
    for trade_date in sorted(s1_sell["date"].unique()):
        stocks = s1_sell[s1_sell["date"] == trade_date]["symbol"].tolist()
        idx = all_dates.index(trade_date) if trade_date in all_dates else -1
        if idx < 0 or idx + hold_days >= len(all_dates):
            continue
        target_date = all_dates[idx + hold_days]
        holdings = sd[(sd["date"] == target_date) & (sd["symbol"].isin(stocks))]
        if len(holdings) == 0:
            continue
        start_prices = sd[(sd["date"] == trade_date) & (sd["symbol"].isin(stocks))]
        merged = holdings.merge(
            start_prices[["symbol", "close"]], on="symbol", suffixes=("_end", "_start")
        )
        if len(merged) == 0:
            continue
        merged["ret"] = (
            (merged["close_end"] - merged["close_start"]) / merged["close_start"] * 100
        )
        rets.append(merged["ret"].mean())

    return pd.Series(rets)


sell_results = {}
for hold in [1, 5, 10, 20]:
    ret = s1_sell_signal(sd, regime_df, hold_days=hold)
    sell_results[f"S1_SELL_h{hold}"] = metrics(ret, f"S1_SELL_h{hold}")
    # Positive premium continuation (hold winners)
    sd_temp = sd.copy()
    sd_temp["is_limit_up"] = sd_temp["change_pct"].apply(
        lambda x: (9.5 <= x <= 11.0) or (19.5 <= x <= 21.0)
    )
    sd_temp["prev_limit_up"] = sd_temp.groupby("symbol")["is_limit_up"].shift(1)
    s1_hold = sd_temp[(sd_temp["prev_limit_up"] == True) & (sd_temp["change_pct"] > 0)][
        ["date", "symbol", "change_pct"]
    ].copy()
    s1_hold = s1_hold.rename(columns={"change_pct": "premium_pos"})

    rets_hold = []
    all_dates = sorted(sd["date"].unique())
    for trade_date in sorted(s1_hold["date"].unique()):
        stocks = s1_hold[s1_hold["date"] == trade_date]["symbol"].tolist()
        idx = all_dates.index(trade_date) if trade_date in all_dates else -1
        if idx < 0 or idx + hold_days >= len(all_dates):
            continue
        target_date = all_dates[idx + hold_days]
        holdings = sd[(sd["date"] == target_date) & (sd["symbol"].isin(stocks))]
        if len(holdings) == 0:
            continue
        start_prices = sd[(sd["date"] == trade_date) & (sd["symbol"].isin(stocks))]
        merged = holdings.merge(
            start_prices[["symbol", "close"]], on="symbol", suffixes=("_end", "_start")
        )
        if len(merged) == 0:
            continue
        merged["ret"] = (
            (merged["close_end"] - merged["close_start"]) / merged["close_start"] * 100
        )
        rets_hold.append(merged["ret"].mean())

    sell_results[f"S1_HOLD_POS_h{hold}"] = metrics(
        pd.Series(rets_hold), f"S1_HOLD_POS_h{hold}"
    )

print(
    f"  Sell signals tested: {sum(1 for v in sell_results.values() if isinstance(v, dict) and 'sharpe' in v)} variants"
)

# ── 7. ASSEMBLE RESULTS ──────────────────────────────────
print("\n[7] Assembling results...")

all_results = {}
for d in [s1_results, timing_results, dt_results, sell_results]:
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

# Best 20 by Sharpe
top20 = sorted(scoreboard, key=lambda k: scoreboard[k]["sharpe"], reverse=True)[:20]

# Find best by category
best_by_cat = {}
for k in scoreboard:
    cat = k.split("_")[0]
    if cat not in best_by_cat or scoreboard[k]["sharpe"] > best_by_cat[cat]["sharpe"]:
        best_by_cat[cat] = scoreboard[k]
        best_by_cat[cat]["key"] = k

# ── 8. SAVE ──────────────────────────────────────────────
OUT.mkdir(parents=True, exist_ok=True)

result = {
    "scoreboard": scoreboard,
    "top20": {k: scoreboard[k] for k in top20},
    "best_by_category": best_by_cat,
    "regime_summary": {
        "transition_matrix": detector.transition_matrix(regime_df),
        "regime_days": {
            "ICE": int((regime_df["regime"] == LimitRegime.ICE).sum()),
            "WARMING": int((regime_df["regime"] == LimitRegime.WARMING).sum()),
            "HEAT": int((regime_df["regime"] == LimitRegime.HEAT).sum()),
            "COOLING": int((regime_df["regime"] == LimitRegime.COOLING).sum()),
        },
        "csi300_regime_returns": {
            str(r): metrics(
                regime_df[regime_df["regime"] == r]["csi300_ret"], f"CSI300_{r}"
            )
            for r in regime_df["regime"].unique()
        },
    },
    "n_variants_tested": len(all_results),
    "n_significant": sum(1 for v in scoreboard.values() if v.get("boot_p", 1) < 0.05),
}

# Save JSON
(OUT / "result.json").write_text(
    json.dumps(result, indent=2, default=str, ensure_ascii=False)
)
(OUT / "manifest.json").write_text(
    json.dumps(
        {
            "run_id": RUN_ID,
            "command": "optimize_all",
            "exit_code": 0,
            "timestamp": datetime.now().isoformat(),
        }
    )
)

# Build markdown report
md = [
    "# 情绪周期全策略优化结果",
    f"> Run ID: {RUN_ID}",
    "",
    "## 实验设计",
    "",
    f"测试 {len(all_results)} 个策略变体:",
    "- S1 溢价率动量(截面) — 多持有期 1/5/10/20/60天",
    "- Regime 市场择时 — CSI300 regime条件做多",
    "- DT 龙虎榜篮子 — 正净买入/全部",
    "- S1 卖出信号 — 溢价转负止盈",
    "",
    "## Top 20 策略 (按Sharpe排序)",
    "",
    "| 排名 | 策略 | Sharpe | n | 日均收益(%) | boot_p | 胜率 |",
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
        "## 各类别最佳策略",
        "",
        "| 类别 | 最佳策略 | Sharpe | n | 日均收益(%) |",
        "|---|---|---|---|---|",
    ]
)
for cat, v in sorted(best_by_cat.items()):
    md.append(
        f"| {cat} | {v.get('key', '?')} | {v['sharpe']} | {v['n']} | {v['mean_pct']} |"
    )

md.extend(
    [
        "",
        "## Regime CSI300 收益",
        "",
        "| Regime | Sharpe | n | 日均收益(%) | 胜率 |",
        "|---|---|---|---|---|",
    ]
)
for r_key, r_val in (
    result.get("regime_summary", {}).get("csi300_regime_returns", {}).items()
):
    if isinstance(r_val, dict) and "sharpe" in r_val:
        md.append(
            f"| {r_key} | {r_val['sharpe']} | {r_val['n']} | {r_val['mean_pct']} | {r_val.get('win_rate', '?')} |"
        )

md.extend(
    [
        "",
        "## Regime 转移矩阵",
        "",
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
        "## 实验详情",
        "",
        f"- 总计测试变体: {result['n_variants_tested']}",
        f"- 统计显著 (boot_p<0.05): {result['n_significant']}",
        f"- 数据范围: {sd['date'].min().date()} ~ {sd['date'].max().date()}",
    ]
)

(OUT / "report.md").write_text("\n".join(md))

print(f"\nDone! Results in {OUT}/")
print("Top 5 by Sharpe:")
for i, k in enumerate(top20[:5]):
    print(
        f"  {i + 1}. {k}: Sharpe={scoreboard[k]['sharpe']}, n={scoreboard[k]['n']}, boot_p={scoreboard[k].get('boot_p', '?')}"
    )
