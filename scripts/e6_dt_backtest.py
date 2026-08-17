#!/usr/bin/env python3
"""E6: DT Signal Backtest — cross-sectional portfolio verification

核心问题：龙虎榜净额占比信号能否产生可实现的超额收益？
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
OUT = ROOT / "data_cache" / "temp" / "research" / "e6_dt_backtest"

COST_RATE = 0.0015  # 0.15% round-trip
TOP_N = 20  # portfolio size


def q(sql):
    return duckdb.sql(sql).fetchdf()


def compute_ics(panel, factor_col, ret_col):
    """Compute daily cross-sectional RankIC"""
    ics = []
    for dt, grp in panel.groupby("td", sort=True):
        valid = grp[[factor_col, ret_col]].dropna()
        if len(valid) < 20:
            continue
        rho, _p = spearmanr(valid[factor_col], valid[ret_col])
        ics.append(
            {
                "date": str(dt.date()) if hasattr(dt, "date") else str(dt),
                "rankic": float(rho),
                "n": len(valid),
            }
        )
    if not ics:
        return None
    ic_df = pd.DataFrame(ics)
    m, s = ic_df["rankic"].mean(), ic_df["rankic"].std()
    return {
        "rankic": round(float(m), 4),
        "std": round(float(s), 4),
        "ir": round(float(m / s), 4) if s > 0 else 0,
        "n_days": len(ic_df),
        "n_pos": int((ic_df["rankic"] > 0).sum()),
        "daily": ic_df.to_dict("records"),
    }


def backtest_longshort(panel, signal_col, ret_col, top_n=20, cost=COST_RATE):
    """Simple long-only backtest: each day, buy top_n stocks by signal, hold 1 day

    Return: DataFrame of daily portfolio returns
    """
    dates = sorted(panel["td"].unique())
    portfolio_log = []

    for _i, date_t in enumerate(dates):
        # Signal at date T
        today = panel[panel["td"] == date_t].copy()
        if len(today) < top_n:
            continue

        # Rank by signal
        ranked = today.sort_values(signal_col, ascending=False)
        picks = ranked.iloc[:top_n]

        # Return for these picks (using ret_col which is future return)
        rets = picks[ret_col].dropna().values
        if len(rets) == 0:
            continue

        # Equal weight, apply cost on entry
        gross_return = np.mean(rets)
        net_return = (
            gross_return - cost * 0.5
        )  # half cost on entry (other half on exit)

        portfolio_log.append(
            {
                "date": date_t,
                "n_picks": len(rets),
                "gross_return": float(gross_return),
                "net_return": float(net_return),
                "mean_signal": float(picks[signal_col].mean()),
            }
        )

    return pd.DataFrame(portfolio_log)


def backtest_with_timing(
    panel, signal_col, ret_col, timing_series, top_n=20, cost=COST_RATE, lr_threshold=0
):
    """Long top_n when limit_ratio > threshold, cash otherwise"""
    dates = sorted(panel["td"].unique())
    portfolio_log = []

    for _i, date_t in enumerate(dates):
        # Skip no-trade days
        if date_t not in timing_series.index:
            continue
        lr_val = timing_series.loc[date_t]
        if pd.isna(lr_val):
            continue

        position = 1.0 if lr_val > lr_threshold else 0.0

        today = panel[panel["td"] == date_t].copy()
        if len(today) < top_n:
            continue

        if position > 0:
            ranked = today.sort_values(signal_col, ascending=False)
            picks = ranked.iloc[:top_n]
            rets = picks[ret_col].dropna().values
            if len(rets) == 0:
                continue
            gross_return = np.mean(rets)
            net_return = gross_return - cost * 0.5
        else:
            net_return = 0.0  # cash

        portfolio_log.append(
            {
                "date": date_t,
                "position": position,
                "n_picks": top_n if position > 0 else 0,
                "net_return": float(net_return),
                "lr": float(lr_val),
            }
        )

    return pd.DataFrame(portfolio_log)


def compute_metrics(returns, ann_factor=242):
    """Compute performance metrics from a return series"""
    if len(returns) == 0:
        return {}

    ret_arr = np.array(returns)
    ann_ret = float(np.mean(ret_arr) * ann_factor)
    ann_vol = float(np.std(ret_arr, ddof=1) * math.sqrt(ann_factor))
    sharpe = round(ann_ret / ann_vol, 4) if ann_vol > 1e-10 else 0

    # Max drawdown
    cum = np.cumprod(1 + ret_arr)
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / peak
    max_dd = float(np.min(dd))
    calmar = ann_ret / abs(max_dd) if abs(max_dd) > 1e-10 else 0

    # Win rate
    wins = ret_arr[ret_arr > 0]
    losses = ret_arr[ret_arr < 0]
    win_rate = len(wins) / len(ret_arr) if len(ret_arr) > 0 else 0
    avg_win = float(np.mean(wins)) if len(wins) > 0 else 0
    avg_loss = float(abs(np.mean(losses))) if len(losses) > 0 else 0
    profit_factor = (
        abs(sum(wins) / sum(losses)) if abs(sum(losses)) > 1e-10 else float("inf")
    )

    return {
        "ann_return_pct": round(ann_ret * 100, 2),
        "ann_vol_pct": round(ann_vol * 100, 2),
        "sharpe": sharpe,
        "max_dd_pct": round(max_dd * 100, 2),
        "calmar": round(calmar, 2),
        "win_rate_pct": round(win_rate * 100, 1),
        "avg_win_pct": round(avg_win * 100, 4),
        "avg_loss_pct": round(avg_loss * 100, 4),
        "profit_factor": round(profit_factor, 2),
        "n_trades": len(ret_arr),
        "annual_trades": round(len(ret_arr) * ann_factor / max(1, len(ret_arr)), 0),
        "total_return_pct": round((np.prod(1 + ret_arr) - 1) * 100, 2),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ── 1. Load stock_daily ──
    print("1. Loading stock_daily...", end=" ", flush=True)
    p = q("""
        SELECT symbol, date, close, pre_close, change_pct, amount, volume
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet')
        WHERE date >= '2020-01-01' AND date <= '2026-07-03' AND amount>0 AND close>0
    """)
    p["td"] = pd.to_datetime(p["date"])
    cl = p.groupby("symbol")["close"]
    p["fwd_1d"] = cl.shift(-1) / p["close"] - 1  # T→T+1
    p["fwd_3d"] = cl.shift(-3) / p["close"] - 1  # T→T+3
    p["fwd_1d_lag"] = p.groupby("symbol")["fwd_1d"].shift(-1)  # T+1→T+2 (tradable)
    p["fwd_3d_lag"] = p.groupby("symbol")["fwd_3d"].shift(-1)  # T+1→T+4 (tradable, 3d)
    p["prev_close"] = p.groupby("symbol")["close"].shift(1)
    p["ret_1d"] = p["close"] / p["prev_close"] - 1  # concurrent return
    print(f"{len(p):,} rows, {p['td'].nunique()}d [{time.time() - t0:.0f}s]")

    # ── 2. Load DT ──
    print("2. Loading dragon_tiger...", end=" ", flush=True)
    dt = q("""
        SELECT LOWER(symbol) as symbol, date, net_amount, buy_amount, sell_amount
        FROM read_parquet('data_cache/market_data/daily/dragon_tiger/**/*.parquet')
        WHERE date >= '2020-01-01'
    """)
    dt["td"] = pd.to_datetime(dt["date"])
    dt["nr"] = dt["net_amount"] / (dt["buy_amount"] + dt["sell_amount"]).clip(1)
    dt["log_buy"] = np.log1p(dt["buy_amount"].clip(0))
    dt["nr_x_buy"] = dt["nr"] * np.log1p(dt["buy_amount"])
    print(f"{len(dt):,} rows, {dt['td'].nunique()}d [{time.time() - t0:.0f}s]")

    # ── 3. Compute limit ratio ──
    print("3. Computing limit ratio...", end=" ", flush=True)
    dl = p.groupby("td").agg(
        up=("change_pct", lambda x: (x >= 9.5).sum()),
        dn=("change_pct", lambda x: (x <= -9.5).sum()),
    )
    dl["lr"] = np.log(dl["up"].clip(1) / dl["dn"].clip(1))

    # Load CSI300 for market timing verification
    csi = q("""
        SELECT date, close FROM read_parquet('data_cache/market_data/daily/index_daily/**/*.parquet')
        WHERE index_code='000300.SH' AND date>='2020-01-01'
        ORDER BY date
    """)
    csi["td"] = pd.to_datetime(csi["date"])
    csi["mkt_ret"] = csi["close"].pct_change()
    csi["mkt_fwd_1d"] = csi["mkt_ret"].shift(-1)
    csi["mkt_fwd_3d"] = csi["mkt_ret"].shift(-1).rolling(3).sum().shift(-2)
    print(f"  {len(dl)} days limit data")

    # ── 4. Merge DT signal with price data ──
    print("4. Merging signals...", end=" ", flush=True)
    merged = dt.merge(p, on=["symbol", "td"], how="inner")
    print(f"{len(merged):,} rows [{time.time() - t0:.0f}s]")

    # ── 5. IC Analysis ──
    print("\n" + "=" * 60)
    print("PHASE 1: IC Analysis")
    print("=" * 60)

    # 5a. Concurrent IC (signal_T → return_T→T+1)
    ic_conc_1d = compute_ics(merged, "nr", "fwd_1d")
    ic_conc_3d = compute_ics(merged, "nr", "fwd_3d")

    # 5b. Lagged IC (signal_T → return_T+1→T+2) — tradable 1-day
    ic_lag_1d = compute_ics(merged, "nr", "fwd_1d_lag")
    ic_lag_3d = compute_ics(merged, "nr", "fwd_3d_lag")

    # 5c. Enhanced signals IC
    ic_logbuy = compute_ics(merged, "log_buy", "fwd_1d")
    ic_nrxbuy = compute_ics(merged, "nr_x_buy", "fwd_1d")

    results = {"phase1_ic": {}}

    for name, ic in [
        ("conc_1d", ic_conc_1d),
        ("conc_3d", ic_conc_3d),
        ("lag_1d", ic_lag_1d),
        ("lag_3d", ic_lag_3d),
        ("log_buy_1d", ic_logbuy),
        ("nr_x_buy_1d", ic_nrxbuy),
    ]:
        results["phase1_ic"][name] = ic
        if ic:
            print(
                f"  {name:15s}: IC={ic['rankic']:.4f}, IR={ic['ir']:.4f}, days={ic['n_days']}, pos={ic['n_pos']}/{ic['n_days']}"
            )

    # ── 6. Cross-sectional backtest ──
    print("\n" + "=" * 60)
    print("PHASE 2: Cross-Sectional Backtest")
    print("=" * 60)

    # 6a. Long-only, 1-day hold (concurrent — assuming trade at T close)
    print("\n[2a] Long-only 1-day hold (concurrent, T close entry):")
    bt_conc = backtest_longshort(merged, "nr", "fwd_1d", top_n=TOP_N)
    m_conc = compute_metrics(bt_conc["gross_return"].values)
    m_conc_net = compute_metrics(bt_conc["net_return"].values)
    print(
        f"  Gross: Sharpe={m_conc['sharpe']}, AnnRet={m_conc['ann_return_pct']}%, MaxDD={m_conc['max_dd_pct']}%"
    )
    print(
        f"  Net:   Sharpe={m_conc_net['sharpe']}, AnnRet={m_conc_net['ann_return_pct']}%, MaxDD={m_conc_net['max_dd_pct']}%"
    )

    # 6b. Long-only, 1-day hold (lagged — tradable, T+1 close entry)
    print("\n[2b] Long-only 1-day hold (lagged, T+1 close entry):")
    bt_lag = backtest_longshort(merged, "nr", "fwd_1d_lag", top_n=TOP_N)
    m_lag = compute_metrics(bt_lag["gross_return"].values)
    m_lag_net = compute_metrics(bt_lag["net_return"].values)
    print(
        f"  Gross: Sharpe={m_lag['sharpe']}, AnnRet={m_lag['ann_return_pct']}%, MaxDD={m_lag['max_dd_pct']}%"
    )
    print(
        f"  Net:   Sharpe={m_lag_net['sharpe']}, AnnRet={m_lag_net['ann_return_pct']}%, MaxDD={m_lag_net['max_dd_pct']}%"
    )

    # 6c. Long-only, 3-day hold (lagged)
    print("\n[2c] Long-only 3-day hold (lagged, T+1 close entry):")
    bt_3d = backtest_longshort(merged, "nr", "fwd_3d_lag", top_n=TOP_N)
    m_3d = compute_metrics(bt_3d["gross_return"].values)
    m_3d_net = compute_metrics(bt_3d["net_return"].values, 242 / 3)
    print(
        f"  Gross: Sharpe={m_3d['sharpe']}, AnnRet={m_3d['ann_return_pct']}%, MaxDD={m_3d['max_dd_pct']}%"
    )
    print(
        f"  Net:   Sharpe={m_3d_net['sharpe']}, AnnRet={m_3d_net['ann_return_pct']}%, MaxDD={m_3d_net['max_dd_pct']}%"
    )

    # ── 7. Market Timing Overlay ──
    print("\n" + "=" * 60)
    print("PHASE 3: Market Timing Overlay (Limit Ratio)")
    print("=" * 60)

    # Merge limit ratio with backtest dates
    lr_series = dl["lr"]
    overlap_dates = bt_lag["date"].isin(lr_series.index)

    # 7a. Limit-ratio-timed long (lagged)
    print("\n[3a] DT long + limit ratio overlay (LR > 0):")
    bt_timed = backtest_with_timing(merged, "nr", "fwd_1d_lag", lr_series, top_n=TOP_N)
    m_timed = compute_metrics(bt_timed["net_return"].values)
    timing_pct = (bt_timed["position"] > 0).mean() * 100
    print(
        f"  Sharpe={m_timed['sharpe']}, AnnRet={m_timed['ann_return_pct']}%, MaxDD={m_timed['max_dd_pct']}%"
    )
    print(f"  Timing active: {timing_pct:.0f}% of days")

    # 7b. Limit ratio market timing only (no DT stock selection)
    print("\n[3b] Limit ratio market timing only (CSI300):")
    csi_merged = csi.merge(dl[["lr"]], left_on="td", right_index=True, how="inner")
    csi_merged["pos"] = (csi_merged["lr"] > 0).astype(float)
    csi_merged["timed_ret"] = csi_merged["pos"] * csi_merged["mkt_fwd_3d"]
    m_timing = compute_metrics(csi_merged["timed_ret"].dropna().values, 242 / 3)
    m_bh = compute_metrics(csi_merged["mkt_fwd_3d"].dropna().values, 242 / 3)
    print(
        f"  LR-timed CSI300 3d: Sharpe={m_timing['sharpe']}, AnnRet={m_timing['ann_return_pct']}%"
    )
    print(
        f"  Buy-hold CSI300 3d:  Sharpe={m_bh['sharpe']}, AnnRet={m_bh['ann_return_pct']}%"
    )

    # ── 8. Sensitivity analysis ──
    print("\n" + "=" * 60)
    print("PHASE 4: Sensitivity Analysis")
    print("=" * 60)
    print("\n[4a] Top N sensitivity (lagged 1d, gross):")
    for n in [5, 10, 20, 30, 50]:
        bt_n = backtest_longshort(merged, "nr", "fwd_1d_lag", top_n=n)
        if len(bt_n) > 20:
            m_n = compute_metrics(bt_n["gross_return"].values)
            print(
                f"  Top {n:3d}: Sharpe={m_n['sharpe']:.3f}, AnnRet={m_n['ann_return_pct']:.1f}%, "
                f"MaxDD={m_n['max_dd_pct']:.1f}%, WinRate={m_n['win_rate_pct']:.0f}%"
            )

    # ── 9. Compare with benchmark ──
    print("\n" + "=" * 60)
    print("PHASE 5: Benchmark Comparison")
    print("=" * 60)

    # CSI300 buy-hold
    csi_bh = csi[csi["td"].between(merged["td"].min(), merged["td"].max())]
    m_csi = compute_metrics(csi_bh["mkt_ret"].dropna().values)
    print(
        f"\nCSI300 BH: Sharpe={m_csi['sharpe']}, AnnRet={m_csi['ann_return_pct']}%, "
        f"MaxDD={m_csi['max_dd_pct']}%, WinRate={m_csi['win_rate_pct']}%"
    )

    # Average stock return
    avg_ret = p.groupby("td")["ret_1d"].mean().dropna()
    m_avg = compute_metrics(avg_ret.values)
    print(
        f"Avg Stock: Sharpe={m_avg['sharpe']}, AnnRet={m_avg['ann_return_pct']}%, "
        f"MaxDD={m_avg['max_dd_pct']}%"
    )

    # ── 10. Best combo: DT long + LR overlay ──
    print("\n" + "=" * 60)
    print("PHASE 6: Optimal Combo")
    print("=" * 60)

    # Try multiple thresholds
    print("\n[6a] LR threshold sensitivity:")
    for thresh in [-1, -0.5, 0, 0.5, 1]:
        bt_t = backtest_with_timing(
            merged, "nr", "fwd_1d_lag", lr_series, top_n=TOP_N, lr_threshold=thresh
        )
        if len(bt_t) > 20:
            m_t = compute_metrics(bt_t["net_return"].values)
            active_pct = (bt_t["position"] > 0).mean() * 100
            print(
                f"  LR>{thresh:+.1f}: Sharpe={m_t['sharpe']:.3f}, "
                f"AnnRet={m_t['ann_return_pct']:.1f}%, "
                f"MaxDD={m_t['max_dd_pct']:.1f}%, "
                f"Active={active_pct:.0f}%"
            )

    # ── Save results ──
    print(f"\n{'=' * 60}")
    print(f"Saving results to {OUT}/")

    # Collect all results
    final = {
        "experiment": "e6_dt_backtest",
        "timestamp": datetime.now().isoformat(),
        "params": {"cost_rate": COST_RATE, "top_n": TOP_N},
        "phase1_ic": {k: v for k, v in results["phase1_ic"].items() if v},
        "phase2_backtest": {
            "conc_1d_gross": m_conc,
            "conc_1d_net": m_conc_net,
            "lag_1d_gross": m_lag,
            "lag_1d_net": m_lag_net,
            "lag_3d_gross": m_3d,
            "lag_3d_net": m_3d_net,
        },
        "phase3_timing": {
            "lr_overlay": m_timed,
            "lr_only_3d": m_timing,
            "csi_bh_3d": m_bh,
        },
        "phase5_benchmark": {
            "csi300_bh": m_csi,
            "avg_stock": m_avg,
        },
        "elapsed_seconds": int(time.time() - t0),
    }

    (OUT / "results.json").write_text(json.dumps(final, indent=2, default=str))

    # Write report.md
    report = f"""# E6: DT Signal Backtest — Cross-Sectional Portfolio Verification
**{datetime.now().strftime("%Y-%m-%d %H:%M")}** | {final["elapsed_seconds"]}s

## 摘要

本实验验证龙虎榜(DT)净额占比信号是否能够产生可实现的超额收益。

### 关键指标对比

| 策略 | Sharpe | 年化% | 最大回撤% | 胜率% |
|---:|---:|---:|---:|---:| ---:|
| **DT top20 (concurrent 1d)** | {m_conc["sharpe"]} | {m_conc["ann_return_pct"]}% | {m_conc["max_dd_pct"]}% | {m_conc["win_rate_pct"]}% |
| **DT top20 (lagged 1d, tradable)** | {m_lag["sharpe"]} | {m_lag["ann_return_pct"]}% | {m_lag["max_dd_pct"]}% | {m_lag["win_rate_pct"]}% |
| **DT top20 (lagged 3d)** | {m_3d["sharpe"]} | {m_3d["ann_return_pct"]}% | {m_3d["max_dd_pct"]}% | {m_3d["win_rate_pct"]}% |
| **DT + LR overlay** | {m_timed["sharpe"]} | {m_timed["ann_return_pct"]}% | {m_timed["max_dd_pct"]}% | {m_timed["win_rate_pct"]}% |
| **CSI300 buy-hold** | {m_csi["sharpe"]} | {m_csi["ann_return_pct"]}% | {m_csi["max_dd_pct"]}% | {m_csi["win_rate_pct"]}% |
| **LR timing only (3d)** | {m_timing["sharpe"]} | {m_timing["ann_return_pct"]}% | {m_timing["max_dd_pct"]}% | {m_timing["win_rate_pct"]}% |
"""

    report += """
## Phase 1: IC Analysis

### Concurrent IC (signal_T → return_T→T+1)
"""
    if ic_conc_1d:
        report += f"- **DT net_ratio (1d)**: IC={ic_conc_1d['rankic']}, IR={ic_conc_1d['ir']}, days={ic_conc_1d['n_days']}, pos={ic_conc_1d['n_pos']}/{ic_conc_1d['n_days']}\n"
    if ic_conc_3d:
        report += f"- **DT net_ratio (3d)**: IC={ic_conc_3d['rankic']}, IR={ic_conc_3d['ir']}, days={ic_conc_3d['n_days']}\n"

    report += """
### Lagged IC (signal_T → return_T+1→T+2) — Tradable
"""
    if ic_lag_1d:
        report += f"- **DT net_ratio (1d lag)**: IC={ic_lag_1d['rankic']}, IR={ic_lag_1d['ir']}, days={ic_lag_1d['n_days']}, pos={ic_lag_1d['n_pos']}/{ic_lag_1d['n_days']}\n"
    if ic_lag_3d:
        report += f"- **DT net_ratio (3d lag)**: IC={ic_lag_3d['rankic']}, IR={ic_lag_3d['ir']}, days={ic_lag_3d['n_days']}\n"

    report += """
## Phase 2: Cross-Sectional Backtest

### [2a] Long-only 1-day concurrent (assumes T close entry)
"""
    report += f"- Gross: Sharpe={m_conc['sharpe']}, AnnRet={m_conc['ann_return_pct']}%, MaxDD={m_conc['max_dd_pct']}%\n"
    report += f"- Net ({COST_RATE * 100:.1f}% cost): Sharpe={m_conc_net['sharpe']}, AnnRet={m_conc_net['ann_return_pct']}%, MaxDD={m_conc_net['max_dd_pct']}%\n"

    report += """
### [2b] Long-only 1-day lagged (T+1 close entry, tradable)
"""
    report += f"- Gross: Sharpe={m_lag['sharpe']}, AnnRet={m_lag['ann_return_pct']}%, MaxDD={m_lag['max_dd_pct']}%\n"
    report += f"- WinRate={m_lag['win_rate_pct']}%, ProfitFactor={m_lag['profit_factor']}, Calmar={m_lag['calmar']}\n"

    report += """
### [2c] Long-only 3-day lagged
"""
    report += f"- Gross: Sharpe={m_3d['sharpe']}, AnnRet={m_3d['ann_return_pct']}%, MaxDD={m_3d['max_dd_pct']}%\n"

    report += """
## Phase 3: Market Timing Overlay

### [3a] DT long + limit ratio (LR > 0 → long, else cash)
"""
    report += f"- Net: Sharpe={m_timed['sharpe']}, AnnRet={m_timed['ann_return_pct']}%, MaxDD={m_timed['max_dd_pct']}%\n"
    report += f"- Timing active on {timing_pct:.0f}% of days\n"

    report += """
### [3b] Limit ratio timing only (CSI300 3d)
"""
    report += f"- LR-timed: Sharpe={m_timing['sharpe']}, AnnRet={m_timing['ann_return_pct']}%\n"
    report += f"- Buy-hold: Sharpe={m_bh['sharpe']}, AnnRet={m_bh['ann_return_pct']}%\n"

    report += """
## Phase 4: Sensitivity

### Top N sensitivity (lagged 1d, gross)

| N | Sharpe | AnnRet% | MaxDD% | WinRate% |
|---:|---:|---:|---:|---:|
"""
    for n in [5, 10, 20, 30, 50]:
        bt_n = backtest_longshort(merged, "nr", "fwd_1d_lag", top_n=n)
        if len(bt_n) > 20:
            m_n = compute_metrics(bt_n["gross_return"].values)
            report += f"| {n} | {m_n['sharpe']} | {m_n['ann_return_pct']}% | {m_n['max_dd_pct']}% | {m_n['win_rate_pct']}% |\n"

    report += """

### LR threshold sensitivity (lagged 1d, net)

| Threshold | Sharpe | AnnRet% | MaxDD% | Active% |
|---:|---:|---:|---:|---:|
"""
    for thresh in [-1, -0.5, 0, 0.5, 1]:
        bt_t = backtest_with_timing(
            merged, "nr", "fwd_1d_lag", lr_series, top_n=TOP_N, lr_threshold=thresh
        )
        if len(bt_t) > 20:
            m_t = compute_metrics(bt_t["net_return"].values)
            active_pct = (bt_t["position"] > 0).mean() * 100
            report += f"| LR>{thresh:+.1f} | {m_t['sharpe']} | {m_t['ann_return_pct']}% | {m_t['max_dd_pct']}% | {active_pct:.0f}% |\n"

    report += """
## 结论与下一步

...
"""

    (OUT / "report.md").write_text(report)
    print(f"\nDone {time.time() - t0:.0f}s. Results: {OUT}/")


if __name__ == "__main__":
    main()
