#!/usr/bin/env python3
"""
P0: DT Open→Close 可交易性验证 (v3 — symbol fix)
"""

from __future__ import annotations

import json
import math
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
DT_DIR = ROOT / "data_cache" / "market_data" / "daily" / "dragon_tiger"
SD_DIR = ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"
OUT_DIR = (
    ROOT
    / "data_cache"
    / "temp"
    / "research"
    / f"p0_dt_open_close_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

COST_RATE = 0.0015
TOP_N_LIST = [5, 10, 20, 30]


def norm_symbol(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^(sh|sz|bj)", "", s, flags=re.IGNORECASE)
    return re.sub(r"\.[A-Za-z]+$", "", s)


def get_sd_file(sd_date: str) -> Path | None:
    p = SD_DIR / f"date={sd_date}" / "data.parquet"
    return p if p.exists() else None


def load_sd(sd_date: str) -> pd.DataFrame | None:
    f = get_sd_file(sd_date)
    if f is None:
        return None
    try:
        pf = pq.ParquetFile(str(f))
        df = pf.read(columns=["symbol", "open", "close", "pre_close"]).to_pandas()
        df["sym_norm"] = df["symbol"].apply(norm_symbol)
        return df
    except Exception:
        return None


def main():
    t0 = time.time()

    # ── 1. Discover DT & SD dates ──
    print("Scanning DT/SD dates...")
    dt_entries = sorted(DT_DIR.iterdir())
    dt_dates = set()
    for e in dt_entries:
        if e.is_dir() and e.name.startswith("date="):
            dt_dates.add(e.name.replace("date=", ""))

    sd_entries = sorted(SD_DIR.iterdir())
    sd_dates = set()
    for e in sd_entries:
        if e.is_dir() and e.name.startswith("date="):
            sd_dates.add(e.name.replace("date=", ""))

    print(f"  DT: {len(dt_dates)} dates ({min(dt_dates)} → {max(dt_dates)})")
    print(f"  SD: {len(sd_dates)} dates ({min(sd_dates)} → {max(sd_dates)})")

    # ── 2. Build DT→T+1 mapping ──
    print("Building DT→T+1 date mapping...")
    valid_pairs = []
    for dt_date in sorted(dt_dates):
        d = datetime.strptime(dt_date, "%Y-%m-%d")
        for off in range(1, 10):
            cand = (d + timedelta(days=off)).strftime("%Y-%m-%d")
            if cand in sd_dates:
                valid_pairs.append((dt_date, cand))
                break
    print(f"  {len(valid_pairs)} valid T→T+1 pairs")

    # ── 3. Pre-load ALL needed SD files ──
    print("Pre-loading SD files (one-time pass)...")
    needed_sd_dates = set(t1 for _, t1 in valid_pairs)
    sd_cache: dict[str, pd.DataFrame] = {}
    loaded, failed = 0, 0
    for i, sd_date in enumerate(sorted(needed_sd_dates)):
        df = load_sd(sd_date)
        if df is not None:
            sd_cache[sd_date] = df
            loaded += 1
        else:
            failed += 1
        if (i + 1) % 200 == 0:
            print(f"    {i + 1}/{len(needed_sd_dates)} SD files...")
    print(f"  Loaded {loaded}, failed {failed}")

    # ── 4. Run backtest ──
    print("Running backtest...")
    all_trades: list[dict] = []

    for idx, (dt_date, t1_date) in enumerate(valid_pairs):
        # Read DT
        dt_f = DT_DIR / f"date={dt_date}" / "data.parquet"
        if not dt_f.exists():
            continue
        try:
            dt_tbl = pq.read_table(
                str(dt_f), columns=["symbol", "buy_amount", "sell_amount", "net_amount"]
            )
            dt_df = dt_tbl.to_pandas()
        except Exception:
            continue
        if len(dt_df) < 5:
            continue

        # Compute net_ratio
        total_am = dt_df["buy_amount"].abs() + dt_df["sell_amount"].abs()
        total_am = total_am.replace(0, float("nan"))
        dt_df = dt_df.copy()
        dt_df["net_ratio"] = dt_df["net_amount"] / total_am
        dt_df["sym_norm"] = dt_df["symbol"].apply(norm_symbol)
        dt_df = dt_df.dropna(subset=["net_ratio"])
        if len(dt_df) < 5:
            continue

        # Get T+1 SD
        sd_df = sd_cache.get(t1_date)
        if sd_df is None or len(sd_df) < 5:
            continue

        # Merge on normalized symbol
        merged = dt_df.merge(sd_df, on="sym_norm", how="inner", suffixes=("_dt", "_sd"))
        if len(merged) < 1:
            continue

        for top_n in TOP_N_LIST:
            top = merged.nlargest(min(top_n, len(merged)), "net_ratio")
            for _, row in top.iterrows():
                o, c, pc = (
                    float(row["open"]),
                    float(row["close"]),
                    float(row.get("pre_close", 0)),
                )
                limit_up = (o >= pc * 1.095) if pc > 0 else False
                gross_ret = c / o - 1 if o > 0 else 0.0
                net_ret = gross_ret - COST_RATE

                all_trades.append(
                    {
                        "top_n": top_n,
                        "dt_date": dt_date,
                        "t1_date": t1_date,
                        "symbol": str(row["symbol_dt"]),
                        "net_ratio": float(row["net_ratio"]),
                        "open": float(o),
                        "close": float(c),
                        "gross_ret": float(round(gross_ret, 6)),
                        "net_ret": float(round(net_ret, 6)),
                        "limit_up": int(limit_up),
                    }
                )

        if (idx + 1) % 300 == 0:
            print(
                f"    {idx + 1}/{len(valid_pairs)} dates processed ({len(all_trades)} trades)..."
            )

    trades_df = pd.DataFrame(all_trades)
    print(f"  Total trades: {len(trades_df)}")

    # ── 5. Compute metrics per top_n ──
    print("Computing metrics...")
    results = {}

    for top_n in TOP_N_LIST:
        sub = trades_df[trades_df["top_n"] == top_n].copy()
        if len(sub) < 50:
            results[f"top_{top_n}"] = {
                "status": "insufficient_data",
                "n_trades": len(sub),
            }
            continue

        # Dedup: if multiple symbols same day+top_n, keep first
        sub = sub.drop_duplicates(subset=["dt_date", "symbol"], keep="first")

        # Daily portfolio return (equal weight, daily rebalance)
        daily = sub.groupby("dt_date").agg(
            n_trades=("net_ret", "count"),
            n_limit=("limit_up", "sum"),
            mean_ret=("net_ret", "mean"),
        )

        rets = daily["mean_ret"].values
        n_days = len(rets)

        total_ret = float(np.prod(1 + rets) - 1)
        ann_ret = float((1 + total_ret) ** (252 / n_days) - 1) if n_days > 0 else 0
        ann_vol = float(np.std(rets, ddof=1) * math.sqrt(252)) if n_days > 1 else 0
        sharpe = float(ann_ret / ann_vol) if ann_vol > 0 else 0

        cum = np.cumprod(1 + rets)
        rmax = np.maximum.accumulate(cum)
        dd = cum / rmax - 1
        mdd = float(np.min(dd))

        win_rate = float(np.mean(rets > 0))
        limit_pct = float(
            daily["n_limit"].sum() / max(daily["n_trades"].sum(), 1) * 100
        )

        # Yearly breakdown
        yr_daily = daily.copy()
        yr_daily["year"] = yr_daily.index.str[:4]
        yearly = {}
        for yr, grp in yr_daily.groupby("year"):
            yr_rets = grp["mean_ret"].values
            if len(yr_rets) > 1:
                yr_sr = (
                    float(np.mean(yr_rets) / np.std(yr_rets, ddof=1) * math.sqrt(252))
                    if np.std(yr_rets, ddof=1) > 0
                    else 0
                )
                yr_tr = float(np.prod(1 + yr_rets) - 1)
            else:
                yr_sr, yr_tr = 0.0, 0.0
            yearly[yr] = {
                "n_days": len(yr_rets),
                "annual_ret_pct": round(float(yr_tr * 100), 2),
                "sharpe": round(float(yr_sr), 4),
            }

        results[f"top_{top_n}"] = {
            "status": "ok",
            "n_days": int(n_days),
            "n_trades": len(sub),
            "total_return_pct": round(float(total_ret * 100), 2),
            "annual_return_pct": round(float(ann_ret * 100), 2),
            "annual_vol_pct": round(float(ann_vol * 100), 2),
            "sharpe": round(float(sharpe), 4),
            "max_drawdown_pct": round(float(mdd * 100), 2),
            "win_rate_pct": round(float(win_rate * 100), 2),
            "calmar": round(float(ann_ret / abs(mdd)), 4) if abs(mdd) > 0 else 0,
            "limit_up_at_open_pct": round(float(limit_pct), 2),
            "avg_daily_trades": round(float(daily["n_trades"].mean()), 1),
            "yearly": yearly,
        }

    elapsed = time.time() - t0

    # ── Print summary ──
    print(f"\n{'=' * 68}")
    print("  P0: DT Open→Close 可交易性验证 — 结果总结")
    print(f"{'=' * 68}")
    print(
        f"  耗时: {elapsed:.1f}s  | 有效日对: {len(valid_pairs)}  | 总交易: {len(trades_df)}"
    )
    print(
        f"\n  {'Top N':>7} | {'Sharpe':>8} | {'AnnRet%':>9} | {'AnnVol%':>8} | {'MaxDD%':>8} | {'Win%':>6} | {'Calmar':>7} | {'Limit%':>7}"
    )
    print(
        f"  {'-' * 7}-+-{'-' * 8}-+-{'-' * 9}-+-{'-' * 8}-+-{'-' * 8}-+-{'-' * 6}-+-{'-' * 7}-+-{'-' * 7}"
    )
    for tn in TOP_N_LIST:
        r = results[f"top_{tn}"]
        if r["status"] == "ok":
            print(
                f"  {tn:>7} | {r['sharpe']:>8.2f} | {r['annual_return_pct']:>9.2f} | {r['annual_vol_pct']:>8.2f} | {r['max_drawdown_pct']:>8.2f} | {r['win_rate_pct']:>6.2f} | {r['calmar']:>7.2f} | {r['limit_up_at_open_pct']:>7.2f}"
            )
        else:
            print(
                f"  {tn:>7} | {'N/A':>8} | {'N/A':>9} | {'N/A':>8} | {'N/A':>8} | {'N/A':>6} | {'N/A':>7} | {'N/A':>7}"
            )

    # Best by Calmar
    best_tn = min(
        TOP_N_LIST,
        key=lambda n: (
            results.get(f"top_{n}", {}).get("max_drawdown_pct", 999)
            if results.get(f"top_{n}", {}).get("status") == "ok"
            else 999
        ),
    )
    br = results.get(f"top_{best_tn}", {})
    if br.get("status") == "ok" and br.get("yearly"):
        print(f"\n  Top {best_tn} 分年（最佳 Calmar）：")
        print(f"  {'年份':>5} | {'天数':>5} | {'年化%':>6} | {'Sharpe':>8}")
        print(f"  {'-' * 5}-+-{'-' * 5}-+-{'-' * 6}-+-{'-' * 8}")
        for yr in sorted(br["yearly"]):
            yd = br["yearly"][yr]
            print(
                f"  {yr:>5} | {yd['n_days']:>5} | {yd['annual_ret_pct']:>6} | {yd['sharpe']:>8.2f}"
            )

    # ── Save ──
    output = {
        "run_id": OUT_DIR.name,
        "elapsed_sec": round(elapsed, 1),
        "n_dt_dates": len(dt_dates),
        "n_sd_dates": len(sd_dates),
        "n_valid_pairs": len(valid_pairs),
        "parameter": {"cost_rate": COST_RATE, "top_n_list": TOP_N_LIST},
        "results": results,
    }
    with open(OUT_DIR / "result.json", "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    trades_df.to_parquet(OUT_DIR / "trades.parquet", index=False)

    with open(OUT_DIR / "report.md", "w", encoding="utf-8") as f:
        f.write(
            f"# P0: DT Open→Close 可交易性验证\n\n{datetime.now().strftime('%Y-%m-%d %H:%M')} | {elapsed:.1f}s\n\n"
        )
        f.write(f"成本 {COST_RATE * 100:.2f}%（双边），持仓 {TOP_N_LIST}\n\n")
        f.write(
            "| Top N | Sharpe | 年化% | 年化波动% | 最大回撤% | 胜率% | Calmar | 开盘涨停% |\n|---|---|---|---|---|---|---|---|\n"
        )
        for tn in TOP_N_LIST:
            r = results[f"top_{tn}"]
            if r["status"] == "ok":
                f.write(
                    f"| {tn} | {r['sharpe']} | {r['annual_return_pct']} | {r['annual_vol_pct']} | {r['max_drawdown_pct']} | {r['win_rate_pct']} | {r['calmar']} | {r['limit_up_at_open_pct']} |\n"
                )
            else:
                f.write(f"| {tn} | N/A | N/A | N/A | N/A | N/A | N/A | N/A |\n")
        for tn in TOP_N_LIST:
            r = results.get(f"top_{tn}", {})
            if r.get("status") == "ok" and r.get("yearly"):
                f.write(
                    f"\n### Top {tn} 分年\n\n| 年份 | 天数 | 年化% | Sharpe |\n|---|---|---|---|\n"
                )
                for yr in sorted(r["yearly"]):
                    yd = r["yearly"][yr]
                    f.write(
                        f"| {yr} | {yd['n_days']} | {yd['annual_ret_pct']} | {yd['sharpe']} |\n"
                    )

    with open(OUT_DIR / "manifest.json", "w") as f:
        json.dump(
            {
                "run_id": OUT_DIR.name,
                "command": "scripts/p0_dt_open_close.py",
                "exit_code": 0,
                "timestamp": datetime.now().isoformat(),
                "elapsed_sec": round(elapsed, 1),
            },
            f,
            indent=2,
        )

    print(f"\n  → {OUT_DIR}")
    print(f"  Done in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
