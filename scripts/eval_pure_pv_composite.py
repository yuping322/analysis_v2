#!/usr/bin/env python3
"""Pure price-volume composite: ens_equal stripped of champion/financial deps.
Computes volume_1m, cap_signal, lq_amihud, price_1m from raw market data.
Runs 2-year IC validation.

Usage:  uv run python3 scripts/eval_pure_pv_composite.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUTPUT_DIR = ROOT / "data_cache/temp/evaluation/pure_pv_composite"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

START = "2024-07-01"
END = "2026-07-03"
LOOKBACK = 21  # 1 month lookback for rolling computations


def load_market_data(market_dir, valu_dir, start, end):
    t0 = time.time()
    s_dt, e_dt = pd.Timestamp(start), pd.Timestamp(end)
    fields_mkt = {"close", "volume", "amount"}
    out = {}
    for name, src_dir, fields in [
        ("market", market_dir, fields_mkt),
        (
            "valuation",
            valu_dir,
            {"circulating_market_cap", "market_cap", "turnover_ratio"},
        ),
    ]:
        all_dfs = []
        for dp in sorted(src_dir.glob("date=*")):
            dt_str = dp.name.replace("date=", "")
            dt = pd.Timestamp(dt_str)
            if dt < s_dt or dt > e_dt:
                continue
            f = dp / "data.parquet"
            if not f.exists():
                continue
            try:
                df = pd.read_parquet(f, columns=["symbol", *list(fields)])
            except Exception:
                continue
            df["date"] = dt_str
            df["symbol"] = df["symbol"].str.strip().str.lower()
            all_dfs.append(df)
        out[name] = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
        print(
            f"  {name}: {len(out[name]):,} rows ({time.time() - t0:.1f}s)",
            file=sys.stderr,
        )
    return out["market"], out["valuation"]


def compute_factors(market, valu):
    """Compute pure price-volume factor signals using proven approach."""
    t0 = time.time()
    # Sort data
    market = market.sort_values(["symbol", "date"]).copy()
    valu = valu.sort_values(["symbol", "date"]).copy()

    # Compute returns per symbol
    market["ret"] = market.groupby("symbol")["close"].pct_change()

    # price_1m: 21-day momentum
    market["price_1m"] = market.groupby("symbol")["close"].pct_change(LOOKBACK)

    # dollar_vol for Amihud
    market["dollar_vol"] = market["volume"].astype(float) * market["close"].astype(
        float
    )

    # lq_amihud: sqrt(|ret| / dollar_vol)
    market["lq_amihud"] = np.sqrt(market["ret"].abs() / (market["dollar_vol"] + 1))

    # volume_1m: 21d rolling avg volume, multiply by -1 (low vol = good)
    # GroupBy rolling on sorted data
    vol_roll = market.groupby("symbol")["volume"].transform(
        lambda x: x.rolling(LOOKBACK, min_periods=10).mean()
    )
    market["volume_1m"] = -vol_roll.astype(float)

    # Pivot to date x symbol panels
    print("  Pivoting...", file=sys.stderr)
    vol_panel = market.pivot_table(
        index="date", columns="symbol", values="volume_1m", aggfunc="first"
    )
    mom_panel = market.pivot_table(
        index="date", columns="symbol", values="price_1m", aggfunc="first"
    )
    ami_panel = market.pivot_table(
        index="date", columns="symbol", values="lq_amihud", aggfunc="first"
    )

    # Cross-sectional z-score each
    def cs_z(panel):
        return (
            panel.sub(panel.mean(axis=1), axis=0)
            .div(panel.std(axis=1) + 1e-10, axis=0)
            .clip(-5, 5)
        )

    # Cap signal from valuation (small cap = good)
    valu_pivot = valu.pivot_table(
        index="date", columns="symbol", values="circulating_market_cap", aggfunc="first"
    )
    cap_log = np.log(valu_pivot.replace(0, np.nan).clip(lower=1))
    cap_z = -1 * cap_log.sub(cap_log.mean(axis=1), axis=0).div(
        cap_log.std(axis=1) + 1e-10, axis=0
    )

    signals = {
        "volume_1m": cs_z(vol_panel),
        "price_1m": cs_z(mom_panel),
        "lq_amihud": cs_z(ami_panel),
        "cap_signal": cs_z(cap_z),
    }

    print(f"  Factors computed ({time.time() - t0:.1f}s)", file=sys.stderr)
    for name, s in signals.items():
        print(
            f"    {name}: {s.shape}  dates={len(s)}  stocks={s.shape[1]}",
            file=sys.stderr,
        )

    # Equal-weighted composite on common dates/symbols
    common_dates = sorted(set.intersection(*[set(s.index) for s in signals.values()]))
    common_symbols = list(set.intersection(*[set(s.columns) for s in signals.values()]))
    common_dates = [d for d in common_dates if d in signals["volume_1m"].index]

    aligned = {
        name: s.reindex(index=common_dates, columns=common_symbols)
        for name, s in signals.items()
    }
    composite = pd.concat(aligned.values()).groupby(level=0).mean()

    # Returns
    close_panel = market.pivot_table(
        index="date", columns="symbol", values="close", aggfunc="last"
    )
    close_panel = close_panel.reindex(
        columns=common_symbols, index=common_dates
    ).astype(float)
    returns = close_panel.pct_change().shift(-1)

    print(
        f"  Composite: {composite.shape}, Returns: {returns.shape} ({time.time() - t0:.1f}s)",
        file=sys.stderr,
    )
    return composite, returns, signals


def main():
    t0 = time.time()
    print(f"[1/3] Loading market data {START} → {END}...", file=sys.stderr)
    MARKET_DIR = ROOT / "data_cache/market_data/daily/stock_daily"
    VALU_DIR = ROOT / "data_cache/market_data/daily/stock_valuation"
    market, valu = load_market_data(MARKET_DIR, VALU_DIR, START, END)
    if market.empty:
        print("FATAL: No market data", file=sys.stderr)
        return 1
    print("[2/3] Computing factors...", file=sys.stderr)
    composite, returns, signals = compute_factors(market, valu)
    if composite.empty:
        print("FATAL: Empty composite", file=sys.stderr)
        return 1

    print("[3/3] Running IC evaluation...", file=sys.stderr)
    from analysis_v2.evaluation.unified import FactorEval

    eval_obj = FactorEval()
    ic = eval_obj.ic(composite, returns)
    summary = eval_obj.ic_summary(ic)

    print(f"\n{'=' * 50}", file=sys.stderr)
    print("PURE PRICE-VOLUME COMPOSITE IC RESULTS", file=sys.stderr)
    print(f"{'=' * 50}", file=sys.stderr)
    print(f"  Period: {START} → {END}", file=sys.stderr)
    print(f"  N dates: {len(composite)}", file=sys.stderr)
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}", file=sys.stderr)
        elif isinstance(v, np.floating):
            print(f"  {k}: {float(v):.4f}", file=sys.stderr)
        else:
            print(f"  {k}: {v}", file=sys.stderr)
    print("\n  Individual factor ICs:", file=sys.stderr)
    for name, s in signals.items():
        ic_indiv = eval_obj.ic(s, returns)
        summ_indiv = eval_obj.ic_summary(ic_indiv)
        print(
            f"    {name}: IC={summ_indiv['mean_ic']:.4f}  IR={summ_indiv['ir']:.4f}  n={summ_indiv.get('n_obs', len(ic_indiv))}",
            file=sys.stderr,
        )
    print(f"  Total time: {time.time() - t0:.1f}s", file=sys.stderr)

    output = dict(
        summary,
        n_factors=4,
        factors=["volume_1m", "cap_signal", "lq_amihud", "price_1m"],
        start=START,
        end=END,
        n_dates=len(composite),
        elapsed_s=round(time.time() - t0, 1),
    )
    (OUTPUT_DIR / "result.json").write_text(json.dumps(output, indent=2, default=str))
    print(
        json.dumps(
            {
                "status": "ok",
                "mean_ic": float(summary["mean_ic"]),
                "ir": float(summary["ir"]),
                "n_dates": len(composite),
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
