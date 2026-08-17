#!/usr/bin/env python3
"""
Strategy V2 — Best Available 2-Factor Composite
===============================================
Factors: volume_1m (低量) + price_1m (短期动量)
Method:  Equal-weight cross-sectional rank, forward returns (T→T+1)

Bugs fixed (vs previous evaluations):
  1. Symbol casing: LOWER() for table joins (was getting 1d instead of 64d)
  2. Forward returns: LEAD(close)/close-1, not same-day close/pre_close-1
  3. Only verified-signal factors included (liquidity_amihud & volume_ratio_20
     have IC≈0 or negative in forward tests)

Usage:  uv run python scripts/strategy_v2.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
OUTPUT = PROJECT / "data_cache" / "temp" / "research" / "strategy_v2"

START, END = "2026-01-05", "2026-07-01"
RETURNS = str(
    PROJECT / "data_cache/market_data/daily/stock_daily/**/date=2026*/*.parquet"
)
MOMENTUM = str(PROJECT / "data_cache/factors/**/factors_momentum.parquet")


def compute() -> dict:
    con = duckdb.connect()
    print("Loading factors & returns...", flush=True)

    df = con.execute(f"""
        WITH f AS (
            SELECT LOWER(symbol) sym, date::DATE d, volume_1m, price_1m
            FROM read_parquet('{MOMENTUM}', union_by_name=True)
            WHERE volume_1m IS NOT NULL AND price_1m IS NOT NULL
        ), r AS (
            SELECT LOWER(symbol) sym, date::DATE d,
                   LEAD(close,1) OVER (PARTITION BY symbol ORDER BY date::DATE)/close-1 AS ret_fwd
            FROM read_parquet('{RETURNS}', union_by_name=True)
            WHERE close>0
        )
        SELECT f.sym, f.d, f.volume_1m, f.price_1m, r.ret_fwd
        FROM f JOIN r ON f.sym=r.sym AND f.d=r.d
        WHERE f.d>='{START}' AND f.d<='{END}' AND r.ret_fwd IS NOT NULL
    """).fetchdf()
    print(f"  {len(df):,} rows, {df.d.nunique()} dates, {df.sym.nunique()} symbols")

    # Cross-sectional rank
    for c in ["volume_1m", "price_1m"]:
        df[f"{c}_r"] = df.groupby("d")[c].rank(pct=True)
    df["composite"] = (df["volume_1m_r"] + df["price_1m_r"]) / 2

    # IC per date
    def ic_series(g):
        if len(g) < 30:
            return None
        return g["composite"].corr(g["ret_fwd"], "spearman")

    ic = df.groupby("d").apply(ic_series).dropna()
    m_ic, s_ic = ic.mean(), ic.std()
    ir_ic = m_ic / s_ic if s_ic > 0 else 0.0

    # LS quintile returns
    def ls_grp(g):
        if len(g) < 50:
            return None
        g = g.sort_values("composite")
        qs = len(g) // 5
        q1, q5 = g["ret_fwd"].iloc[:qs].mean(), g["ret_fwd"].iloc[-qs:].mean()
        return pd.Series({"q1": q1, "q5": q5, "ls": q5 - q1})

    ls = df.groupby("d").apply(ls_grp).dropna()
    ls_ann = ls["ls"].mean() * 252
    ls_vol = ls["ls"].std() * np.sqrt(252)
    sr = ls_ann / ls_vol if ls_vol > 0 else 0.0
    cum = ls["ls"].cumsum()
    dd = float((cum.cummax() - cum).max())

    results = {
        "strategy": "2-Factor Composite (volume_1m + price_1m)",
        "period": {"start": START, "end": END},
        "n_dates": int(ic.shape[0]),
        "forward_ic": round(float(m_ic), 4),
        "forward_ic_ir": round(float(ir_ic), 3),
        "forward_ic_pos_pct": round(float((ic > 0).mean()), 4),
        "ls_ann_return": round(float(ls_ann), 6),
        "ls_sharpe": round(float(sr), 4),
        "ls_win_rate": round(float((ls["ls"] > 0).mean()), 4),
        "ls_max_dd": round(float(dd), 6),
        "q1_ann_return": round(float(ls["q1"].mean() * 252), 6),
        "q5_ann_return": round(float(ls["q5"].mean() * 252), 6),
    }

    print(f"\n{'=' * 52}")
    print("  Strategy V2 — 2-Factor Composite")
    print(f"{'=' * 52}")
    print(f"  Period:        {START} → {END}")
    print("  Factors:       volume_1m (低量) + price_1m (短期动量)")
    print("  Method:        Equal-weight cross-sectional rank")
    print("  Returns:       Forward (T → T+1)")
    print(f"  Dates:         {results['n_dates']}")
    print(f"\n  {'Metric':<20s} {'Value':>10s}")
    print(f"  {'─' * 20} {'─' * 10}")
    print(f"  {'Forward IC':<20s} {results['forward_ic']:>10.4f}")
    print(f"  {'IC IR':<20s} {results['forward_ic_ir']:>10.3f}")
    print(f"  {'IC > 0':<20s} {results['forward_ic_pos_pct']:>10.1%}")
    print(f"  {'LS Ann Return':<20s} {results['ls_ann_return']:>10.2%}")
    print(f"  {'LS Sharpe':<20s} {results['ls_sharpe']:>10.3f}")
    print(f"  {'LS Win Rate':<20s} {results['ls_win_rate']:>10.1%}")
    print(f"  {'LS Max DD':<20s} {results['ls_max_dd']:>10.2%}")
    print(f"  {'Q1 Ann Return':<20s} {results['q1_ann_return']:>10.2%}")
    print(f"  {'Q5 Ann Return':<20s} {results['q5_ann_return']:>10.2%}")
    print(f"{'=' * 52}\n")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT / "result.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved: {OUTPUT}/result.json")
    con.close()
    return results


if __name__ == "__main__":
    compute()
