#!/usr/bin/env python3
"""
Strategy V2 — Clean factor IC evaluation script
===============================================
Fixes applied:
  1. Symbol casing: LOWER(symbol) for JOIN compatibility
  2. Forward returns: factor T → return T→T+1
  3. Data corruption: SUE dropped (factors_financial: only 1 symbol)

Usage:
    uv run python scripts/strategy_v2_clean.py
"""

import json
from pathlib import Path

import duckdb
import pandas as pd

START, END = "2026-01-05", "2026-07-01"
RETURNS = "data_cache/market_data/daily/stock_daily/**/date=2026*/*.parquet"
MOMENTUM = "data_cache/factors/**/factors_momentum.parquet"
VOLUME = "data_cache/factors/**/factors_volume.parquet"


def load_and_eval(con, start, end):
    q = f"""
    WITH f_mom AS (
        SELECT LOWER(symbol) sym, date::DATE d, volume_1m, price_1m
        FROM read_parquet('{MOMENTUM}', union_by_name=True)
        WHERE volume_1m IS NOT NULL
    ), r AS (
        SELECT LOWER(symbol) sym, date::DATE d,
               close/pre_close-1 ret_today,
               LEAD(close,1) OVER (PARTITION BY symbol ORDER BY date::DATE)/close-1 ret_fwd
        FROM read_parquet('{RETURNS}', union_by_name=True)
        WHERE close>0 AND pre_close>0
    )
    SELECT f.sym, f.d, f.volume_1m, f.price_1m, r.ret_fwd, r.ret_today
    FROM f_mom f JOIN r ON f.sym=r.sym AND f.d=r.d
    WHERE f.d>='{start}' AND f.d<='{end}'
      AND r.ret_fwd IS NOT NULL
    """
    return con.execute(q).fetchdf()


con = duckdb.connect()
df = load_and_eval(con, START, END)
print(f"Loaded {len(df)} rows, {df.d.nunique()} dates, {df.sym.nunique()} symbols")

# Cross-sectional rank
for c in ["volume_1m", "price_1m"]:
    df[f"{c}_r"] = df.groupby("d")[c].rank(pct=True)
df["composite"] = (df["volume_1m_r"] + df["price_1m_r"]) / 2


# Forward IC
def ic_fn(g):
    if len(g) < 50:
        return None
    return pd.Series({"ic": g["composite"].corr(g["ret_fwd"], "spearman")})


ic = df.groupby("d").apply(ic_fn).dropna()
m, s = ic.ic.mean(), ic.ic.std()
results = {
    "mean_ic": round(m, 4),
    "ic_ir": round(m / s, 3) if s > 0 else 0,
    "ic_pos_pct": round((ic.ic > 0).mean(), 4),
    "n_dates": len(ic),
}
print(
    f"Forward IC: {results['mean_ic']:.4f}, IR: {results['ic_ir']:.3f}, >0: {results['ic_pos_pct']:.0%}"
)

# Save
out = Path("data_cache/temp/research/strategy_v2_clean")
out.mkdir(parents=True, exist_ok=True)
with open(out / "result.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"Saved to {out}/")
