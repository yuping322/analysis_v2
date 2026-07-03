"""
Quick inspection: factor values for the last week (6/22-6/30).
Focus on the 4 dimensions + key data quality issues.
"""
from __future__ import annotations

import sys
sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")

import logging
logging.basicConfig(level=logging.WARNING, format="%(message)s")

import numpy as np
import pandas as pd
from pathlib import Path

from analysis_v2.evaluation.statistics.fast_batch_evaluator import load_raw_data, make_factors, _load_cached_factors
from analysis_v2.evaluation.reporting.evaluate_defense_alpha_theme import (
    add_defense_quality, add_vpin_factors, add_sentiment_composite,
    add_blocktrade_factors, add_dragontiger_factors, add_limitup_factors,
    add_liquidity_factors, add_macro_factors, add_sector_rotation_factors,
    add_sector_industry_factors, add_fund_flow_factors, add_dividend_factors,
    add_defense_composite, build_dividend_ttm_panel,
    _load_event_panel, safe_div,
)

CACHE_DIR = "data_cache"
START = "2025-01-01"
END = "2026-06-30"

# Load raw data
print("=" * 60)
print("LOADING RAW DATA")
print("=" * 60)
c, o, h, l, v, a_amt, rets, concurrent_rets, pe, mc = load_raw_data(CACHE_DIR, START, END)
c.index = pd.to_datetime(c.index)
o.index = pd.to_datetime(o.index)
h.index = pd.to_datetime(h.index)
l.index = pd.to_datetime(l.index)
v.index = pd.to_datetime(v.index)
a_amt.index = pd.to_datetime(a_amt.index)
rets.index = pd.to_datetime(rets.index)
if pe is not None:
    pe.index = pd.to_datetime(pe.index)
if mc is not None:
    mc.index = pd.to_datetime(mc.index)

print(f"Close: {c.shape[0]} days × {c.shape[1]} stocks")
print(f"Date range: {c.index[0].strftime('%Y-%m-%d')} → {c.index[-1].strftime('%Y-%m-%d')}")

# Load valuation data as in evaluation script
base = Path(CACHE_DIR) / "market_data" / "daily" / "stock_valuation"
vdirs = sorted([d for d in base.glob("date=*") if d.name.split("=")[1] >= "2025-06-01"]) if base.exists() else []
val_dfs = []
for vd in vdirs:
    date_str = vd.name.split("=")[1]
    for fname in ("data.parquet",):
        fpath = vd / fname
        if fpath.exists():
            try:
                df = pd.read_parquet(fpath)
                df["date"] = date_str
                val_dfs.append(df)
            except:
                pass
            break

pb = ps = pcf = dv_ratio = dv_ttm = turnover_ratio = total_shares = None
if val_dfs:
    val_all = pd.concat(val_dfs, ignore_index=True)
    val_all["symbol"] = val_all["symbol"].str.lower()
    pb = val_all.pivot_table(index="date", columns="symbol", values="pb_ratio", aggfunc="first").sort_index().astype(float)
    pb = pb.pipe(lambda x: x.set_index(pd.to_datetime(x.index))).reindex(index=c.index, columns=c.columns)
    ps = val_all.pivot_table(index="date", columns="symbol", values="ps_ratio", aggfunc="first").sort_index().astype(float)
    ps = ps.pipe(lambda x: x.set_index(pd.to_datetime(x.index))).reindex(index=c.index, columns=c.columns)
    pcf = val_all.pivot_table(index="date", columns="symbol", values="pcf_ratio", aggfunc="first").sort_index().astype(float)
    pcf = pcf.pipe(lambda x: x.set_index(pd.to_datetime(x.index))).reindex(index=c.index, columns=c.columns)
    dv_ratio = val_all.pivot_table(index="date", columns="symbol", values="dv_ratio", aggfunc="first").sort_index().astype(float)
    dv_ratio = dv_ratio.pipe(lambda x: x.set_index(pd.to_datetime(x.index))).reindex(index=c.index, columns=c.columns)
    dv_ttm_orig = val_all.pivot_table(index="date", columns="symbol", values="dv_ttm", aggfunc="first").sort_index().astype(float)
    dv_ttm = dv_ttm_orig.pipe(lambda x: x.set_index(pd.to_datetime(x.index))).reindex(index=c.index, columns=c.columns)
    turnover_ratio = val_all.pivot_table(index="date", columns="symbol", values="turnover_ratio", aggfunc="first").sort_index().astype(float)
    turnover_ratio = turnover_ratio.pipe(lambda x: x.set_index(pd.to_datetime(x.index))).reindex(index=c.index, columns=c.columns)
    total_shares = val_all.pivot_table(index="date", columns="symbol", values="total_shares", aggfunc="first").sort_index().astype(float)
    total_shares = total_shares.pipe(lambda x: x.set_index(pd.to_datetime(x.index))).reindex(index=c.index, columns=c.columns)

# Build base factors
print("\n" + "=" * 60)
print("BUILDING FACTOR PANELS")
print("=" * 60)
panels = make_factors(c, o, h, l, v, a_amt, pe, mc)
print(f"Base factor panels: {len(panels)}")

# Load cached factors (up to May 2026)
n_before = len(panels)
panels = _load_cached_factors(CACHE_DIR, c, panels, START, END)
n_cached = len(panels) - n_before
print(f"Cached factors loaded: {n_cached}")

# Load turnover from stock_daily
daily_base = Path(CACHE_DIR) / "market_data" / "daily" / "stock_daily"
tr_dirs = sorted([d for d in daily_base.glob("date=*") if d.name.split("=")[1] >= "2025-06-01"]) if daily_base.exists() else []
tr_dfs = []
for d in tr_dirs:
    date_str = d.name.split("=")[1]
    for fname in ("data_0.parquet", "data.parquet"):
        fpath = d / fname
        if fpath.exists():
            try:
                df = pd.read_parquet(fpath, columns=["symbol", "turnover_rate"])
                df["date"] = date_str
                tr_dfs.append(df)
            except:
                pass
            break
if tr_dfs:
    tr_all = pd.concat(tr_dfs, ignore_index=True)
    tr_all["symbol"] = tr_all["symbol"].str.lower()
    tr_pivot = tr_all.pivot_table(index="date", columns="symbol", values="turnover_rate", aggfunc="first").sort_index().astype(float)
    turnover_ratio = tr_pivot.pipe(lambda x: x.set_index(pd.to_datetime(x.index))).reindex(index=c.index, columns=c.columns)

# Build dividend TTM panel
new_dv_ttm = build_dividend_ttm_panel(CACHE_DIR, close=c, start_date=START, end_date=END)
if new_dv_ttm is not None and not new_dv_ttm.empty:
    if not isinstance(new_dv_ttm.index, pd.DatetimeIndex):
        new_dv_ttm.index = pd.to_datetime(new_dv_ttm.index)
    dv_ttm = new_dv_ttm.reindex(index=c.index, columns=c.columns)

# Add extension factors
panels = add_defense_quality(panels, c, o, h, l, v, a_amt, pe, mc, pb, ps, pcf, dv_ratio, dv_ttm, turnover_ratio, total_shares, rets)
panels = add_dividend_factors(panels, dv_ttm, dv_ratio, rets)
panels = add_defense_composite(panels)
panels = add_vpin_factors(panels, c, o, h, l, v, a_amt, rets)
panels = add_sentiment_composite(panels, c, o, h, l, v, a_amt, rets, turnover_ratio, mc)
panels = add_liquidity_factors(panels, c, v, a_amt, rets, turnover_ratio, total_shares)
panels = add_sector_industry_factors(panels, CACHE_DIR, c, rets)

print(f"Total panels: {len(panels)}")

# Focus on last week
c.index = pd.DatetimeIndex(c.index)
week_dates = [d for d in c.index if d >= pd.Timestamp("2026-06-22") and d <= pd.Timestamp("2026-06-30")]
print(f"\nLast week dates ({len(week_dates)}): {[d.strftime('%m/%d') for d in week_dates]}")

# Check data quality: NaN stats for raw data
print("\n" + "=" * 60)
print("DATA QUALITY: OHLCV NaN check (6/22 - 6/30)")
print("=" * 60)
for col_name, data in [("close", c), ("volume", v), ("amount", a_amt), ("pe", pe), ("market_cap", mc)]:
    if data is None:
        print(f"  {col_name}: None")
        continue
    week = data.loc[data.index.isin(week_dates)]
    for dt in week.index:
        nan_pct = week.loc[dt].isna().mean() * 100
        print(f"  {col_name:<10} {dt.strftime('%Y-%m-%d')}: {nan_pct:5.1f}% NaN")

# Key factor cross-sectional stats for last week
key_factors = [
    "size", "defense_profitability", "value_earnings_yield", "value_book_to_price",
    "dividend_yield_ttm", "dividend_stability", "defense_composite", "defense_quality_raw",
    "mom_20", "vpin_vpin_20", "vpin_order_imbalance_20",
    "sent_composite", "sent_streak_up_3", "sent_turnover_change",
    "ind_momentum_20", "ind_breadth_20",
]

print("\n" + "=" * 60)
print("KEY FACTOR VALUES (last week cross-sectional stats)")
print("=" * 60)
for fname in key_factors:
    if fname not in panels:
        print(f"  {fname:<30} NOT FOUND")
        continue
    fp = panels[fname]
    if isinstance(fp, pd.Series):
        fp = fp.to_frame(fname)
    week = fp.loc[fp.index.isin(week_dates)]
    if week.empty:
        print(f"  {fname:<30} NO DATA IN LAST WEEK")
        continue
    print(f"\n  --- {fname} ---")
    for dt in week.index:
        row = week.loc[dt].dropna()
        if len(row) == 0:
            print(f"  {dt.strftime('%m/%d')}: ALL NaN")
        else:
            print(f"  {dt.strftime('%m/%d')}: mean={row.mean():.4f} median={row.median():.4f} std={row.std():.4f} nonzero={len(row)}/2229")

