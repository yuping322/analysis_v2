"""
Sector-level factor analysis: map stocks to industries, show 4-dimension factor values by sector.
Plus: comprehensive bug check on data quality.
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
    add_defense_composite, build_dividend_ttm_panel, safe_div,
)

CACHE_DIR = "data_cache"
START = "2025-01-01"
END = "2026-06-30"

print("=" * 60)
print("LOADING RAW DATA")
print("=" * 60)
c, o, h, l, v, a_amt, rets, concurrent_rets, pe, mc = load_raw_data(CACHE_DIR, START, END)
for df in [c, o, h, l, v, a_amt, rets]:
    df.index = pd.to_datetime(df.index)
if pe is not None:
    pe.index = pd.to_datetime(pe.index)
if mc is not None:
    mc.index = pd.to_datetime(mc.index)
print(f"Close: {c.shape[0]} days × {c.shape[1]} stocks, {c.index[0].strftime('%m/%d')} → {c.index[-1].strftime('%m/%d')}")

# =====================================================================
# BUG CHECK 1: stock_daily coverage gaps
# =====================================================================
print("\n" + "=" * 60)
print("BUG CHECK 1: stock_daily coverage gaps (June)")
print("=" * 60)
base = Path(CACHE_DIR) / "market_data" / "daily" / "stock_daily"
for d_str in ['2026-06-01','2026-06-02','2026-06-03','2026-06-04','2026-06-05',
              '2026-06-08','2026-06-09','2026-06-10','2026-06-11','2026-06-12',
              '2026-06-15','2026-06-16','2026-06-17','2026-06-18',
              '2026-06-19','2026-06-22','2026-06-23','2026-06-24','2026-06-25',
              '2026-06-26','2026-06-29','2026-06-30']:
    d = base / f'date={d_str}'
    if d.exists():
        for fname in ('data.parquet','data_0.parquet'):
            fp = d / fname
            if fp.exists():
                try:
                    df = pd.read_parquet(fp, columns=['symbol','close','volume'])
                    vol_nan = df['volume'].isna().sum()
                    vol_pct = vol_nan/len(df)*100
                    print(f'  {d_str}: {len(df):5d} stocks, vol NaN={vol_nan:5d} ({vol_pct:.0f}%)')
                except:
                    print(f'  {d_str}: ERROR')
                break

# =====================================================================
# BUG CHECK 2: dv_ttm / dividend pipeline
# =====================================================================
print("\n" + "=" * 60)
print("BUG CHECK 2: dividend_yield_ttm pipeline")
print("=" * 60)

# Check raw dv_ttm from stock_valuation
val_base = Path(CACHE_DIR) / "market_data" / "daily" / "stock_valuation"
try:
    last_val = pd.read_parquet(val_base / 'date=2026-06-26' / 'data.parquet', columns=['symbol','dv_ttm','pe_ratio'])
    print(f'stock_valuation 6/26: {len(last_val)} rows, dv_ttm NaN={last_val["dv_ttm"].isna().sum()}/{len(last_val)}, PE NaN={last_val["pe_ratio"].isna().sum()}/{len(last_val)}')
except:
    print('stock_valuation 6/26: NOT FOUND')

# Check what build_dividend_ttm_panel produces
dv_panel = build_dividend_ttm_panel(CACHE_DIR, close=c, start_date=START, end_date=END)
if dv_panel is not None and not dv_panel.empty:
    dv_check = dv_panel.loc[dv_panel.index >= '2026-06-01']
    print(f'build_dividend_ttm_panel (June+): {len(dv_check)} dates, {dv_check.shape[1]} stocks, NaN%={dv_check.isna().mean().mean()*100:.1f}%')
    if len(dv_check) > 0:
        print(f'  Sample: {dv_check.iloc[0].dropna().head(3).to_dict()}')
else:
    print('build_dividend_ttm_panel: EMPTY or None')

# =====================================================================
# BUG CHECK 3: factor cache alignment
# =====================================================================
print("\n" + "=" * 60)
print("BUG CHECK 3: factor cache — what dates/stocks covered?")
print("=" * 60)
fdf = pd.read_parquet('data_cache/factors/2026/2026-05-29/factors_raw.parquet', columns=['date','symbol'])
print(f'2026-05-29: {fdf["symbol"].nunique()} stocks, {fdf["date"].nunique()} dates')
print(f'  Date range: {fdf["date"].min()} → {fdf["date"].max()}')
fdf2 = pd.read_parquet('data_cache/factors/2026/2026-05-20/factors_raw.parquet', columns=['date','symbol'])
print(f'2026-05-20: {fdf2["symbol"].nunique()} stocks, {fdf2["date"].nunique()} dates')

# =====================================================================
# BUG CHECK 4: 6/30 defense_profitability NaN
# =====================================================================
print("\n" + "=" * 60)
print("BUG CHECK 4: defense_profitability NaN on 6/30")
print("=" * 60)
rets_6_30 = c.pct_change()
pos_ratio = rets_6_30.rolling(20).apply(lambda x: (x > 0).mean() if len(x) == 20 else np.nan, raw=True)
last_dates = pos_ratio.index[-5:]
print(f'Last 5 dates: {[d.strftime("%m/%d") for d in last_dates]}')
print(f'Non-NaN count per date:')
for d in last_dates:
    print(f'  {d.strftime("%m/%d")}: {pos_ratio.loc[d].notna().sum()} / {len(pos_ratio.columns)}')

# Check what's happening: pct_change on 6/30 needs data from 20 trading days ago
# 20 trading days from 6/30 = ~6/2
june2_close = c.loc[c.index <= '2026-06-05'].iloc[-1] if any(c.index <= '2026-06-05') else None
if june2_close is not None:
    print(f'\nData for 20d lookback: last date before 6/5 = {june2_close.name.strftime("%Y-%m-%d")}, non-NaN stocks = {june2_close.notna().sum()} / {len(june2_close)}')
    
# =====================================================================
# SECTOR ANALYSIS
# =====================================================================
print("\n\n" + "=" * 60)
print("SECTOR ANALYSIS: 4-dimension factor values by industry")
print("=" * 60)

# Load industry mapping
meta = pd.read_parquet(f'{CACHE_DIR}/market_data/meta/industry/fetch_date=2026-06-29/data.parquet')
meta['symbol'] = meta['symbol'].str.lower().str.strip()
print(f'Industry meta: {len(meta)} stocks, {meta["industry_l1"].nunique()} L1 industries')
print(f'Sample industries: {meta["industry_l1"].value_counts().head(15).to_dict()}')

# Build factor panels (reduced set for speed — only the 4 dimensions)
panels_base = make_factors(c, o, h, l, v, a_amt, pe, mc)
panels_base = _load_cached_factors(CACHE_DIR, c, panels_base, START, END)

# Load valuation
val_all = None
vdirs = sorted([d for d in val_base.glob("date=*") if "2025-06-01" <= d.name.split("=")[1] <= END]) if val_base.exists() else []
val_dfs = []
for vd in vdirs:
    ds = vd.name.split("=")[1]
    for fn in ("data.parquet",):
        fp2 = vd / fn
        if fp2.exists():
            try:
                df_v = pd.read_parquet(fp2)
                df_v["date"] = ds
                val_dfs.append(df_v)
            except:
                pass
            break
if val_dfs:
    val_all = pd.concat(val_dfs, ignore_index=True)
    val_all["symbol"] = val_all["symbol"].str.lower()
    pb = val_all.pivot_table(index="date", columns="symbol", values="pb_ratio", aggfunc="first").sort_index().astype(float)
    pb = pb.set_index(pd.to_datetime(pb.index)).reindex(c.index, c.columns)
    ps = val_all.pivot_table(index="date", columns="symbol", values="ps_ratio", aggfunc="first").sort_index().astype(float)
    ps = ps.set_index(pd.to_datetime(ps.index)).reindex(c.index, c.columns)
    pcf = val_all.pivot_table(index="date", columns="symbol", values="pcf_ratio", aggfunc="first").sort_index().astype(float)
    pcf = pcf.set_index(pd.to_datetime(pcf.index)).reindex(c.index, c.columns)
    dv_ttm = val_all.pivot_table(index="date", columns="symbol", values="dv_ttm", aggfunc="first").sort_index().astype(float)
    dv_ttm = dv_ttm.set_index(pd.to_datetime(dv_ttm.index)).reindex(c.index, c.columns)

    # Load turnover from stock_daily
    tr_dfs2 = []
    for d in sorted([d for d in base.glob('date=*') if '2025-06-01' <= d.name.split('=')[1] <= END]):
        ds = d.name.split('=')[1]
        for fn in ('data_0.parquet','data.parquet'):
            fp3 = d / fn
            if fp3.exists():
                try:
                    df_t = pd.read_parquet(fp3, columns=['symbol','turnover_rate'])
                    df_t['date'] = ds
                    tr_dfs2.append(df_t)
                except:
                    pass
                break
    if tr_dfs2:
        tr_all = pd.concat(tr_dfs2, ignore_index=True)
        tr_all['symbol'] = tr_all['symbol'].str.lower()
        tr = tr_all.pivot_table(index='date', columns='symbol', values='turnover_rate', aggfunc='first').sort_index().astype(float)
        tr = tr.set_index(pd.to_datetime(tr.index)).reindex(c.index, c.columns)
    else:
        tr = None

    # Add extension factors
    panels_base = add_defense_quality(panels_base, c, o, h, l, v, a_amt, pe, mc, pb, ps, pcf, None, dv_ttm, tr, None, rets)
    panels_base = add_dividend_factors(panels_base, dv_ttm, None, rets)
    panels_base = add_defense_composite(panels_base)
    panels_base = add_sentiment_composite(panels_base, c, o, h, l, v, a_amt, rets, tr, mc)
    panels_base = add_sector_industry_factors(panels_base, CACHE_DIR, c, rets)

print(f'Total panels for analysis: {len(panels_base)}')

# Now map stocks to industries and show sector-level factor stats
# Use latest date's factor values
latest_date = c.index[-1]  # 6/30
last_idx = -1  # Use second last if 6/30 has NaN issues
for idx in range(len(c.index)-1, -1, -1):
    d = c.index[idx]
    if d.year == 2026 and d.month == 6 and d.day >= 26:
        # Check if most panels have data for this date
        non_null_count = 0
        for name in ['size','mom_20','sent_composite','ind_momentum_20']:
            if name in panels_base:
                fp = panels_base[name]
                if isinstance(fp, pd.Series):
                    fp = fp.to_frame(name)
                non_null_count += fp.loc[fp.index == d].notna().sum().sum()
        if non_null_count > 0:
            latest_date = d
            break
    
# Map each stock to its industry
sym_ind = meta.set_index('symbol')['industry_l1'].to_dict()

# For each key factor, compute industry-level average (z-score by date)
key_factors = [
    ('defense_composite', 'Defense Score'),
    ('mom_20', 'Momentum 20d'),
    ('sent_composite', 'Sentiment'),
    ('size', 'Size (ln mcap)'),
]

print(f'\n\n--- Sector Factor Analysis: {latest_date.strftime("%Y-%m-%d")} ---')
print(f'{"Sector":<20} {"Stocks":>6} {"Defense":>8} {"Mom20":>8} {"Sentiment":>10} {"Size":>10}')
print('-' * 62)

results_rows = []
for ind_name in sorted(meta['industry_l1'].unique()):
    stocks_in_ind = [s for s, v in sym_ind.items() if v == ind_name]
    # Count stocks present in latest data
    valid = [s for s in stocks_in_ind if s in c.columns]
    if len(valid) < 5:  # Skip tiny sectors
        continue
    
    vals = {}
    for fname, _ in key_factors:
        if fname in panels_base:
            fp = panels_base[fname]
            if isinstance(fp, pd.Series):
                fp = fp.to_frame(fname)
            try:
                row = fp.loc[latest_date]
                stock_vals = [row[s] for s in valid if s in row.index and pd.notna(row[s])]
                vals[fname] = np.mean(stock_vals) if stock_vals else np.nan
            except:
                vals[fname] = np.nan
        else:
            vals[fname] = np.nan
    
    print(f'{ind_name:<20} {len(valid):>6} '
          f'{vals.get("defense_composite", np.nan):>8.4f} '
          f'{vals.get("mom_20", np.nan):>8.4f} '
          f'{vals.get("sent_composite", np.nan):>10.4f} '
          f'{vals.get("size", np.nan):>10.2f}')

print('\n\n=== SECTOR MOMENTUM (ind_momentum_20, 6/26) ===')
print(f'{"Sector":<20} {"Mom20":>8} {"Stocks":>6} {"Status":>10}')
print('-' * 46)
# Use 6/26 for industry momentum (6/29-6/30 size is NaN for industry factors)
ind_mom_date = pd.Timestamp('2026-06-26')
for ind_name in sorted(meta['industry_l1'].unique()):
    stocks_in_ind = [s for s, v in sym_ind.items() if v == ind_name]
    valid = [s for s in stocks_in_ind if s in c.columns]
    if len(valid) < 5:
        continue
    
    if 'ind_momentum_20' in panels_base:
        row = panels_base['ind_momentum_20'].loc[ind_mom_date]
        stock_vals = [row[s] for s in valid if s in row.index and pd.notna(row[s])]
        avg_mom = np.mean(stock_vals) if stock_vals else np.nan
        status = '+BULL' if avg_mom > 0.02 else ('-BEAR' if avg_mom < -0.02 else 'neutral')
        print(f'{ind_name:<20} {avg_mom:>8.4f} {len(valid):>6} {status:>10}')

