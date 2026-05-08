"""Diagnose NaN factors: check data rows per stock and pinpoint root cause"""
import sys, os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_v2.factor_compute.computer import FactorComputer, _BATCH_COMPUTABLE_FACTORS
from analysis_v2.data.abstract_data_source import DataSourceContext

date = "2026-01-06"
# Use the full symbol list from the parquet file
d = '/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/factors/2026'
fdf = pd.read_parquet(os.path.join(d, date, 'factors.parquet'))
symbols = fdf['symbol'].tolist()
print(f"Total symbols in parquet: {len(symbols)}")

# Get data source
ds = DataSourceContext.get_data_source()
lookback = 250
start = (pd.Timestamp(date) - pd.Timedelta(days=int(lookback * 1.5))).strftime("%Y-%m-%d")
print(f"Fetching daily data from {start} to {date} for {len(symbols)} symbols...")

raw = ds.get_stock_daily(symbols, start_date=start, end_date=date)
if isinstance(raw, dict):
    dfs = [v for v in raw.values() if isinstance(v, pd.DataFrame) and not v.empty]
    daily = pd.concat(dfs)
else:
    daily = raw.copy() if isinstance(raw, pd.DataFrame) else pd.DataFrame()

# Fix date index/column ambiguity
if "date" in daily.columns and daily.index.name == "date":
    daily = daily.reset_index(drop=True)
    daily = daily.drop(columns=["date"], errors='ignore')
    daily['date'] = daily.index if 'date' not in daily.columns else daily['date']

# Check date column situation
print(f"\nDate column type: {daily['date'].dtype if 'date' in daily.columns else 'MISSING'}")
print(f"Index name: {daily.index.name}")
print(f"Date range: {daily['date'].min()} ~ {daily['date'].max()}")
print(f"Total rows: {daily.shape[0]}")
print(f"Symbols: {daily['symbol'].nunique()}")
print(f"Rows per symbol distribution:")
rps = daily.groupby('symbol').size()
print(f"  min={rps.min()}, median={rps.median()}, max={rps.max()}")
print(f"  stocks with <61 rows: {(rps < 61).sum()}")
print(f"  stocks with <121 rows: {(rps < 121).sum()}")
print(f"  stocks with <253 rows: {(rps < 253).sum()}")

# Check for NaN in OHLCV columns
for col in ['open', 'high', 'low', 'close', 'volume', 'amount']:
    if col in daily.columns:
        nan_pct = daily[col].isna().mean() * 100
        zero_pct = (daily[col] == 0).mean() * 100 if col != 'volume' else 0
        print(f"  {col}: NaN={nan_pct:.1f}%, Zero={zero_pct:.1f}%")
    else:
        print(f"  {col}: MISSING")

# Now clean and run the batch compute
daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)
result = daily[["date", "symbol"]].copy()

# Test roc_6 vs roc_60 to isolate the issue
from analysis_v2.factors.batch_compute import compute_roc, compute_bias

print("\n\n=== ROC test ===")
for w in [6, 60]:
    rdf = compute_roc(daily, window=w)
    col_name = f"roc_{w}"
    result[col_name] = rdf[col_name]

# Test bias_5 vs bias_60
print("\n=== BIAS test ===")
for w in [5, 60]:
    bdf = compute_bias(daily, window=w)
    col_name = f"bias_{w}"
    result[col_name] = bdf[col_name]

# Test EMAC
print("\n=== EMAC test ===")
for w in [5, 10]:
    ema_val = daily.groupby("symbol")["close"].transform(lambda x, ww=w: x.ewm(span=ww, adjust=False).mean())
    result[f"emac_{w}"] = ema_val / daily["close"]

# Test bear_power (EMA13)
print("\n=== Bear Power test ===")
ema13 = daily.groupby("symbol")["close"].transform(lambda x: x.ewm(span=13, adjust=False).mean())
result["bear_power"] = daily["low"] - ema13

# Test price_1m, price_3m, price_1y
print("\n=== Price test ===")
for d, name in [(21, "price_1m"), (63, "price_3m"), (252, "price_1y")]:
    shifted = daily.groupby("symbol")["close"].transform(lambda x, dd=d: x.shift(dd))
    result[name] = (daily["close"] - shifted) / shifted * 100

# Test TRIX
print("\n=== TRIX test ===")
for w in [5, 10]:
    def _trix_transform(col, ww=w):
        e1 = col.ewm(span=ww, adjust=False).mean()
        e2 = e1.ewm(span=ww, adjust=False).mean()
        e3 = e2.ewm(span=ww, adjust=False).mean()
        return (e3 - e3.shift(1)) / e3.shift(1) * 100
    result[f"trix_{w}"] = daily.groupby("symbol")["close"].transform(_trix_transform)

# Filter to target date
result["date"] = pd.to_datetime(result["date"]).dt.strftime("%Y-%m-%d")
result_f = result[result["date"] == date].reset_index(drop=True)

print(f"\n{'='*60}")
print(f"NaN analysis for target date {date} ({len(result_f)} stocks):")
for col in sorted(result_f.columns):
    if col in ("date", "symbol"):
        continue
    vals = result_f[col]
    nan_rate = vals.isna().mean()
    print(f"  {col:25s} NaN={nan_rate:.4f}  (n={vals.notna().sum()}/{len(vals)})")
