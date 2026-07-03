#!/usr/bin/env python3
"""Test more Tushare APIs and AKShare for data we're missing"""
import sys, os
from pathlib import Path
import dotenv

PROJECT_ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
dotenv.load_dotenv(PROJECT_ROOT / ".env", override=True)
sys.path.insert(0, str(PROJECT_ROOT))

import tushare as ts
token = os.environ.get("ANALYSIS_TUSHARE_TOKEN")
ts.set_token(token)
pro = ts.pro_api(timeout=30)

# === Test index_weight API ===
print("=== index_weight ===")
for td in ['20260702', '20260701', '20260630', '20260529']:
    try:
        df = pro.index_weight(trade_date=td)
        if df is not None and not df.empty:
            print(f"  index_weight({td}): {len(df)} rows")
            break
        else:
            print(f"  index_weight({td}): empty")
    except Exception as e:
        print(f"  index_weight({td}): {str(e)[:60]}")

# === Test index_weekly for specific dates ===
print("\n=== index_weekly (latest) ===")
try:
    df = pro.query('index_weekly', ts_code='000001.SH', start_date='20260601', end_date='20260702')
    print(f"  index_weekly: {df['trade_date'].min()} ~ {df['trade_date'].max()}, {len(df)} rows")
except Exception as e:
    print(f"  index_weekly: {str(e)[:60]}")

# === Test stock_weekly for specific dates ===
print("\n=== stock_weekly (latest) ===")
try:
    df = pro.weekly(ts_code='000001.SZ', start_date='20260601', end_date='20260702')
    print(f"  stock_weekly 000001.SZ: {df['trade_date'].min()} ~ {df['trade_date'].max()}, {len(df)} rows")
except Exception as e:
    print(f"  stock_weekly: {str(e)[:60]}")

# === Test stock_minute ===
print("\n=== stk_mins (minute data) ===")
try:
    df = pro.query('stk_mins', ts_code='000001.SZ', start_date='20260701', end_date='20260702')
    print(f"  stk_mins: {len(df)} rows, cols: {list(df.columns)[:6]}")
except Exception as e:
    print(f"  stk_mins: {str(e)[:60]}")

# === Test index_daily performance_update (2026-07-03) ===
print("\n=== index_daily (today) ===")
try:
    df = pro.index_daily(trade_date='20260703')
    print(f"  index_daily(20260703): {len(df)} rows")
except Exception as e:
    print(f"  index_daily(20260703): {str(e)[:60]}")

# === Test daily for 2026-07-03 ===
print("\n=== daily (today) ===")
try:
    df = pro.daily(trade_date='20260703')
    print(f"  daily(20260703): {len(df)} rows")
except Exception as e:
    print(f"  daily(20260703): {str(e)[:60]}")

# === Test daily_basic for 2026-07-03 ===
print("\n=== daily_basic (today) ===")
try:
    df = pro.daily_basic(trade_date='20260703')
    print(f"  daily_basic(20260703): {len(df)} rows")
except Exception as e:
    print(f"  daily_basic(20260703): {str(e)[:60]}")

# === Check what stock_basic industry info we have ===
print("\n=== stock_basic industry distribution ===")
try:
    sb = pro.query('stock_basic', exchange='', list_status='L')
    print(f"  Total stocks: {len(sb)}")
    print(f"  Industry column exists: {'industry' in sb.columns}")
    if 'industry' in sb.columns:
        ind_counts = sb['industry'].value_counts().head(30)
        print(f"  Top industries: {dict(ind_counts)}")
except Exception as e:
    print(f"  stock_basic: {str(e)[:60]}")

# === Test AKShare ===
print("\n=== Testing AKShare ===")
try:
    import akshare as ak
    print("  AKShare loaded OK")
    
    # Test a few AKShare APIs
    if hasattr(ak, 'macro_china_gdp'):
        print("  macro_china_gdp: ✓")
    if hasattr(ak, 'macro_china_cpi_monthly'):
        print("  macro_china_cpi_monthly: ✓")
    if hasattr(ak, 'bond_china_yield'):
        print("  bond_china_yield: ✓")
    if hasattr(ak, 'currency_boc_safe'):
        print("  currency_boc_safe: ✓")
    if hasattr(ak, 'stock_zh_ah_daily'):
        print("  stock_zh_ah_daily: ✓ (per-symbol)")
    if hasattr(ak, 'macro_china_money_supply'):
        print("  macro_china_money_supply: ✓")
    if hasattr(ak, 'macro_china_trade_balance'):
        print("  macro_china_trade_balance: ✓")
    if hasattr(ak, 'energy_oil_hist'):
        print("  energy_oil_hist: ✓")
    if hasattr(ak, 'macro_china_foreign_exchange_gold'):
        print("  macro_china_foreign_exchange_gold: ✓")
    if hasattr(ak, 'macro_china_shibor'):
        print("  macro_china_shibor: ✓")
except ImportError:
    print("  AKShare not installed")
except Exception as e:
    print(f"  AKShare error: {e}")

print("\n=== Done ===")
