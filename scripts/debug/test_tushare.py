#!/usr/bin/env python3
"""Test Tushare connection and check what APIs we have access to"""
import sys, os
from pathlib import Path
import dotenv

PROJECT_ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
dotenv.load_dotenv(PROJECT_ROOT / ".env", override=True)
sys.path.insert(0, str(PROJECT_ROOT))

token = os.environ.get("ANALYSIS_TUSHARE_TOKEN")
print(f"Token loaded: {token[:8]}...{token[-4:]}")

import tushare as ts
ts.set_token(token)
pro = ts.pro_api(timeout=30)

# Test basic connection
print("\n=== Testing basic API ===")
try:
    df = pro.daily(trade_date='20260702')
    print(f"pro.daily(20260702): {len(df)} rows, columns: {list(df.columns)}")
except Exception as e:
    print(f"pro.daily: ERROR: {e}")

# Check which APIs we have
print("\n=== Testing specific APIs ===")

# API tests
apis = [
    ("daily_basic", lambda: pro.daily_basic(trade_date='20260702', fields=["ts_code","trade_date","pe_ttm","pb"])),
    ("adj_factor", lambda: pro.adj_factor(trade_date='20260702')),
    ("moneyflow", lambda: pro.moneyflow(trade_date='20260702')),
    ("index_daily", lambda: pro.index_daily(trade_date='20260702')),
    ("limit_list_d", lambda: pro.limit_list_d(trade_date='20260702')),
    ("stk_limit", lambda: pro.stk_limit(trade_date='20260702')),
    ("margin_trading", lambda: pro.margin_trading(trade_date='20260702')),
    ("dc_daily (dragon tiger)", lambda: pro.query('dc_daily', trade_date='20260702')),
    ("dc_detail", lambda: pro.query('dc_detail', trade_date='20260702')),
    ("shibor", lambda: pro.query('shibor', start_date='20260701', end_date='20260702')),
    ("index_classify", lambda: pro.query('index_classify', level='', src='SW')),
    ("stock_basic", lambda: pro.query('stock_basic', exchange='', list_status='L')),
    ("industry_member", lambda: pro.query('industry_member', src='SW')),
    ("industry_classify", lambda: pro.query('industry_classify', src='SW')),
    ("ah_daily", lambda: pro.query('ah_daily', trade_date='20260701')),
    ("weekly", lambda: pro.weekly(ts_code='000001.SZ', start_date='20260601', end_date='20260702')),
    ("monthly", lambda: pro.monthly(ts_code='000001.SZ', start_date='20260601', end_date='20260702')),
    ("index_weekly", lambda: pro.query('index_weekly', ts_code='000001.SH', start_date='20260601', end_date='20260702')),
    ("cn_cpi", lambda: pro.query('cn_cpi', start_date='20260501', end_date='20260601')),
    ("cn_ppi", lambda: pro.query('cn_ppi', start_date='20260501', end_date='20260601')),
    ("cn_m", lambda: pro.query('cn_m', start_date='20260501', end_date='20260601')),
    ("cn_pmi", lambda: pro.query('cn_pmi', start_date='20260501', end_date='20260701')),
    ("cn_gdp", lambda: pro.query('cn_gdp', start_date='2026Q1', end_date='2026Q2')),
    ("margin_detail", lambda: pro.query('margin_detail', trade_date='20260702')),
    ("top10_holders", lambda: pro.query('top10_holders', ts_code='000001.SZ', start_date='20260101', end_date='20260702')),
    ("fund_daily", lambda: pro.fund_daily(ts_code='159915.SZ', trade_date='20260702')),
    ("fund_portfolio", lambda: pro.query('fund_portfolio', ts_code='159915.SZ', start_date='20260301', end_date='20260702')),
    ("future_daily", lambda: pro.query('future_daily', ts_code='SC8888.XINE', trade_date='20260701')),
    ("copper_price", lambda: pro.query('copper_price', exchange='LME')),
    ("gold_price", lambda: pro.query('gold_price', start_date='20260601', end_date='20260702')),
]

for name, api_fn in apis:
    try:
        df = api_fn()
        if df is not None and not df.empty:
            print(f"  ✓ {name}: {len(df)} rows, cols: {list(df.columns)[:6]}")
        else:
            print(f"  - {name}: empty result")
    except Exception as e:
        err = str(e)
        if "没有" in err or "not found" in err.lower():
            print(f"  ✗ {name}: NOT REGISTERED / NOT FOUND")
        elif "token" in err.lower():
            print(f"  ✗ {name}: TOKEN ERROR")
        else:
            print(f"  ✗ {name}: {err[:80]}")

print("\n=== Done ===")
