"""
Fetch latest data via Tushare API directly
Gets: index daily, industry, macro, north money
"""
import os
import pandas as pd
from pathlib import Path
import tushare as ts
import time

os.environ['ANALYSIS_TUSHARE_TOKEN'] = '4b33969578cd316eb788f60605711745360834aded78ac672f2a0537'
pro = ts.pro_api(os.environ['ANALYSIS_TUSHARE_TOKEN'])

BASE = Path('/Users/fengzhi/Downloads/git2/analysis_v2/data_cache')
INDEX_DIR = BASE / 'market_data/daily/index_daily'
IND_DIR = BASE / 'market_data/daily/industry_daily'
NM_DIR = BASE / 'market_data/daily/north_money'
SH_DIR = BASE / 'market_data/daily/shibor_rate'
BY_DIR = BASE / 'market_data/daily/bond_yield'
MF_DIR = BASE / 'market_data/daily/money_flow'

INDICES = {
    '000001.SH': '上证指数', '000016.SH': '上证50', '000300.SH': '沪深300',
    '000905.SH': '中证500', '000906.SH': '中证800', '000985.SH': '中证全指',
    '399005.SZ': '中小100', '399006.SZ': '创业板指', '399101.SZ': '中小板综',
    '399102.SZ': '创业板综', '399303.SZ': '国证2000',
}

def save_partition(base_dir, date_str, df):
    partition_dir = base_dir / f'date={date_str}'
    partition_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(partition_dir / 'data.parquet', index=False)

# 1. Fetch index data
print("=== INDEX DATA (Tushare) ===")
START = '20260529'
END = '20260622'
all_idx = []
for ts_code, name in INDICES.items():
    try:
        df = pro.index_daily(ts_code=ts_code, start_date=START, end_date=END)
        if df is not None and len(df) > 0:
            df['index_code'] = ts_code
            df['date'] = pd.to_datetime(df['trade_date'], format='%Y%m%d')
            df = df.rename(columns={'vol': 'volume'})
            df = df[['index_code', 'date', 'open', 'high', 'low', 'close', 'volume', 'amount']]
            all_idx.append(df)
            print(f"  {ts_code} ({name}): {len(df)} rows, latest={df.iloc[-1]['date'].date()}")
        time.sleep(0.3)
    except Exception as e:
        print(f"  {ts_code}: ERROR - {e}")

if all_idx:
    combined = pd.concat(all_idx, ignore_index=True)
    for date_val, group in combined.groupby('date'):
        date_str = date_val.strftime('%Y-%m-%d')
        save_partition(INDEX_DIR, date_str, group)
    print(f"  Saved {len(combined)} index rows across {combined['date'].nunique()} dates")

# 2. Fetch SHIBOR
print("\n=== SHIBOR (Tushare) ===")
try:
    df = pro.shibor(start_date=START, end_date=END)
    if df is not None and len(df) > 0:
        df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')
        print(f"  SHIBOR: {len(df)} rows, latest={df.iloc[-1]['date'].date()}")
        for date_val, group in df.groupby('date'):
            date_str = date_val.strftime('%Y-%m-%d')
            save_partition(SH_DIR, date_str, group)
        print(f"  Saved SHIBOR data")
except Exception as e:
    print(f"  SHIBOR ERROR: {e}")

# 3. Fetch bond yield (cn_gdp)
print("\n=== BOND YIELD (Tushare) ===")
try:
    df = pro.cn_gdp(start_date=START, end_date=END)
    if df is not None and len(df) > 0:
        print(f"  GDP: {len(df)} rows")
        print(df.head())
except Exception as e:
    print(f"  GDP ERROR: {e}")

# Try shibor_quote for detailed rates
try:
    df = pro.shibor_q(date_start=START, date_end=END)
    if df is not None and len(df) > 0:
        print(f"  SHIBOR Quote: {len(df)} rows")
except Exception as e:
    print(f"  SHIBOR Quote ERROR: {e}")

# 4. Fetch north money (hsgt_top10)
print("\n=== NORTH MONEY (Tushare) ===")
try:
    df = pro.moneyflow_hsgt(start_date=START, end_date=END)
    if df is not None and len(df) > 0:
        df['date'] = pd.to_datetime(df['trade_date'], format='%Y%m%d')
        print(f"  North money: {len(df)} rows, latest={df.iloc[-1]['date'].date()}")
        print(df.columns.tolist())
        for date_val, group in df.groupby('date'):
            date_str = date_val.strftime('%Y-%m-%d')
            save_partition(NM_DIR, date_str, group)
        print(f"  Saved north money data")
except Exception as e:
    print(f"  North money ERROR: {e}")

# 5. Fetch concept/industry daily (sw_daily)
print("\n=== INDUSTRY DAILY (Tushare - SW index) ===")
try:
    # Get SW industry index list
    sw_list = pro.index_basic(market='SW')
    if sw_list is not None and len(sw_list) > 0:
        print(f"  SW industries: {len(sw_list)} total")
        # Fetch top 30 industries daily
        sw_codes = sw_list['ts_code'].tolist()[:30]
        all_ind = []
        for sc in sw_codes:
            try:
                df = pro.index_daily(ts_code=sc, start_date=START, end_date=END)
                if df is not None and len(df) > 0:
                    df['industry_code'] = sc
                    df['date'] = pd.to_datetime(df['trade_date'], format='%Y%m%d')
                    # Map to industry name
                    name_row = sw_list[sw_list['ts_code'] == sc]
                    if len(name_row) > 0:
                        df['industry_name'] = name_row.iloc[0]['name']
                    all_ind.append(df)
                time.sleep(0.25)
            except:
                pass
        if all_ind:
            combined_ind = pd.concat(all_ind, ignore_index=True)
            print(f"  Industry daily: {len(combined_ind)} rows, {combined_ind['industry_code'].nunique()} industries")
            for date_val, group in combined_ind.groupby('date'):
                date_str = date_val.strftime('%Y-%m-%d')
                # Rename to match existing schema
                group = group.rename(columns={'vol': 'volume', 'pct_chg': 'change_pct'})
                if 'industry_name' in group.columns:
                    save_partition(IND_DIR, date_str, group[['industry_code','industry_name','date','open','high','low','close','volume','amount','change_pct']])
            print(f"  Saved industry data")
except Exception as e:
    print(f"  Industry ERROR: {e}")

# 6. Fetch macro: CPI, PPI, PMI, M2
print("\n=== MACRO DATA (Tushare) ===")
for macro_name, macro_func in [('CPI', 'cn_cpi'), ('PPI', 'cn_ppi'), ('PMI', 'cn_pmi'), ('M2', 'cn_m')]:
    try:
        df = getattr(pro, macro_func)(start_m='202603', end_m='202606')
        if df is not None and len(df) > 0:
            print(f"  {macro_name}: {len(df)} rows")
            print(df.tail(3))
    except Exception as e:
        print(f"  {macro_name} ERROR: {type(e).__name__}")

print("\n===== FETCH COMPLETE =====")
