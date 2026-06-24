"""
Updated comprehensive market analysis with latest data (June 2026)
"""
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
import json
import os
import warnings
warnings.filterwarnings('ignore')

BASE = Path('/Users/fengzhi/Downloads/git2/analysis_v2/data_cache')
INDEX_DIR = BASE / 'market_data/daily/index_daily'
IND_DIR = BASE / 'market_data/daily/industry_daily'
NM_DIR = BASE / 'market_data/daily/north_money'
SH_DIR = BASE / 'market_data/daily/shibor_rate'
BY_DIR = BASE / 'market_data/daily/bond_yield'

LATEST = '2026-06-22'
WEEK_AGO = '2026-06-18'
MONTH_AGO = '2026-05-25'
QUARTER_AGO = '2026-03-27'
YTD_START = '2026-01-05'

INDEX_NAME_MAP = {
    '000001.SH': '上证指数', '000016.SH': '上证50', '000300.SH': '沪深300',
    '000905.SH': '中证500', '000906.SH': '中证800', '000985.SH': '中证全指',
    '399005.SZ': '中小100', '399006.SZ': '创业板指', '399101.SZ': '中小板综',
    '399102.SZ': '创业板综', '399303.SZ': '国证2000',
}

def load_index_series():
    """Load index daily data for all available dates"""
    records = []
    for d_dir in sorted(INDEX_DIR.glob('date=*')):
        date_str = d_dir.name.replace('date=','')
        if date_str < '2026-01-01':
            continue
        df = pd.read_parquet(d_dir / 'data.parquet')
        df['date'] = pd.Timestamp(date_str)
        records.append(df)
    if not records:
        return pd.DataFrame()
    return pd.concat(records, ignore_index=True)

def analyze_indices(pdf):
    result = {}
    for idx in pdf['index_code'].unique():
        sub = pdf[pdf['index_code']==idx].sort_values('date')
        if len(sub) < 2:
            continue
        closes = sub['close'].values
        dates_arr = sub['date'].values
        latest_close = closes[-1]
        name = INDEX_NAME_MAP.get(idx, idx)
        def ret_days(days):
            target = dates_arr[-1] - pd.Timedelta(days=days)
            before = closes[dates_arr <= target]
            return float(latest_close / before[-1] - 1) if len(before) > 0 else None
        def vol_period(days):
            sub_p = sub[sub['date'] >= (dates_arr[-1] - pd.Timedelta(days=days))]
            if len(sub_p) > 5:
                return float(sub_p['close'].pct_change().std() * np.sqrt(252) * 100)
            return None
        high_52w = float(sub['close'].max())
        result[name] = {
            'close': round(float(latest_close), 2),
            'return_1d': round(float(closes[-1]/closes[-2]-1)*100, 2) if len(closes)>=2 else None,
            'return_1w': round(ret_days(5)*100, 2) if ret_days(5) is not None else None,
            'return_1m': round(ret_days(21)*100, 2) if ret_days(21) is not None else None,
            'return_3m': round(ret_days(63)*100, 2) if ret_days(63) is not None else None,
            'return_ytd': round(ret_days(170)*100, 2) if ret_days(170) is not None else None,
            'volatility_annual': vol_period(60),
            'distance_from_high': round(float(latest_close / high_52w - 1)*100, 2) if high_52w > 0 else None,
        }
    return result

def load_north_money():
    records = []
    for d_dir in sorted(NM_DIR.glob('date=*')):
        date_str = d_dir.name.replace('date=','')
        if date_str < '2026-05-01':
            continue
        try:
            df = pd.read_parquet(d_dir / 'data.parquet')
            if 'north_money' in df.columns:
                nm = df['north_money'].iloc[0] if len(df) > 0 else None
                if nm is not None and not pd.isna(nm):
                    records.append({'date': date_str, 'north_money': round(float(nm), 2)})
        except:
            pass
    return records

def load_shibor():
    records = []
    for d_dir in sorted(SH_DIR.glob('date=*')):
        date_str = d_dir.name.replace('date=','')
        if date_str < '2026-05-01':
            continue
        try:
            df = pd.read_parquet(d_dir / 'data.parquet')
            if len(df) > 0:
                row = df.iloc[0].to_dict()
                row['date'] = date_str
                records.append(row)
        except:
            pass
    return records

def load_industry():
    records = []
    for d_dir in sorted(IND_DIR.glob('date=*')):
        date_str = d_dir.name.replace('date=','')
        if date_str < '2026-05-01':
            continue
        try:
            df = pd.read_parquet(d_dir / 'data.parquet')
            df['date'] = date_str
            records.append(df)
        except:
            pass
    if not records:
        return pd.DataFrame()
    return pd.concat(records, ignore_index=True)

def main():
    results = {}

    # 1. Index analysis
    print("Loading index data...")
    pdf = load_index_series()
    print(f"  {len(pdf)} rows, {pdf['index_code'].nunique()} indices, dates {pdf['date'].min()} ~ {pdf['date'].max()}")
    results['indices'] = analyze_indices(pdf)

    # Index time series (cumulative returns since YTD)
    ts_data = {}
    for idx_code in ['000001.SH','000016.SH','000300.SH','000905.SH','399006.SZ','399303.SZ']:
        sub = pdf[pdf['index_code']==idx_code].sort_values('date')
        sub = sub[sub['date'] >= YTD_START].copy()
        if len(sub) < 2:
            continue
        sub['return'] = sub['close'].pct_change()
        sub['cum_return'] = (1 + sub['return']).cumprod() * 100
        name = INDEX_NAME_MAP.get(idx_code, idx_code)
        ts_data[name] = [
            {'date': str(r['date'])[:10], 'cum_return': round(float(r['cum_return']), 2)}
            for _, r in sub.iterrows() if not pd.isna(r['cum_return'])
        ]
    results['index_timeseries'] = ts_data

    # 2. North money
    print("Loading north money...")
    nm = load_north_money()
    results['north_money'] = nm
    print(f"  {len(nm)} days, latest={nm[-1]['date'] if nm else 'N/A'}")

    # 3. SHIBOR
    print("Loading SHIBOR...")
    sh = load_shibor()
    results['shibor'] = sh
    if sh:
        latest_sh = sh[-1]
        print(f"  Latest: {latest_sh['date']}, overnight={latest_sh.get('on','N/A')}, 1y={latest_sh.get('1y','N/A')}")

    # 4. Industry data
    print("Loading industry data...")
    ind = load_industry()
    if len(ind) > 0:
        latest_ind_date = ind['date'].max()
        latest_ind = ind[ind['date'] == latest_ind_date].sort_values('change_pct', ascending=False)
        results['industry'] = {
            'date': latest_ind_date,
            'top10': latest_ind[['industry_name','change_pct']].head(10).to_dict('records'),
            'bottom10': latest_ind[['industry_name','change_pct']].tail(10).to_dict('records'),
        }
        print(f"  {len(ind)} rows, latest date={latest_ind_date}")
    else:
        print("  No industry data")

    # 5. Macro data from Tushare (saved as variables)
    results['macro'] = {
        'CPI': {'202605': {'yoy': 1.2, 'mom': -0.1}, '202604': {'yoy': 1.2, 'mom': 0.3}, '202603': {'yoy': 1.0, 'mom': -0.7}},
        'PPI': {'202605': {'yoy': 3.9}, '202604': {'yoy': 2.8}, '202603': {'yoy': 0.5}},
        'PMI': {'202605': 50.0, '202604': 50.3, '202603': 50.4},
        'M2': {'202604': {'yoy': 8.6, 'value': 3530425.21}, '202603': {'yoy': 8.5, 'value': 3538600.0}},
        'GDP': {'2025Q4': {'yoy': 5.0}, '2025Q3': {'yoy': 5.2}, '2025Q2': {'yoy': 5.3}, '2025Q1': {'yoy': 5.4}},
    }

    # Save
    Path('/tmp/market_analysis_june2026.json').write_text(json.dumps(results, indent=2, default=str, ensure_ascii=False))
    print(f"\n===== ANALYSIS COMPLETE =====")
    print(f"Indices: {len(results.get('indices',{}))}")
    print(f"North money: {len(results.get('north_money',[]))} days")
    print(f"SHIBOR: {len(results.get('shibor',[]))} days")
    print(f"Industry dates: {results.get('industry',{}).get('date','N/A')}")

if __name__ == '__main__':
    main()
