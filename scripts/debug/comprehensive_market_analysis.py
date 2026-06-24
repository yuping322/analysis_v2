"""
Comprehensive A-Share Market Analysis - v2
Handles both old (factors.parquet) and new (factors_*.parquet) formats
"""

import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

BASE = Path('/Users/fengzhi/Downloads/git2/analysis_v2/data_cache')
FACTOR_DIR = BASE / 'factors/2026'
INDEX_DIR = BASE / 'market_data/daily/index_daily'

LATEST = '2026-05-29'
WEEK_AGO = '2026-05-22'
MONTH_AGO = '2026-04-29'
QUARTER_AGO = '2026-02-27'

INDEX_NAME_MAP = {
    '000001.SH': '上证指数', '000016.SH': '上证50', '000300.SH': '沪深300',
    '000905.SH': '中证500', '000906.SH': '中证800', '000985.SH': '中证全指',
    '399005.SZ': '中小100', '399006.SZ': '创业板指', '399101.SZ': '中小板综',
    '399102.SZ': '创业板综', '399303.SZ': '国证2000',
}

def load_factors(date_str):
    """Load factor data in either old or new format"""
    base = FACTOR_DIR / date_str
    if not base.exists():
        return None

    # New format: multiple factors_*.parquet files
    new_files = sorted(base.glob('factors_*.parquet'))
    if new_files:
        dfs = {}
        for f in new_files:
            name = f.stem.replace('factors_', '')
            dfs[name] = pd.read_parquet(f)
        return dfs

    # Old format: single factors.parquet
    old_file = base / 'factors.parquet'
    if old_file.exists():
        return {'old': pd.read_parquet(old_file)}

    return None

def load_index_data(dates):
    dfs = {}
    for d in dates:
        path = INDEX_DIR / f'date={d}/data.parquet'
        if path.exists():
            dfs[d] = pd.read_parquet(path)
    return dfs

def analyze_indices(pdf):
    latest = pdf[pdf['date'] == pdf['date'].max()]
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
        def volatility_period(days):
            sub_p = sub[sub['date'] >= (dates_arr[-1] - pd.Timedelta(days=days))]
            if len(sub_p) > 5:
                return float(sub_p['close'].pct_change().std() * np.sqrt(252) * 100)
            return None
        high_52w = sub['close'].max()
        result[name] = {
            'close': float(latest_close),
            'return_1d': float(closes[-1]/closes[-2]-1) if len(closes)>=2 else None,
            'return_1w': ret_days(5),
            'return_1m': ret_days(21),
            'return_3m': ret_days(63),
            'return_6m': ret_days(126),
            'return_ytd': ret_days(150),
            'volatility_annual': volatility_period(60),
            'distance_from_52w_high': float(latest_close / high_52w - 1) if high_52w > 0 else None,
        }
    return result

def get_index_timeseries(pdf):
    ts = {}
    for idx_code in ['000001.SH','000016.SH','000300.SH','000905.SH','399006.SZ','399303.SZ']:
        sub = pdf[pdf['index_code']==idx_code].sort_values('date')
        sub = sub[sub['date'] >= '2026-01-01'].copy()
        if len(sub) < 2:
            continue
        sub['cum_return'] = (1 + sub['return']).cumprod() * 100
        name = INDEX_NAME_MAP.get(idx_code, idx_code)
        ts[name] = [
            {'date': str(r['date'])[:10], 'cum_return': round(float(r['cum_return']), 2)}
            for _, r in sub.iterrows()
        ]
    return ts

def analyze_old_format(df, label):
    """Analyze old-format factors.parquet"""
    result = {}
    # Sentiment indicators
    if 'talib_RSI_14' in df.columns:
        rsi = df['talib_RSI_14'].dropna()
        result['rsi_mean'] = float(rsi.mean())
        result['rsi_median'] = float(rsi.median())
        result['rsi_overbought'] = float((rsi > 70).mean() * 100)
        result['rsi_oversold'] = float((rsi < 30).mean() * 100)
    if 'BIAS20' in df.columns:
        bias = df['BIAS20'].dropna()
        result['bias20_mean'] = float(bias.mean())
        result['bias20_above0'] = float((bias > 0).mean() * 100)
    if 'BIAS60' in df.columns:
        bias60 = df['BIAS60'].dropna()
        result['bias60_mean'] = float(bias60.mean())
    if 'macd_hist' in df.columns:
        mh = df['macd_hist'].dropna()
        result['macd_bullish'] = float((mh > 0).mean() * 100)
    # Valuation
    for col_name, prefix in [('pe_ratio','PE'), ('pb_ratio','PB'), ('market_cap','MktCap')]:
        if col_name in df.columns:
            v = df[col_name].dropna()
            if prefix == 'MktCap':
                v = v / 1e8
            v = v[(v > 0) & (v < 1e6)]
            if len(v) > 0:
                result[f'{prefix}_mean'] = float(v.mean())
                result[f'{prefix}_median'] = float(v.median())
    # Volatility
    if 'turnover_volatility' in df.columns:
        v = df['turnover_volatility'].dropna()
        result['turnover_vol'] = float(v.mean())
    if 'residual_volatility' in df.columns:
        v = df['residual_volatility'].dropna()
        result['residual_vol'] = float(v.mean())
    # Money flow
    if 'money_flow_20' in df.columns:
        mf = df['money_flow_20'].dropna()
        result['money_flow_20_mean'] = float(mf.mean())
    return result

def analyze_new_format(dfs, label):
    """Analyze new-format factors_*.parquet"""
    result = {}
    tech = dfs.get('technical')
    if tech is not None:
        if 'bias_20' in tech.columns:
            bias = tech['bias_20'].dropna()
            result['bias20_mean'] = float(bias.mean())
            result['bias20_above0'] = float((bias > 0).mean() * 100)
        if 'bias_60' in tech.columns:
            bias60 = tech['bias_60'].dropna()
            result['bias60_mean'] = float(bias60.mean())
    vol = dfs.get('volatility')
    if vol is not None and 'atr_norm' in vol.columns:
        result['atr_norm'] = float(vol['atr_norm'].dropna().mean())
    risk = dfs.get('risk_factors')
    if risk is not None:
        for c in ['variance_20', 'variance_60']:
            if c in risk.columns:
                v = risk[c].dropna()
                if len(v) > 0:
                    result[c] = float(v.mean())
    raw = dfs.get('raw')
    if raw is not None:
        val_info = {}
        for prefix in ['pe_ratio','pb_ratio','ps_ratio']:
            col = f'raw_valuation_{prefix}_lag0'
            if col in raw.columns:
                v = raw[col].dropna()
                v = v[(v > 0) & (v < 1000)]
                if len(v) > 0:
                    val_info[f'{prefix}_mean'] = float(v.mean())
                    val_info[f'{prefix}_median'] = float(v.median())
        cap_col = 'raw_valuation_market_cap_lag0'
        if cap_col in raw.columns:
            v = raw[cap_col].dropna() / 1e8
            val_info['mkt_cap_mean'] = float(v.mean())
            val_info['mkt_cap_median'] = float(v.median())
        result['valuation'] = val_info
    return result

def analyze_factor_ic_latest(dfs):
    """Calculate factor IC using latest data"""
    # For new format, try to get return proxy
    rd = dfs.get('return_derived')
    if rd is None or 'price_change_5' not in rd.columns:
        return []
    tech = dfs.get('technical')
    mom = dfs.get('momentum')
    if tech is None:
        return []
    factors_pool = {
        'bias_20': tech.get('bias_20') if 'bias_20' in tech.columns else None,
        'bias_60': tech.get('bias_60') if 'bias_60' in tech.columns else None,
    }
    if mom is not None:
        factors_pool['cci_20'] = mom.get('cci_20') if 'cci_20' in mom.columns else None
        factors_pool['aroon_up_25'] = mom.get('aroon_up_25') if 'aroon_up_25' in mom.columns else None
    if 'sentiment' in dfs:
        sent = dfs['sentiment']
        if 'psy' in sent.columns:
            factors_pool['psy'] = sent['psy']

    factors_pool = {k: v for k, v in factors_pool.items() if v is not None}
    merged = rd[['symbol','price_change_5']].copy()
    for name, data in factors_pool.items():
        merged[name] = data.values
    merged = merged.dropna()

    ic_results = []
    for f in factors_pool:
        sub = merged[[f, 'price_change_5']].dropna()
        if len(sub) > 30 and sub[f].std() > 0 and sub['price_change_5'].std() > 0:
            ic, pval = stats.spearmanr(sub[f], sub['price_change_5'])
            ic_results.append({'factor': f, 'ic': round(ic, 4), 'abs_ic': round(abs(ic), 4),
                               'pval': round(pval, 6)})
    return sorted(ic_results, key=lambda x: x['abs_ic'], reverse=True)

def main():
    results = {}

    # Load index data across all dates
    print("Loading index data...")
    biz_dates = [d.strftime('%Y-%m-%d') for d in pd.date_range('2026-01-01', LATEST, freq='B')]
    idx_data = load_index_data(biz_dates)
    records = []
    for d, df in sorted(idx_data.items()):
        for _, row in df.iterrows():
            records.append({'date': pd.Timestamp(d), 'index_code': row['index_code'], 'close': row['close']})
    pdf = pd.DataFrame(records)
    pdf = pdf.sort_values(['index_code','date'])
    pdf['return'] = pdf.groupby('index_code')['close'].pct_change()

    print(f"Loaded {len(biz_dates)} dates, {pdf['index_code'].nunique()} indices")

    # 1. Index returns analysis
    results['indices'] = analyze_indices(pdf)

    # 2. Index time series
    results['index_timeseries'] = get_index_timeseries(pdf)

    # 3. Market sentiment / valuation across dates
    print("Loading factor data...")
    dates_to_check = [LATEST, WEEK_AGO, MONTH_AGO, QUARTER_AGO]
    results['market_by_date'] = {}
    for d in dates_to_check:
        dfs = load_factors(d)
        if dfs is None:
            print(f"  No data for {d}")
            continue
        if 'old' in dfs:
            info = analyze_old_format(dfs['old'], d)
            results['market_by_date'][d] = {'type': 'old', 'data': info}
        else:
            info = analyze_new_format(dfs, d)
            results['market_by_date'][d] = {'type': 'new', 'data': info}
        print(f"  {d}: {list(results['market_by_date'][d]['data'].keys())[:8]}...")

    # 4. Factor IC on latest
    latest_dfs = load_factors(LATEST)
    if latest_dfs and 'old' not in latest_dfs:
        ic_results = analyze_factor_ic_latest(latest_dfs)
        results['factor_ic'] = ic_results
        print(f"  Factor IC: {len(ic_results)} factors")

    # 5. Macro: bond yield, shibor
    for subdir, key in [('shibor_rate','shibor'), ('bond_yield','bond_yield')]:
        base = BASE / 'market_data/daily' / subdir
        try:
            dates_m = sorted([d.name.replace('date=','') for d in base.glob('date=*')])
            if dates_m:
                latest_m = dates_m[-1]
                df_m = pd.read_parquet(base / f'date={latest_m}/data.parquet')
                results[key] = {'latest_date': latest_m, 'columns': list(df_m.columns), 'sample': df_m.head(3).to_dict('records')}
        except:
            pass

    # 6. Industry data (latest available)
    try:
        ind_base = BASE / 'market_data/daily/industry_daily'
        ind_dates = sorted([d.name.replace('date=','') for d in ind_base.glob('date=*')])
        if ind_dates:
            latest_ind = ind_dates[-1]
            df_ind = pd.read_parquet(ind_base / f'date={latest_ind}/data.parquet')
            # Get top/bottom performers
            if 'pct_chg' in df_ind.columns:
                sorted_ind = df_ind.sort_values('pct_chg', ascending=False)
                results['industry'] = {
                    'date': latest_ind,
                    'top5': sorted_ind[['industry','pct_chg']].head(5).to_dict('records'),
                    'bottom5': sorted_ind[['industry','pct_chg']].tail(5).to_dict('records'),
                }
            results['industry_date'] = latest_ind
    except Exception as e:
        print(f"Industry error: {e}")

    # 7. Money flow trend
    try:
        mf_base = BASE / 'market_data/daily/north_money'
        mf_dates = sorted([d.name.replace('date=','') for d in mf_base.glob('date=*')])[-20:]
        mf_records = []
        for d in mf_dates:
            df_mf = pd.read_parquet(mf_base / f'date={d}/data.parquet')
            if 'net_amount' in df_mf.columns:
                total = df_mf['net_amount'].sum()
            elif 'net_buy_amount' in df_mf.columns:
                total = df_mf['net_buy_amount'].sum()
            else:
                total = None
            mf_records.append({'date': d, 'net_amount': float(total) if total is not None else None})
        results['north_money'] = mf_records
        print(f"  North money: {len(mf_records)} days")
    except Exception as e:
        print(f"North money error: {e}")

    Path('/tmp/market_analysis_results_v2.json').write_text(json.dumps(results, indent=2, default=str, ensure_ascii=False))
    print("\n===== ANALYSIS COMPLETE =====")
    print(f"Indices: {len(results.get('indices',{}))}")
    print(f"Dates with factor data: {list(results.get('market_by_date',{}).keys())}")
    print(f"IC factors: {len(results.get('factor_ic',[]))}")
    print(f"Industry date: {results.get('industry_date','N/A')}")

if __name__ == '__main__':
    main()
