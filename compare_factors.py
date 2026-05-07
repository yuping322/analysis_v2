import pandas as pd
import numpy as np
import os, re
from datetime import datetime

A_DIR = '/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/factors/2026'
B_DIR = '/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/ml_data/factors/2026'

dates_a = set(os.listdir(A_DIR))

dates_b_files = [f for f in os.listdir(B_DIR) if f.endswith('.csv')]
dates_b = set()
for f in dates_b_files:
    m = re.search(r'(\d{8})', f)
    if m:
        ds = m.group(1)
        dt = datetime.strptime(ds, '%Y%m%d').strftime('%Y-%m-%d')
        dates_b.add(dt)

common_dates = sorted(dates_a & dates_b)
pick_dates = [common_dates[0], common_dates[len(common_dates)//2], common_dates[-1]]
print(f'Common dates: {len(common_dates)}, analyzing: {pick_dates}')
print()

def normalize_ticker(s):
    s = str(s).strip().upper()
    s = s.replace('.XSHE', '.SZ').replace('.XSHG', '.SH')
    return s

def load_a(date_str):
    path = os.path.join(A_DIR, date_str, 'factors.parquet')
    df = pd.read_parquet(path)
    # ticker is in 'symbol' column
    df['_ticker'] = [normalize_ticker(str(t)) for t in df['symbol']]
    # drop non-factor columns
    drop = ['date', 'symbol', '_ticker']
    factor_cols = [c for c in df.columns if c not in drop]
    df = df.set_index('_ticker')
    df = df[factor_cols]
    df = df[~df.index.duplicated(keep='first')]
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated(keep='first')]
    return df

def load_b(date_str):
    ds = date_str.replace('-', '')
    path = os.path.join(B_DIR, f'factors_{ds}.csv')
    df = pd.read_csv(path)
    df['_ticker'] = [normalize_ticker(str(t)) for t in df['instrument']]
    drop = ['instrument', 'trade_date', 'is_suspended', 'is_st', 'risk_flag', 'is_limit',
            'open', 'high', 'low', 'close', 'volume', 'amount', '_ticker']
    factor_cols = [c for c in df.columns if c not in drop]
    df = df.set_index('_ticker')
    df = df[factor_cols]
    df = df[~df.index.duplicated(keep='first')]
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated(keep='first')]
    return df

def factor_signature(name):
    n = name.strip().lower().replace('_', '')
    m = re.match(r'^([a-z]+?)(\d*)$', n)
    if m:
        return m.group(1), m.group(2)
    return n, ''

for date_str in pick_dates:
    print(f'=== {date_str} ===')
    df_a = load_a(date_str)
    df_b = load_b(date_str)

    common_tickers = sorted(set(df_a.index) & set(df_b.index))
    print(f'  A: {df_a.shape[0]} stocks x {df_a.shape[1]} factors')
    print(f'  B: {df_b.shape[0]} stocks x {df_b.shape[1]} factors')
    print(f'  Common stocks (after normalization): {len(common_tickers)}')

    if len(common_tickers) == 0:
        print(f'  A tickers sample: {list(df_a.index[:5])}')
        print(f'  B tickers sample: {list(df_b.index[:5])}')
        print()
        continue

    cols_a = list(df_a.columns)
    cols_b = list(df_b.columns)

    matched = []
    used_b = set()

    # Pass 1: exact name match
    for ca in cols_a:
        if ca in cols_b and ca not in used_b:
            matched.append((ca, ca, 'exact'))
            used_b.add(ca)

    # Pass 2: signature match
    sig_a = {ca: factor_signature(ca) for ca in cols_a}
    sig_b = {cb: factor_signature(cb) for cb in cols_b}
    for ca in cols_a:
        if any(m[0] == ca for m in matched):
            continue
        sa_base, sa_nums = sig_a[ca]
        for cb in cols_b:
            if cb in used_b:
                continue
            sb_base, sb_nums = sig_b[cb]
            if sa_base == sb_base and sa_nums == sb_nums:
                matched.append((ca, cb, 'signature'))
                used_b.add(cb)
                break

    # Pass 3: known aliases
    alias_pairs = [
        ('ma_5', 'mac5'), ('ma_10', 'mac10'), ('ma_20', 'mac20'),
        ('ma_60', 'mac60'), ('ma_120', 'mac120'),
        ('rsi_6', 'rsi6'), ('rsi_14', 'rsi14'), ('rsi_24', 'rsi24'),
        ('cci_14', 'cci15'),
        ('bias_6', 'bias6'), ('bias_12', 'bias12'), ('bias_24', 'bias24'),
    ]
    for aa, bb in alias_pairs:
        if aa in cols_a and bb in cols_b and aa not in [m[0] for m in matched] and bb not in used_b:
            matched.append((aa, bb, 'alias'))
            used_b.add(bb)

    unmatched_a = [c for c in cols_a if c not in [m[0] for m in matched]]
    unmatched_b = [c for c in cols_b if c not in [m[1] for m in matched]]

    print(f'  Matched: {len(matched)} (exact: {sum(1 for m in matched if m[2]=="exact")}, '
          f'sig: {sum(1 for m in matched if m[2]=="signature")}, '
          f'alias: {sum(1 for m in matched if m[2]=="alias")})')
    print(f'  Unmatched A: {len(unmatched_a)}, Unmatched B: {len(unmatched_b)}')

    # Compute correlations
    results = []
    for ca, cb, mtype in matched:
        s_a = pd.to_numeric(df_a.loc[common_tickers, ca], errors='coerce')
        s_b = pd.to_numeric(df_b.loc[common_tickers, cb], errors='coerce')

        na_a = s_a.isna().mean()
        na_b = s_b.isna().mean()

        mask = s_a.notna() & s_b.notna()
        n_pair = mask.sum()
        if n_pair >= 10:
            corr = s_a[mask].corr(s_b[mask])
            abs_diff_mean = (s_a - s_b).abs()[mask].mean()
            abs_diff_max = (s_a - s_b).abs()[mask].max()
            pct_diff_median = ((s_a - s_b).abs() / (s_b.abs() + 1e-12))[mask].median()
            exact_pct = (np.abs(s_a[mask] - s_b[mask]) < 1e-8).mean()
        else:
            corr = np.nan
            abs_diff_mean = np.nan
            abs_diff_max = np.nan
            pct_diff_median = np.nan
            exact_pct = np.nan

        results.append({
            'col_a': ca, 'col_b': cb, 'match_type': mtype,
            'nan_rate_a': na_a, 'nan_rate_b': na_b,
            'n_pairs': n_pair,
            'correlation': corr,
            'abs_diff_mean': abs_diff_mean,
            'abs_diff_max': abs_diff_max,
            'pct_diff_median': pct_diff_median,
            'exact_pct': exact_pct,
        })

    df_r = pd.DataFrame(results)
    df_r = df_r.sort_values('correlation', key=abs, ascending=True, na_position='last')

    if len(df_r) > 0:
        perfect = df_r[df_r['correlation'].abs() > 0.9999]
        bad = df_r[df_r['correlation'].abs() < 0.95]
        nan_corr = df_r[df_r['correlation'].isna()]

        print(f'\n  --- SUMMARY ---')
        print(f'  |Corr| == 1.0000 : {len(perfect)}/{len(df_r)}')
        print(f'  |Corr| < 0.95   : {len(bad)}/{len(df_r)}')
        print(f'  Corr is NaN     : {len(nan_corr)}/{len(df_r)}')
        print(f'  Mean corr       : {df_r["correlation"].mean():.4f}')
        print(f'  Mean exact%     : {df_r["exact_pct"].mean():.4f}')
        print(f'  Mean abs_diff   : {df_r["abs_diff_mean"].mean():.6f}')

        if len(bad) > 0:
            print(f'\n  --- LOW CORRELATION (<0.95) ---')
            for _, row in bad.iterrows():
                print(f'    {row["col_a"]:25s} <-> {row["col_b"]:25s} [{row["match_type"]:8s}]  '
                      f'corr={row["correlation"]:+.4f}  NaN_A={row["nan_rate_a"]:.3f} '
                      f'NaN_B={row["nan_rate_b"]:.3f}  abs_diff={row["abs_diff_mean"]:.6f}  n={row["n_pairs"]}')

        if len(nan_corr) > 0:
            print(f'\n  --- NaN CORRELATION ---')
            for _, row in nan_corr.iterrows():
                print(f'    {row["col_a"]:25s} <-> {row["col_b"]:25s}  NaN_A={row["nan_rate_a"]:.3f}  NaN_B={row["nan_rate_b"]:.3f}')

        # Show ALL
        print(f'\n  --- ALL MATCHED PAIRS (by |corr|) ---')
        for _, row in df_r.iterrows():
            flag = '***' if abs(row['correlation']) < 0.95 else ''
            print(f'    {row["col_a"]:25s} <-> {row["col_b"]:25s} [{row["match_type"]:8s}]  '
                  f'corr={row["correlation"]:+.4f}  NaN_A={row["nan_rate_a"]:.3f} '
                  f'NaN_B={row["nan_rate_b"]:.3f}  exact%={row["exact_pct"]:.3f}  '
                  f'abs_diff={row["abs_diff_mean"]:.6f}  n={row["n_pairs"]:6d}  {flag}')

    # Raw sample
    if len(matched) >= 1:
        ca, cb, _ = matched[0]
        print(f'\n  --- Raw sample: {ca} (A) vs {cb} (B) ---')
        comp = pd.DataFrame({
            'A': df_a.loc[common_tickers[:10], ca].values,
            'B': df_b.loc[common_tickers[:10], cb].values,
        }, index=common_tickers[:10])
        comp['diff'] = comp['A'] - comp['B']
        print(comp.to_string())

    print()
    print()
