import argparse
import os
import re
import sys
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ── 商业端 (BigQuant) 数据清理 ──────────────────────────────────────
def clean_commercial_data(df: pd.DataFrame) -> pd.DataFrame:
    """移除商业端明显脏数据行。"""
    d = df.copy()
    bad_mask = pd.Series(False, index=d.index)

    for c in d.columns:
        if c in ('date', 'symbol', 'instrument', 'trade_date', 'is_suspended', 'is_st'):
            continue
        d[c] = pd.to_numeric(d[c], errors='coerce')

    # 1. cost_ttm=0 且 revenue>0 → 缺成本
    if 'operating_cost_ttm' in d.columns and 'operating_revenue_ttm' in d.columns:
        bad_mask |= ((d['operating_cost_ttm'] == 0) &
                     d['operating_revenue_ttm'].notna() &
                     (d['operating_revenue_ttm'] > 0))

    # 2. net_profit > revenue*2 → 数据矛盾
    if 'net_profit_ttm' in d.columns and 'operating_revenue_ttm' in d.columns:
        bad_mask |= (d['net_profit_ttm'].notna() &
                     d['operating_revenue_ttm'].notna() &
                     (d['net_profit_ttm'] > d['operating_revenue_ttm'] * 2))

    # 3. growth rate 极端值
    for gr_col in [c for c in d.columns if 'growth_rate' in c.lower()]:
        bad_mask |= (pd.to_numeric(d[gr_col], errors='coerce').abs() > 100)

    # 4. gross_profit=0 且 revenue>0 → 缺数据
    if 'gross_profit_ttm' in d.columns and 'operating_revenue_ttm' in d.columns:
        bad_mask |= ((d['gross_profit_ttm'] == 0) &
                     d['operating_revenue_ttm'].notna() &
                     (d['operating_revenue_ttm'] > 0))

    if bad_mask.any():
        n_bad = bad_mask.sum()
        print(f'  [CleanBigQuant] filtered {n_bad} bad rows: {list(d.index[bad_mask][:5])}...')
        d = d[~bad_mask]
    return d
from analysis_factors.factor_mapping import ALL_MAPPINGS

import os
A_DIR = os.environ.get("COMPARE_A_DIR", "data_cache/factors/2026")
B_DIR = os.environ.get("COMPARE_B_DIR", "data_cache/ml_data/factors/2026")

ANSI = {
    'GREEN':  '\033[92m',
    'YELLOW': '\033[93m',
    'RED':    '\033[91m',
    'CYAN':   '\033[96m',
    'BOLD':   '\033[1m',
    'GRAY':   '\033[90m',
    'RESET':  '\033[0m',
}

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='Compare A/B factor data across dates')
    p.add_argument('--all', action='store_true',
                   help='Compare ALL common dates (default: 3 sample dates)')
    p.add_argument('--dates', type=str, default=None,
                   help='Comma-separated dates, e.g. "2026-01-05,2026-03-05"')
    p.add_argument('--output', type=str, default=None,
                   help='Custom CSV output path (default: compare_report_YYYY-MM-DD.csv)')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalize_ticker(s):
    s = str(s).strip().upper()
    s = s.replace('.XSHE', '.SZ').replace('.XSHG', '.SH')
    return s


def load_a(date_str):
    path = os.path.join(A_DIR, date_str, 'factors.parquet')
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df['_ticker'] = [normalize_ticker(str(t)) for t in df['symbol']]
    drop = ['date', 'symbol', '_ticker']
    factor_cols = [c for c in df.columns if c not in drop]
    df = df.set_index('_ticker')
    df = df[factor_cols]
    df = df[~df.index.duplicated(keep='first')]
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated(keep='first')]
    return df


def load_b(date_str, clean=True):
    ds = date_str.replace('-', '')
    path = os.path.join(B_DIR, f'factors_{ds}.csv')
    if not os.path.exists(path):
        return pd.DataFrame()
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
    if clean:
        df = clean_commercial_data(df)
    return df


def factor_signature(name):
    n = name.strip().lower().replace('_', '')
    m = re.match(r'^([a-z]+?)(\d*)$', n)
    if m:
        return m.group(1), m.group(2)
    return n, ''


def build_mapping_pairs():
    pairs = []
    commercial_alias_map = {
        'vol5': 'vol_5', 'vol10': 'vol_10', 'vol20': 'vol_20',
        'vol60': 'vol_60', 'vol120': 'vol_120', 'vol240': 'vol_240',
        'davol5': 'davol_5', 'davol10': 'davol_10', 'davol20': 'davol_20',
        'vroc6': 'vroc_6', 'vroc12': 'vroc_12',
        'vstd10': 'vstd_10', 'vstd20': 'vstd_20',
        'vema5': 'vema_5', 'vema10': 'vema_10',
        'vema12': 'vema_12', 'vema26': 'vema_26',
        'vma5': 'vema_5', 'vma10': 'vema_10',
        'vma12': 'vema_12', 'vma26': 'vema_26',
        'tvma6': 'tvma_6', 'tvma20': 'tvma_20',
        'tvstd6': 'tvstd_6', 'tvstd20': 'tvstd_20',
        'trix5': 'trix_5', 'trix10': 'trix_10',
        'variance20': 'variance_20', 'variance60': 'variance_60', 'variance120': 'variance_120',
        'skewness20': 'skewness_20', 'skewness60': 'skewness_60', 'skewness120': 'skewness_120',
        'kurtosis20': 'kurtosis_20', 'kurtosis60': 'kurtosis_60', 'kurtosis120': 'kurtosis_120',
        'bias5': 'bias_5', 'bias10': 'bias_10', 'bias20': 'bias_20', 'bias60': 'bias_60',
        'roc6': 'roc_6', 'roc12': 'roc_12', 'roc20': 'roc_20', 'roc60': 'roc_60', 'roc120': 'roc_120',
        'cci10': 'cci_10', 'cci15': 'cci_15', 'cci20': 'cci_20', 'cci88': 'cci_88',
        'atr6': 'atr_6', 'atr14': 'atr_14',
        'emac10': 'emac_10', 'emac12': 'emac_12',
        'emac20': 'emac_20', 'emac26': 'emac_26',
        'emac60': 'emac_60', 'emac120': 'emac_120',
        'ema5': 'emac_5',
        'mac5': 'ma_5', 'mac10': 'ma_10', 'mac20': 'ma_20',
        'mac60': 'ma_60', 'mac120': 'ma_120',
        'rank1m': 'rank_1m',
        'price1m': 'price_1m', 'price3m': 'price_3m', 'price1y': 'price_1y',
        'volume1m': 'volume_1m',
        'arron_up_25': 'aroon_up_25', 'arron_down_25': 'aroon_down_25',
    }

    for m in ALL_MAPPINGS:
        if m.match_type == 'our_only':
            continue
        comm = m.comm_name.lower().strip()
        our = m.our_name.lower().strip() if m.our_name else None

        if our:
            pairs.append(('mapping_our', our, comm, m.match_type, m.category, m.note))

        if comm in commercial_alias_map:
            a_name = commercial_alias_map[comm]
            pairs.append(('mapping_alias', a_name, comm, m.match_type, m.category,
                          m.note + f' (via commercial alias {comm})'))

    return pairs


# Additional direct A→B column mappings not covered by factor_mapping.py
A_TO_B_DIRECT = {
    # Price ratio inverses (A uses Price/Earnings, B uses Earnings/Price)
    'pe_ratio': 'earnings_to_price_ratio',
    'pb_ratio': 'book_to_price_ratio',
    'ps_ratio': 'sales_to_price_ratio',
    'pcf_ratio': 'cash_flow_to_price_ratio',
}

# Kept empty — signature matching is safe for all patterns in this dataset
SIG_BLACKLIST = set()

mapping_pairs = build_mapping_pairs()


# ---------------------------------------------------------------------------
# Per-date analysis (returns results list + summary dict)
# ---------------------------------------------------------------------------

def analyze_date(date_str, verbose=True):
    df_a = load_a(date_str)
    df_b = load_b(date_str)

    common_tickers = sorted(set(df_a.index) & set(df_b.index))

    if verbose:
        print(f'\n{ANSI["BOLD"]}{ANSI["CYAN"]}=== {date_str} ==={ANSI["RESET"]}')
        print(f'  A: {df_a.shape[0]} stocks x {df_a.shape[1]} factors')
        print(f'  B: {df_b.shape[0]} stocks x {df_b.shape[1]} factors')
        print(f'  Common stocks (after normalization): {len(common_tickers)}')

    if len(common_tickers) == 0:
        if verbose:
            print(f'  A tickers sample: {list(df_a.index[:5])}')
            print(f'  B tickers sample: {list(df_b.index[:5])}')
        return [], {'n_matched': 0, 'n_good': 0, 'n_bad': 0, 'n_nan': 0,
                     'n_a_factors': df_a.shape[1], 'n_b_factors': df_b.shape[1],
                     'n_common_stocks': 0, 'grade': 'D'}

    cols_a = set(df_a.columns)
    cols_b = set(df_b.columns)
    matched = []
    used_a = set()
    used_b = set()

    match_type_counts = {}

    def register_match(ca, cb, mtype):
        if ca in used_a or cb in used_b:
            return False
        matched.append((ca, cb, mtype))
        used_a.add(ca)
        used_b.add(cb)
        match_type_counts[mtype] = match_type_counts.get(mtype, 0) + 1
        return True

    for ca in sorted(cols_a):
        if ca in cols_b:
            register_match(ca, ca, 'exact')

    for src, a_name, b_name, mtype, cat, note in sorted(mapping_pairs,
                                                         key=lambda x: x[3] == 'exact', reverse=True):
        if a_name in cols_a and b_name in cols_b and a_name not in used_a and b_name not in used_b:
            register_match(a_name, b_name, f'map_{mtype}')

    # Step 3: TA-Lib prefix stripping — try matching talib_X against B
    for ca in sorted(cols_a):
        if ca in used_a or not ca.startswith('talib_'):
            continue
        stripped = ca[6:]
        if stripped in cols_b and stripped not in used_b:
            if register_match(ca, stripped, 'talib_stripped'):
                continue
        # Try signature of stripped name against B
        ss = factor_signature(stripped)
        for cb in sorted(cols_b):
            if cb not in used_b and ss == factor_signature(cb):
                if register_match(ca, cb, 'talib_sig'):
                    break

    # Step 4: Direct A→B alias matching
    for ca in sorted(cols_a):
        if ca in used_a or ca not in A_TO_B_DIRECT:
            continue
        cb = A_TO_B_DIRECT[ca]
        if cb in cols_b and cb not in used_b:
            register_match(ca, cb, 'direct_alias')

    # Step 5: Signature match (underscore stripped + letter/digit split)
    sig_a_list = [(ca, factor_signature(ca)) for ca in sorted(cols_a) if ca not in used_a]
    sig_b_list = [(cb, factor_signature(cb)) for cb in sorted(cols_b) if cb not in used_b]
    sig_b_dict = {}
    for cb, sb in sig_b_list:
        sig_b_dict.setdefault(sb, []).append(cb)

    for ca, sa in sig_a_list:
        if sa in SIG_BLACKLIST:
            continue
        if sa in sig_b_dict:
            for cb in sig_b_dict[sa]:
                if register_match(ca, cb, 'signature'):
                    break

    # Step 6: No-underscore fallback — strip all underscores and try direct match
    for ca in sorted(cols_a):
        if ca in used_a or '_' not in ca:
            continue
        no_us = ca.replace('_', '')
        if no_us in cols_b and no_us not in used_b:
            register_match(ca, no_us, 'no_underscore')

    unmatched_a = [c for c in sorted(cols_a) if c not in used_a]
    unmatched_b = [c for c in sorted(cols_b) if c not in used_b]

    if verbose:
        print(f'  Matched: {len(matched)} ({", ".join(f"{v} {k}" for k, v in sorted(match_type_counts.items()))})')
        print(f'  Unmatched A: {len(unmatched_a)}, Unmatched B: {len(unmatched_b)}')
        if unmatched_a and len(unmatched_a) <= 30:
            print(f'    A: {unmatched_a}')
        if unmatched_b and len(unmatched_b) <= 30:
            print(f'    B: {unmatched_b}')

    results = []
    for ca, cb, mtype in matched:
        s_a_raw = df_a.loc[common_tickers, ca]
        s_b_raw = df_b.loc[common_tickers, cb]

        s_a = pd.to_numeric(s_a_raw, errors='coerce')
        s_b = pd.to_numeric(s_b_raw, errors='coerce')

        na_a = s_a.isna().mean()
        na_b = s_b.isna().mean()

        mask = s_a.notna() & s_b.notna()
        n_pair = mask.sum()
        if n_pair >= 10:
            corr = s_a[mask].corr(s_b[mask])
            spearman = s_a[mask].rank().corr(s_b[mask].rank())
            abs_diff_mean = (s_a - s_b).abs()[mask].mean()
            rel_diff_mean = ((s_a - s_b).abs() / (s_b.abs() + 1e-12))[mask].mean()
            exact_pct = (np.abs(s_a[mask] - s_b[mask]) < 1e-8).mean()
        else:
            corr = np.nan
            spearman = np.nan
            abs_diff_mean = np.nan
            rel_diff_mean = np.nan
            exact_pct = np.nan

        results.append({
            'date': date_str,
            'col_a': ca, 'col_b': cb, 'match_type': mtype,
            'nan_rate_a': na_a, 'nan_rate_b': na_b,
            'n_pairs': n_pair,
            'correlation': corr,
            'spearman': spearman,
            'abs_diff_mean': abs_diff_mean,
            'rel_diff_mean': rel_diff_mean,
            'exact_pct': exact_pct,
        })

    # --- Summaries ---
    n_matched = len(matched)
    bad_threshold = 0.95
    bad = [r for r in results if r['correlation'] is not None and not np.isnan(r['correlation'])
           and abs(r['correlation']) < bad_threshold]
    good = [r for r in results if r['correlation'] is not None and not np.isnan(r['correlation'])
            and abs(r['correlation']) >= bad_threshold]
    nan_corr = [r for r in results if r['correlation'] is None or np.isnan(r['correlation'])]

    n_good = len(good)
    n_bad = len(bad)
    n_nan = len(nan_corr)

    if n_matched > 0:
        pct_good = n_good / n_matched
        if n_nan == n_matched:
            grade = 'D'
        elif pct_good >= 0.95:
            grade = 'A'
        elif pct_good >= 0.80:
            grade = 'B'
        elif pct_good >= 0.60:
            grade = 'C'
        else:
            grade = 'D'
    else:
        grade = 'D'

    if verbose and len(results) > 0:
        print(f'\n  --- SUMMARY ---')
        print(f'  Perfect (|corr| >= 0.9999): {sum(1 for r in good if abs(r["correlation"]) >= 0.9999)}/{n_matched}')
        print(f'  Good    (|corr| >= {bad_threshold})  : {n_good}/{n_matched}')
        print(f'  Bad     (|corr| <  {bad_threshold})  : {n_bad}/{n_matched}')
        print(f'  NaN     (all missing)     : {n_nan}/{n_matched}')
        avg_corr = np.mean([r['correlation'] for r in good])
        avg_exact = np.mean([r['exact_pct'] for r in results if not np.isnan(r['exact_pct'])])
        print(f'  Mean corr    : {avg_corr:.4f}')
        print(f'  Mean exact%  : {avg_exact:.4f}')
        print(f'  Grade        : {color_grade(grade)}')

        if n_bad > 0:
            print(f'\n  --- LOW CORRELATION (<{bad_threshold}) ---')
            for row in sorted(bad, key=lambda x: abs(x['correlation']) if not np.isnan(x['correlation']) else -1):
                print(f'    {row["col_a"]:35s} <-> {row["col_b"]:35s} [{row["match_type"]:12s}]  '
                      f'corr={color_corr(row["correlation"])}  NaN_A={row["nan_rate_a"]:.3f} '
                      f'NaN_B={row["nan_rate_b"]:.3f}  abs_diff={row["abs_diff_mean"]:.4f}  '
                      f'rel_diff={row["rel_diff_mean"]:.4f}  n={row["n_pairs"]}')

        if n_nan > 0:
            print(f'\n  --- NaN CORRELATION (A all-NaN or n<10) ---')
            for row in nan_corr:
                print(f'    {row["col_a"]:35s} <-> {row["col_b"]:35s} [{row["match_type"]:12s}]  '
                      f'NaN_A={row["nan_rate_a"]:.3f}  NaN_B={row["nan_rate_b"]:.3f}  n={row["n_pairs"]}')

        df_r = pd.DataFrame(results)
        df_r = df_r.sort_values('correlation', key=abs, ascending=True, na_position='last')
        print(f'\n  --- ALL MATCHED PAIRS (by |corr|) ---')
        for _, row in df_r.iterrows():
            flag = ''
            if row['correlation'] is None or np.isnan(row['correlation']) or abs(row['correlation']) < bad_threshold:
                flag = '***'
            print(f'    {row["col_a"]:35s} <-> {row["col_b"]:35s} [{row["match_type"]:12s}]  '
                  f'corr={color_corr(row["correlation"])}  NaN_A={row["nan_rate_a"]:.3f} '
                  f'NaN_B={row["nan_rate_b"]:.3f}  exact%={row["exact_pct"]:.3f}  '
                  f'abs_diff={row["abs_diff_mean"]:.4f}  rel_diff={row["rel_diff_mean"]:.4f}  '
                  f'n={row["n_pairs"]:6d}  {flag}')

    if verbose and n_matched >= 1:
        ca, cb, _ = matched[0]
        print(f'\n  --- Raw sample: {ca} (A) vs {cb} (B) ---')
        comp = pd.DataFrame({
            'A': df_a.loc[common_tickers[:10], ca].values,
            'B': df_b.loc[common_tickers[:10], cb].values,
        }, index=common_tickers[:10])
        comp['diff'] = comp['A'] - comp['B']
        print(comp.to_string())

    summary = {
        'n_matched': n_matched,
        'n_good': n_good,
        'n_bad': n_bad,
        'n_nan': n_nan,
        'n_a_factors': df_a.shape[1],
        'n_b_factors': df_b.shape[1],
        'n_common_stocks': len(common_tickers),
        'grade': grade,
    }
    return results, summary


# ---------------------------------------------------------------------------
# Color helpers
# ---------------------------------------------------------------------------

def color_corr(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return f'{ANSI["RED"]}NaN{ANSI["RESET"]}'
    absv = abs(val)
    if absv >= 0.95:
        return f'{ANSI["GREEN"]}{val:+.4f}{ANSI["RESET"]}'
    elif absv >= 0.5:
        return f'{ANSI["YELLOW"]}{val:+.4f}{ANSI["RESET"]}'
    else:
        return f'{ANSI["RED"]}{val:+.4f}{ANSI["RESET"]}'


def color_grade(grade):
    colors = {'A': ANSI['GREEN'], 'B': ANSI['YELLOW'], 'C': ANSI['YELLOW'], 'D': ANSI['RED']}
    return f'{colors.get(grade, "")}{grade}{ANSI["RESET"]}'


def status_for_row(r):
    if r.correlation is None or (isinstance(r.correlation, float) and np.isnan(r.correlation)):
        return 'NaN'
    elif abs(r.correlation) >= 0.95:
        return 'PASS'
    else:
        return 'FAIL'


# ---------------------------------------------------------------------------
# Discover dates
# ---------------------------------------------------------------------------

def discover_dates():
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
    return common_dates


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_compare_dates(pick_dates, output_path=None, verbose=True):
    """Core logic: compare factor data for given dates, return results."""
    if output_path is None:
        today_str = datetime.now().strftime('%Y-%m-%d')
        import os
        from pathlib import Path
        proj_root = Path(__file__).resolve().parent
        cache_dir = proj_root / "data_cache" / "temp" / "compare"
        os.makedirs(cache_dir, exist_ok=True)
        output_path = str(cache_dir / f'compare_report_{today_str}.csv')

    print(f'{ANSI["BOLD"]}Common dates: {len(discover_dates())}, analyzing: {pick_dates}{ANSI["RESET"]}')
    print(f'Loaded {len(mapping_pairs)} mapping pairs from factor_mapping.py')
    print(f'Sig blacklist: {len(SIG_BLACKLIST)} known-mismatched patterns')
    print(f'Output CSV: {output_path}')
    print()

    all_results = []
    grade_summary = []

    for date_str in pick_dates:
        results, summary = analyze_date(date_str, verbose=verbose)
        all_results.extend(results)
        grade_summary.append({'date': date_str, **summary})
        print()

    if all_results:
        df_out = pd.DataFrame(all_results)
        df_out['status'] = df_out.apply(status_for_row, axis=1)
        df_out = df_out.sort_values(['date', 'correlation'], key=lambda c: abs(c) if c.name == 'correlation' else c,
                                    ascending=[True, True], na_position='last')
        cols = ['date', 'col_a', 'col_b', 'match_type', 'nan_rate_a', 'nan_rate_b',
                'n_pairs', 'correlation', 'abs_diff_mean', 'rel_diff_mean', 'exact_pct', 'status']
        df_out[cols].to_csv(output_path, index=False, float_format='%.6f')
        print(f'{ANSI["GREEN"]}{ANSI["BOLD"]}Report saved to {output_path}{ANSI["RESET"]}')
        print(f'  {len(df_out)} rows, {len(pick_dates)} dates')

    if grade_summary:
        print(f'\n{ANSI["BOLD"]}{ANSI["CYAN"]}--- DATE GRADES ---{ANSI["RESET"]}')
        for gs in grade_summary:
            g = gs['grade']
            pct = gs['n_good'] / max(gs['n_matched'], 1)
            print(f'  {gs["date"]}  Grade: {color_grade(g)}  '
                  f'Good: {gs["n_good"]}/{gs["n_matched"]} ({pct:.1%})  '
                  f'Bad: {gs["n_bad"]}  NaN: {gs["n_nan"]}  '
                  f'A-factors: {gs["n_a_factors"]}  B-factors: {gs["n_b_factors"]}  '
                  f'Stocks: {gs["n_common_stocks"]}')
    print()


def main():
    args = parse_args()
    common_dates = discover_dates()

    if not common_dates:
        print(f'{ANSI["RED"]}No common dates found between A and B.{ANSI["RESET"]}')
        sys.exit(1)

    if args.dates:
        pick_dates = [d.strip() for d in args.dates.split(',')]
        invalid = [d for d in pick_dates if d not in common_dates]
        if invalid:
            print(f'{ANSI["RED"]}Dates not found in common dates: {invalid}{ANSI["RESET"]}')
            print(f'  Available: {common_dates[0]} ... {common_dates[-1]} ({len(common_dates)} dates)')
            sys.exit(1)
    elif args.all:
        pick_dates = common_dates
    else:
        pick_dates = [common_dates[0], common_dates[len(common_dates) // 2], common_dates[-1]]

    run_compare_dates(pick_dates, args.output)


if __name__ == '__main__':
    main()
