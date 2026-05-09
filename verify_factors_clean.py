"""因子对标验证 — 两头数据清洗 + Pearson/Spearman 双校验

对商业端和自算端分别做数据清理，计算清洗前后的相关性变化。
"""
import pandas as pd, numpy as np, argparse
from pathlib import Path

PROJ = Path(__file__).resolve().parent
FACTOR_DIR = PROJ / 'data_cache' / 'factors'
COMM_DIR = PROJ / 'data_cache' / 'ml_data' / 'factors'


def load_our(date):
    fp = FACTOR_DIR / date[:4] / date / 'factors.parquet'
    df = pd.read_parquet(fp)
    df = df.drop_duplicates(subset='symbol', keep='first')
    df['symbol'] = df['symbol'].str.strip()
    return df.set_index('symbol').sort_index()


def load_comm(date):
    ds = date.replace('-', '')
    fp = COMM_DIR / date[:4] / f'factors_{ds}.csv'
    df = pd.read_csv(fp)
    df['symbol'] = df['instrument'].str.replace('.XSHE', '.SZ').str.replace('.XSHG', '.SH')
    df = df.drop_duplicates(subset='symbol', keep='first').set_index('symbol').sort_index()
    return df


def clean_our(df):
    """自算端：去除无限值和异常大的值"""
    d = df.copy()
    for c in d.columns:
        if c in ('symbol', 'date', 'instrument', 'trade_date'):
            continue
        d[c] = pd.to_numeric(d[c], errors='coerce')
        d[c] = d[c].replace([np.inf, -np.inf], np.nan)
    return d


def clean_comm(df):
    """商业端 (BigQuant)：移除明显脏数据"""
    d = df.copy()
    for c in d.columns:
        if c in ('symbol', 'date', 'instrument', 'trade_date'):
            continue
        d[c] = pd.to_numeric(d[c], errors='coerce')
        d[c] = d[c].replace([np.inf, -np.inf], np.nan)

    # 标记异常行
    bad_mask = pd.Series(False, index=d.index)

    # 1. cost_ttm = 0 且 revenue_ttm > 0 → 缺数据
    if 'operating_cost_ttm' in d.columns and 'operating_revenue_ttm' in d.columns:
        bad_mask |= (d['operating_cost_ttm'] == 0) & (d['operating_revenue_ttm'].notna()) & (d['operating_revenue_ttm'] > 0)

    # 2. net_profit_ttm > operating_revenue_ttm * 2 → 数据矛盾
    if 'net_profit_ttm' in d.columns and 'operating_revenue_ttm' in d.columns:
        bad_mask |= (d['net_profit_ttm'].notna() & d['operating_revenue_ttm'].notna() &
                     (d['net_profit_ttm'] > d['operating_revenue_ttm'] * 2))

    # 3. growth rate 异常 (> 100 或 < -1 即跌幅 >100%)
    for gr_col in [c for c in d.columns if 'growth_rate' in c.lower()]:
        bad_mask |= (pd.to_numeric(d[gr_col], errors='coerce').abs() > 100)

    # 4. gross_profit_ttm = 0 且 revenue_ttm > 0 → 缺数据
    if 'gross_profit_ttm' in d.columns and 'operating_revenue_ttm' in d.columns:
        bad_mask |= (d['gross_profit_ttm'] == 0) & (d['operating_revenue_ttm'].notna()) & (d['operating_revenue_ttm'] > 0)

    n_bad = bad_mask.sum()
    if n_bad > 0:
        print(f'  [CleanBigQuant] filtered {n_bad} bad rows:')
        for sym in d.index[bad_mask][:5]:
            reasons = []
            if 'operating_cost_ttm' in d.columns:
                if pd.notna(d.loc[sym, 'operating_cost_ttm']) and d.loc[sym, 'operating_cost_ttm'] == 0:
                    reasons.append('COST=0')
            if 'gross_profit_ttm' in d.columns:
                if pd.notna(d.loc[sym, 'gross_profit_ttm']) and d.loc[sym, 'gross_profit_ttm'] == 0:
                    reasons.append('GP=0')
            print(f'    {sym}: {",".join(reasons) if reasons else "GROWTH_EXTREME"}')
        d = d[~bad_mask]

    return d


def compare(date, clean=True):
    print(f'=== {date} ===')
    our = clean_our(load_our(date))
    comm = clean_comm(load_comm(date)) if clean else load_comm(date)

    common = our.index.intersection(comm.index)
    our = our.loc[common]
    comm = comm.loc[common]

    factor_cols = sorted(set(our.columns) & set(comm.columns) -
                         {'symbol', 'date', 'instrument', 'trade_date', 'is_suspended', 'is_st', 'risk_flag', 'is_limit'})

    # 按类别分组
    ttm_cols = [c for c in factor_cols if '_ttm' in c.lower()]
    growth_cols = [c for c in factor_cols if 'growth' in c.lower() or '_yoy' in c.lower()]
    ratio_cols = [c for c in factor_cols if any(k in c.lower() for k in ['_ratio', '_margin', '_per_share']) or c in ('eps_ttm',)]
    other_cols = [c for c in factor_cols if c not in ttm_cols and c not in growth_cols and c not in ratio_cols]

    groups = {
        '═══ TTM 因子 ═══': ttm_cols,
        '═══ 增长率 ═══': growth_cols,
        '═══ 比率/每股 ═══': ratio_cols,
        '═══ 其他 ═══': other_cols[:30],
    }

    for group_name, cols in groups.items():
        print(f'\n{group_name}')
        print(f'  {"Factor":40s} {"n":>5s}  {"Pearson":>8s}  {"Spearman":>8s}  {"Status":>6s}')
        print(f'  {"-"*72}')
        for col in sorted(cols):
            a = pd.to_numeric(our[col], errors='coerce')
            b = pd.to_numeric(comm[col], errors='coerce')
            m = a.notna() & b.notna()
            n = m.sum()
            if n < 5:
                continue
            pearson = a[m].corr(b[m])
            spearman = a[m].rank().corr(b[m].rank())
            if pearson > 0.99:
                status = '✅'
            elif pearson > 0.90:
                status = '⚠️'
            elif pearson > 0.5:
                status = '❌'
            else:
                status = '💀'
            print(f'  {col:40s} {n:>5d}  {pearson:>8.4f}  {spearman:>8.4f}  {status:>6s}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--date', default='2026-04-29')
    p.add_argument('--no-clean', action='store_true', help='Skip BigQuant cleaning')
    args = p.parse_args()
    compare(args.date, clean=not args.no_clean)
