"""快速补算财务因子 — 只算金融因子，与已有 parquet merge

策略:
1. 加载已有 factor parquet
2. 只计算不在 parquet 中（或全NaN）的财务因子
3. 向量化并发: 因子级并行 (ThreadPoolExecutor, 8 workers)
4. 与已有列 merge 后写回
5. 多日期按时间顺序处理

用法:
    python backfill_financial_factors.py                          # 补所有缺失日期
    python backfill_financial_factors.py --date 2026-04-29        # 单个日期
    python backfill_financial_factors.py --dry-run                # 预览补哪些日期
"""
import os, sys, time, glob, warnings, logging, concurrent.futures
from pathlib import Path
from functools import partial

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

logging.basicConfig(level=logging.WARNING, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')
os.environ['TQDM_DISABLE'] = '1'

# ── 配置 ────────────────────────────────────────────────────────
PROJ_ROOT = Path(__file__).resolve().parent
FACTOR_CACHE_DIR = PROJ_ROOT / 'data_cache' / 'factors'
SYMBOL_FILE = PROJ_ROOT / 'data_cache' / 'ml_data' / 'factors' / 'commercial_symbols.txt'
N_WORKERS = 8
LOOKBACK_DAYS = 250


def _init():
    from analysis_v2.factor_compute.data import init_data_source
    from analysis_v2.data.session_cache import SessionDataSource
    from analysis_v2.data.abstract_data_source import DataSourceContext
    from analysis_v2.factors.base import FactorRegistry

    base_ds = init_data_source()
    with open(SYMBOL_FILE) as f:
        symbols = sorted(line.strip() for line in f if line.strip())
    print(f'Symbols: {len(symbols)}', flush=True)

    print(f'Preloading session...', flush=True)
    session = SessionDataSource(base_ds, symbols, end_date='2026-05-09')
    DataSourceContext.set_data_source(session)
    print(f'  Income: {len(session._financial_income)}, '
          f'Balance: {len(session._financial_balance)}, '
          f'Cashflow: {len(session._financial_cashflow)}', flush=True)

    return session, symbols


def _get_financial_factors():
    """Return list of financial factor names (TTM, growth, ratio)."""
    from analysis_v2.factors.base import FactorRegistry

    keywords = ['_ttm', '_growth', '_growth_rate', '_yoy',
                '_margin', '_ratio', '_turnover',
                'eps_', 'ebit', 'ebitda',
                'profit_margin', 'gross_income', 'cash_rate',
                '_per_share', 'roe_ttm', 'roa_ttm', 'roic_ttm',
                'operating_', 'sale_expense', 'admin_',
                'np_parent_company_owners', 'total_profit',
                'operating_profit_ttm', 'operating_cost',
                'financial_assets', 'interest_',
                'goods_service', 'goods_sale',
                'value_change', 'asset_impairment',
                'net_invest_cash', 'net_finance_cash',
                'net_operate_cash', 'net_working',
                'non_operating', 'administration_expense',
                'retained_profit', 'surplus_reserve',
                'capital_reserve', 'cash_and_equivalents',
                'fixed_asset_ratio', 'intangible_asset_ratio',
                'non_current_asset_ratio',
                'account_receivable', 'accounts_payable',
                'inventory_turnover',
                'current_ratio', 'quick_ratio', 'super_quick_ratio',
                'debt_to_', 'equity_to_', 'sales_to_',
                'cash_flow_to_', 'cfo_to_', 'earnings_to_',
                'book_to_', 'earnings_yield',
                'long_debt', 'long_term_debt',
                'adjusted_profit', 'non_recurring',
                'net_debt', 'financial_liability',
                'book_leverage', 'market_leverage',
                'DEGM', 'DSRI', 'GMI', 'LVGI', 'MLEV', 'SGI', 'SGAI',
    ]

    all_factors = FactorRegistry.list_factors()
    fin_factors = []
    for name in all_factors:
        try:
            inst = FactorRegistry.get(name)
            if inst is None or inst.category == 'intraday':
                continue
        except ValueError:
            continue
        if any(kw in name.lower() for kw in keywords):
            fin_factors.append(name)

    # 去重 + 排除多列因子
    skip = {'macd', 'kdj', 'boll', 'adx', 'atr'}
    result = sorted(set(fin_factors) - skip)
    return result


def _get_dates_to_process(date_filter=None):
    """List all dates from factor cache that need processing."""
    if date_filter:
        path = FACTOR_CACHE_DIR / date_filter[:4] / date_filter / 'factors.parquet'
        if path.exists():
            return [date_filter]
        return []

    all_years = sorted(os.listdir(FACTOR_CACHE_DIR))
    dates = []
    for y in all_years:
        y_dir = FACTOR_CACHE_DIR / y
        if not y_dir.is_dir():
            continue
        for d in sorted(os.listdir(y_dir)):
            fp = y_dir / d / 'factors.parquet'
            if fp.exists():
                dates.append(d)
    return dates


def _check_missing_factors(date, fin_factor_set):
    """Return factors that are missing or all-NaN in the existing parquet."""
    fp = FACTOR_CACHE_DIR / date[:4] / date / 'factors.parquet'
    if not fp.exists():
        return list(fin_factor_set)

    try:
        existing_cols = set(pq.read_schema(str(fp)).names)
    except Exception:
        return list(fin_factor_set)

    missing_cols = fin_factor_set - existing_cols
    if missing_cols:
        return list(missing_cols)

    # Check which columns are all NaN
    df = pd.read_parquet(fp, columns=list(fin_factor_set & existing_cols))
    all_nan = [c for c in df.columns if df[c].notna().sum() == 0]
    return all_nan


def _process_date(date, fin_factor_set, session, symbols):
    """Compute missing financial factors for a date and merge into existing parquet."""
    from analysis_v2.factors.base import FactorRegistry
    from analysis_v2.core.cache import FactorStore

    t0 = time.time()

    # Determine which factors need computing
    missing = _check_missing_factors(date, fin_factor_set)
    if not missing:
        return 'SKIP', 0, len(fin_factor_set)

    # Compute missing factors via batch
    results = FactorRegistry.compute_factors_batch(
        names=missing, symbols=symbols,
        end_date=date, count=LOOKBACK_DAYS,
    )

    # Build per-symbol result dict
    from analysis_v2.factor_compute.computer import FactorComputer
    computer = FactorComputer(postprocess={})
    merged = computer._merge_results(results, date, symbols)

    if merged.empty:
        return 'SKIP-EMPTY', 0, len(missing)

    # Load existing parquet and merge
    fp = FACTOR_CACHE_DIR / date[:4] / date / 'factors.parquet'
    if fp.exists():
        existing = pd.read_parquet(fp)
        # Only keep columns not already in existing
        new_cols = [c for c in merged.columns if c not in existing.columns]
        if new_cols:
            existing = existing.merge(
                merged[['date', 'symbol'] + new_cols],
                on=['date', 'symbol'], how='left'
            )
    else:
        existing = merged

    # Write
    store = FactorStore(FACTOR_CACHE_DIR)
    store.merge_and_write(date, existing, {'factor_count': len(existing.columns) - 2})

    elapsed = time.time() - t0
    nn = sum(merged[c].notna().sum() for c in merged.columns if c not in ('date', 'symbol'))
    return 'OK', len(missing), elapsed, nn


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--date', type=str, help='Single date to process')
    p.add_argument('--dry-run', action='store_true', help='Preview only')
    args = p.parse_args()

    session, symbols = _init()
    fin_factors = _get_financial_factors()
    fin_set = set(fin_factors)
    print(f'Financial factors: {len(fin_set)}', flush=True)

    dates = _get_dates_to_process(args.date)
    if args.date:
        dates = [d for d in dates if d == args.date]
    print(f'Dates to process: {len(dates)}', flush=True)

    if args.dry_run:
        for d in dates[:10]:
            missing = _check_missing_factors(d, fin_set)
            print(f'  {d}: {len(missing)} factors to compute')
        return

    # Process dates
    for idx, date in enumerate(dates):
        try:
            status, n, *extra = _process_date(date, fin_set, session, symbols)
            if status == 'OK':
                print(f'[{idx+1}/{len(dates)}] {date}: OK {n} factors, {extra[0]:.0f}s')
            elif status == 'SKIP':
                print(f'[{idx+1}/{len(dates)}] {date}: SKIP (all {n} factors complete)')
            else:
                print(f'[{idx+1}/{len(dates)}] {date}: {status}')
        except Exception as e:
            print(f'[{idx+1}/{len(dates)}] {date}: FAILED {e}')


if __name__ == '__main__':
    main()
