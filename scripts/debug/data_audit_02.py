"""
Data Audit Phase 2: Deep quality checks
"""
import sys
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

from pathlib import Path
from collections import defaultdict
import pyarrow.dataset as ds
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pandas as pd
import time

from analysis_v2.core.config import MARKET_DATA_DIR

REPORT = []
def log(msg):
    REPORT.append(msg)
    print(msg)

t0 = time.time()

# ===== 1. SYMBOL FORMAT CONSISTENCY =====
log("=" * 80)
log("PHASE 2A: Symbol Format Audit")
log("=" * 80)

# Check industry symbols (they use .sh/.sz lowercase)
ind_path = MARKET_DATA_DIR / 'meta' / 'industry'
ind_ds = ds.dataset(str(ind_path), format='parquet')
ind_tbl = ind_ds.to_table(columns=['symbol'])
ind_symbols = pc.unique(ind_tbl.column('symbol')).to_pylist()
lowercase_syms = [s for s in ind_symbols if '.sh' in str(s).lower() or '.sz' in str(s).lower()]
log(f"Industry symbols sample (first 5): {ind_symbols[:5]}")
log(f"Lowercase suffix count: {len(lowercase_syms)}/{len(ind_symbols)}")
if lowercase_syms:
    sample = [s for s in lowercase_syms if any(str(s).endswith(x) for x in ['.sh', '.sz', '.SH', '.SZ'])][:10]
    log(f"  Sample: {sample}")

# Check stock_daily symbols
daily_path = MARKET_DATA_DIR / 'daily' / 'stock_daily'
daily_ds = ds.dataset(str(daily_path), format='parquet')
daily_tbl = daily_ds.to_table(columns=['symbol'], fragment_readahead=0)
daily_syms = pc.unique(daily_tbl.column('symbol')).to_pylist()
daily_upper = [s for s in daily_syms if '.SH' in str(s) or '.SZ' in str(s)]
log(f"\nStock daily symbols: first 5: {daily_syms[:5]}")
log(f"Uppercase suffix count: {len(daily_upper)}/{len(daily_syms)}")

# Cross-reference: symbols in industry but NOT in stock_daily (adjusted for case)
daily_set = set(str(s).upper() for s in daily_syms)
industry_set = set(str(s).upper() for s in ind_symbols)
missing_from_daily = industry_set - daily_set
missing_from_ind = daily_set - industry_set
log(f"\nSymbols in industry but NOT in stock_daily: {len(missing_from_daily)}")
if missing_from_daily:
    log(f"  Sample: {list(missing_from_daily)[:10]}")
log(f"Symbols in stock_daily but NOT in industry: {len(missing_from_ind)}")
if missing_from_ind:
    log(f"  Sample: {list(missing_from_ind)[:10]}")

# ===== 2. STOCK INFO QUALITY =====
log("\n" + "=" * 80)
log("PHASE 2B: Stock Info Quality")
log("=" * 80)

info_path = MARKET_DATA_DIR / 'meta' / 'stock_info'
info_ds = ds.dataset(str(info_path), format='parquet')
info_tbl = info_ds.to_table()
null_list_dates = pc.sum(pc.is_null(info_tbl.column('list_date'))).as_py()
total = info_tbl.num_rows
log(f"Stock info: {total} entries, null list_date: {null_list_dates}")
info_pd = info_tbl.to_pandas()
log(f"  Name nulls: {info_pd['name'].isna().sum()}")

# Check if symbols have .SH/.SZ suffix
no_suffix = info_pd[~info_pd['symbol'].str.contains(r'\.', regex=False)]
log(f"  Symbols WITHOUT exchange suffix: {len(no_suffix)} (sample: {no_suffix['symbol'].head(5).tolist()})")
with_suffix = info_pd[info_pd['symbol'].str.contains(r'\.', regex=False)]
log(f"  Symbols WITH exchange suffix: {len(with_suffix)} (sample: {with_suffix['symbol'].head(5).tolist()})")

# ===== 3. COLUMN COVERAGE IN FINANCIAL DATA =====
log("\n" + "=" * 80)
log("PHASE 2C: Financial Data Column Coverage")
log("=" * 80)

# What columns does the codebase actually USE?
# Check config for factor families - many require financial fields
# Check the factor computation code

# Check which critical columns are present
for name in ['financial_income', 'financial_balance', 'financial_cashflow', 'finance_indicators', 'goodwill']:
    d = MARKET_DATA_DIR / 'quarterly' / name
    if d.exists():
        dataset = ds.dataset(str(d), format='parquet')
        schema = dataset.schema
        actual = set(schema.names)
        rows = dataset.count_rows()
        
        critical_cols = {
            'financial_income': {'ebit','ebitda','operating_revenue','net_profit','eps','diluted_eps','total_shares','invest_income','fair_value_change_income','non_operating_income','non_operating_expense','income_tax_expense','research_expense','sale_expense','admin_expense','financial_expense'},
            'financial_balance': {'equity_parent','total_assets','total_liabilities','current_assets','current_liabilities','inventory','accounts_receivable','cash_equivalents','fixed_assets','intangible_assets','long_term_debt','short_term_loan'},
            'financial_cashflow': {'net_operate_cash_flow','free_cash_flow','capex','goods_service_cash','employee_cash','tax_cash','net_invest_cash_flow','net_finance_cash_flow','change_in_cash'},
            'finance_indicators': {'ebit','ebitda','roe','roa','gross_profit_margin','net_profit_margin','debt_to_asset','current_ratio','quick_ratio','eps','bps','revenue','net_profit'},
            'goodwill': {'goodwill','goodwill_impairment'},
        }.get(name, set())
        
        missing = critical_cols - actual
        present = critical_cols & actual
        log(f"\n{name}: {rows} rows, {len(actual)} cols, {len(present)}/{len(critical_cols)} critical cols present")
        if missing:
            log(f"  MISSING critical cols: {sorted(missing)}")
        
        # Sample 1 row to show actual col names
        tbl = dataset.to_table(columns=list(actual)[:3], fragment_readahead=0).slice(0, 1)
        if tbl.num_rows > 0:
            row = {c: str(tbl.column(c)[0].as_py())[:30] for c in tbl.schema.names}
            log(f"  Sample: {row}")

# ===== 4. DATE RANGE COVERAGE =====
log("\n" + "=" * 80)
log("PHASE 2D: Date Range Coverage")
log("=" * 80)

for name in ['stock_daily', 'stock_valuation', 'adj_factor', 'index_daily']:
    d = MARKET_DATA_DIR / 'daily' / name
    if d.exists():
        dataset = ds.dataset(str(d), format='parquet')
        rows = dataset.count_rows()
        
        # Read date column
        if name in ('adj_factor',):
            tbl = dataset.to_table(columns=['date', 'symbol'], fragment_readahead=0)
        else:
            tbl = dataset.to_table(columns=['date', 'symbol'], fragment_readahead=0)
        
        dates = pc.unique(tbl.column('date')).to_pylist()
        dates_sorted = sorted([d for d in dates if d is not None])
        
        n_syms = len(pc.unique(tbl.column('symbol')).to_pylist())
        
        log(f"{name}: {rows} rows, {n_syms} symbols, date range {str(dates_sorted[0])[:10]} to {str(dates_sorted[-1])[:10]} ({len(dates_sorted)} trading days)")

# ===== 5. CROSS TABLE SYMBOL ALIGNMENT =====
log("\n" + "=" * 80)
log("PHASE 2E: Cross-table Symbol Alignment")
log("=" * 80)

# Compare symbols across key datasets
tables_to_check = {
    'stock_daily': MARKET_DATA_DIR / 'daily' / 'stock_daily',
    'stock_valuation': MARKET_DATA_DIR / 'daily' / 'stock_valuation',
    'adj_factor': MARKET_DATA_DIR / 'daily' / 'adj_factor',
    'industry': MARKET_DATA_DIR / 'meta' / 'industry',
}

sym_sets = {}
for tname, tpath in tables_to_check.items():
    if tpath.exists():
        dataset = ds.dataset(str(tpath), format='parquet')
        tbl = dataset.to_table(columns=['symbol'])
        syms = set(str(s).upper() for s in pc.unique(tbl.column('symbol')).to_pylist())
        sym_sets[tname] = syms

# Union of all symbols
all_syms = set()
for s in sym_sets.values():
    all_syms |= s
log(f"Total unique symbols across all datasets: {len(all_syms)}")

for tname, syms in sorted(sym_sets.items()):
    missing = all_syms - syms
    extra = syms - all_syms
    log(f"{tname}: {len(syms)} symbols, missing {len(missing)}, extra {len(extra)}")

# Check stock_info symbols
info_syms = set(info_pd['symbol'].str.upper().tolist())
not_in_info = all_syms - info_syms
log(f"\nSymbols in daily data but NOT in stock_info: {len(not_in_info)}")
if not_in_info:
    log(f"  Sample: {sorted(not_in_info)[:20]}")

log(f"\nTotal audit time: {time.time()-t0:.1f}s")
