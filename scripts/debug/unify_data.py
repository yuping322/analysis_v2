#!/usr/bin/env python3
"""
全面数据统一脚本：
  Phase 1: Schema定义统一 - 在缺少 `_source` 的 schema 定义中添加 `_source: string`
  Phase 2: 数据列清理 - 删除多余列（market_spot, fund_portfolio, industry, block_trade）
  Phase 3: 缺失数据下载 - re-download top10_float_shareholders, 尝试下载22个缺失表
  Phase 4: 验证 - 重新运行 analyze_data.py
"""
import os
import re
import sys
import time
import subprocess
import duckdb
import pyarrow.parquet as pq
import shutil

PROJECT = '/Users/fengzhi/Downloads/git2/analysis_v2'
CACHE = os.path.join(PROJECT, 'data_cache', 'market_data')
SCHEMA_DIR = os.path.join(PROJECT, 'analysis_v2', 'core', 'schemas')

os.chdir(PROJECT)
sys.path.insert(0, PROJECT)

# ================================================================
#  Phase 1: 修复 Schema 定义 — 在缺少 `_source` 的表中添加
# ================================================================
print('=' * 60)
print('Phase 1: 修复 Schema 定义 — 添加 _source 列')
print('=' * 60)

# 在数据中有 _source 但 schema 中没有的表列表（来自分析结果）
tables_needing_source = {
    'adj_factor', 'ah_premium', 'analyst_forecast', 'analyst_report',
    'audit_opinion', 'block_deal_summary', 'bond_yield', 'commodity_futures_daily',
    'concept_list', 'concept_sentiment', 'convert_bond_list', 'cpi_data',
    'crude_oil', 'currency_exchange_rate', 'daily_basic', 'dividend',
    'dragon_tiger_detail', 'equity_pledge', 'etf_hist', 'etf_list',
    'finance_indicators', 'financial_balance', 'financial_cashflow',
    'financial_income', 'foreign_trade', 'fund_list', 'fund_nav',
    'fund_portfolio', 'gdp_data', 'gold_price', 'goodwill',
    'index_monthly', 'index_valuation', 'index_weekly', 'index_weight',
    'industry', 'industry_daily', 'industry_news_sentiment',
    'insider_trade', 'institution_holdings', 'institutional_research',
    'limit_down_pool', 'limit_stats', 'lof_list', 'm2_supply',
    'macro_indicator', 'major_contract', 'margin_trading', 'market_spot',
    'name_history', 'north_holdings', 'performance_express',
    'performance_forecast', 'pmi_index', 'ppi_data', 'repurchase',
    'restricted_release', 'revenue_composition', 'share_structure',
    'shareholder', 'shareholder_changes', 'shibor_rate', 'social_financing',
    'st_history', 'stk_limit_price', 'stock_announcement', 'stock_info',
    'stock_minute', 'stock_monthly', 'stock_weekly', 'top_shareholders',
    'trading_calendar', 'block_trade', 'dividend_detail',
    'index_daily_basic', 'index_minute', 'north_money',
    'stock_daily', 'stock_valuation', 'index_components',
    'index_spot', 'money_flow', 'news_sentiment_daily',
    'limit_up_pool', 'limit_data', 'dragon_tiger',
}

# Regex patterns for matching CacheTable definitions
SOURCE_LINE = '        "_source": "string",'

# Read all schema .py files and find CacheTable definitions missing _source
schema_files = {
    'daily.py': os.path.join(SCHEMA_DIR, 'daily.py'),
    'quarterly.py': os.path.join(SCHEMA_DIR, 'quarterly.py'),
    'event.py': os.path.join(SCHEMA_DIR, 'event.py'),
    'meta.py': os.path.join(SCHEMA_DIR, 'meta.py'),
    'snapshot.py': os.path.join(SCHEMA_DIR, 'snapshot.py'),
    'monthly.py': os.path.join(SCHEMA_DIR, 'monthly.py'),
    'news_event.py': os.path.join(SCHEMA_DIR, 'news_event.py'),
}

changes = 0
for fn, fpath in schema_files.items():
    with open(fpath) as f:
        content = f.read()
    
    # Find all CacheTable definitions by searching for "name="XXX"," pattern
    # Then check if "schema={" exists and if _source is in the schema block
    # Split by "CacheTable(" to find each definition
    parts = content.split('CacheTable(')
    
    modified = False
    new_parts = [parts[0]]
    
    for part in parts[1:]:
        # Check if this definition has a name= field
        name_match = re.search(r'name\s*=\s*"([^"]+)"', part)
        if not name_match:
            new_parts.append(part)
            continue
        
        table_name = name_match.group(1)
        
        # Check if this table needs _source added
        if table_name not in tables_needing_source:
            new_parts.append(part)
            continue
        
        # Check if _source is already in the schema dict
        if '_source' in part:
            new_parts.append(part)
            continue
        
        # Check if this has a schema={...} block
        if 'schema={' not in part:
            new_parts.append(part)
            continue
        
        # Find the last closing bracket of schema dict by counting braces
        # Find schema={ position
        schema_start = part.index('schema={')
        # Count braces to find matching close
        depth = 0
        schema_end = -1
        for i in range(schema_start, len(part)):
            if part[i] == '{':
                depth += 1
            elif part[i] == '}':
                depth -= 1
                if depth == 0:
                    schema_end = i
                    break
        
        if schema_end == -1:
            new_parts.append(part)
            continue
        
        # Insert _source before the closing }
        schema_block = part[schema_start:schema_end+1]
        # Find the last newline before the closing }
        last_newline = schema_block.rstrip().rfind('\n')
        if last_newline == -1:
            new_parts.append(part)
            continue
        
        indent = ''
        for c in range(last_newline, 0, -1):
            if schema_block[c] == '\n':
                break
            if schema_block[c] in ' \t':
                indent = schema_block[c] + indent
            else:
                break
        
        # Insert _source line before closing brace
        new_schema = schema_block[:schema_end].rstrip() + '\n' + indent + SOURCE_LINE + '\n' + schema_block[schema_end:].lstrip()
        new_part = part[:schema_start] + new_schema + part[schema_end+1:]
        new_parts.append(new_part)
        modified = True
        changes += 1
        print(f'  [Schema更新] {table_name}: 添加 _source 列')
    
    if modified:
        new_content = 'CacheTable('.join(new_parts)
        with open(fpath, 'w') as f:
            f.write(new_content)
        print(f'  -> 已写入 {fn}')

print(f'\nPhase 1 完成: 更新了 {changes} 个 schema 定义\n')

# ================================================================
#  Phase 2: 修复数据 — 删除不应存在的多余列
# ================================================================
print('=' * 60)
print('Phase 2: 修复数据 — 删除多余列')
print('=' * 60)

TARGET_COLS = {
    'market_spot': {
        'expected': ['symbol', 'date', 'close', 'change_pct', 'volume', 'amount',
                     'market_cap', 'circulating_market_cap', 'pe_ratio', 'pb_ratio', 'turnover_rate', '_source'],
        'strip_from_data': ['open', 'high', 'low', 'pre_close', 'change', 'pct_chg', 'vol'],
    },
    'fund_portfolio': {
        'expected': ['fund_code', 'date', 'symbol', 'weight', 'shares', 'market_value', '_source'],
        'strip_from_data': ['announcement_date'],
    },
    'industry': {
        'expected': ['symbol', 'industry_l1', 'industry_l2', 'industry_l3', 'source', 'fetch_date'],
        'strip_from_data': ['industry_code', 'industry_name'],
    },
}

def strip_extra_cols(table_name, expected_cols):
    """Strip extra columns from all parquet partitions of a table using DuckDB."""
    base_path = os.path.join(CACHE, TARGET_COLS[table_name].get('subdir', table_name))
    
    # Try daily, event, meta, quarterly
    for layer in ['daily', 'event', 'meta', 'quarterly', 'snapshot']:
        p = os.path.join(CACHE, layer, table_name)
        if os.path.isdir(p):
            base_path = p
            break
    
    if not os.path.isdir(base_path):
        print(f'  [跳过] {table_name}: 目录不存在')
        return
    
    # Count total partitions
    all_dirs = sorted([d for d in os.listdir(base_path) if '=' in d and not d.startswith('_')])
    total = len(all_dirs)
    
    if total == 0:
        # Single flat file?
        parquet_files = [f for f in os.listdir(base_path) if f.endswith('.parquet')]
        if parquet_files:
            for f in parquet_files:
                fp = os.path.join(base_path, f)
                pf = pq.ParquetFile(fp)
                actual_cols = [c.name for c in pf.schema_arrow]
                extra = [c for c in actual_cols if c not in expected_cols]
                if extra:
                    try:
                        con = duckdb.connect()
                        # Select only expected columns
                        select_cols = ', '.join(f'"{c}"' for c in expected_cols if c in actual_cols)
                        con.execute(f"COPY (SELECT {select_cols} FROM read_parquet('{fp}')) TO '{fp}.tmp' (FORMAT PARQUET)")
                        con.close()
                        shutil.move(f'{fp}.tmp', fp)
                        print(f'  [修复] {table_name}/{f}: 删除 {extra}')
                    except Exception as e:
                        print(f'  [失败] {table_name}/{f}: {e}')
        return
    
    fixed_count = 0
    for d in all_dirs:
        partition_path = os.path.join(base_path, d)
        parquet_files = [f for f in sorted(os.listdir(partition_path)) if f.endswith('.parquet')]
        if not parquet_files:
            continue
        f = parquet_files[0]  # Usually data.parquet
        fp = os.path.join(partition_path, f)
        
        try:
            pf = pq.ParquetFile(fp)
            actual_cols = [c.name for c in pf.schema_arrow]
            extra = [c for c in actual_cols if c not in expected_cols]
            if not extra:
                continue  # Already clean
            
            con = duckdb.connect()
            select_cols = ', '.join(f'"{c}"' for c in expected_cols if c in actual_cols)
            con.execute(f"COPY (SELECT {select_cols} FROM read_parquet('{fp}')) TO '{fp}.tmp' (FORMAT PARQUET)")
            con.close()
            shutil.move(f'{fp}.tmp', fp)
            fixed_count += 1
        except Exception as e:
            print(f'  [失败] {table_name}/{d}: {e}')
    
    print(f'  [修复] {table_name}: 修复了 {fixed_count}/{total} 个分区 (删除了多余列)')

# Fix market_spot
print('\n--- market_spot: 删除 open/high/low/pre_close/change/pct_chg/vol 多余列 ---')
strip_extra_cols('market_spot', TARGET_COLS['market_spot']['expected'])

# Fix fund_portfolio
print('\n--- fund_portfolio: 删除 announcement_date 多余列 ---')
strip_extra_cols('fund_portfolio', TARGET_COLS['fund_portfolio']['expected'])

# Fix industry (single flat file)
print('\n--- industry: 删除 industry_code/industry_name 多余列 ---')
ind_path = os.path.join(CACHE, 'meta', 'industry')
if os.path.isdir(ind_path):
    parquet_files = [f for f in sorted(os.listdir(ind_path)) if f.endswith('.parquet')]
    for fname in parquet_files:
        fp = os.path.join(ind_path, fname)
        try:
            pf = pq.ParquetFile(fp)
            actual_cols = [c.name for c in pf.schema_arrow]
            # Expected columns for industry
            expected = ['symbol', 'industry_l1', 'industry_l2', 'industry_l3', 'source', 'fetch_date']
            extra = [c for c in actual_cols if c not in expected]
            if extra:
                con = duckdb.connect()
                select_cols = ', '.join(f'"{c}"' for c in expected if c in actual_cols)
                con.execute(f"COPY (SELECT {select_cols} FROM read_parquet('{fp}')) TO '{fp}.tmp' (FORMAT PARQUET)")
                con.close()
                shutil.move(f'{fp}.tmp', fp)
                print(f'  [修复] industry/{fname}: 删除 {extra}')
            else:
                print(f'  [OK] industry/{fname}: 已干净')
        except Exception as e:
            print(f'  [失败] industry/{fname}: {e}')

# Fix stock_info: missing fetch_date column
# The data is partitioned by fetch_date=YYYY-MM-DD, so the partition column serves as fetch_date
# We need to add it to the parquet file
print('\n--- stock_info: 确保 fetch_date 列存在 ---')
si_path = os.path.join(CACHE, 'meta', 'stock_info')
if os.path.isdir(si_path):
    for d in sorted(os.listdir(si_path)):
        if '=' in d and d.startswith('fetch_date='):
            fetch_date = d.split('=')[1]
            partition_path = os.path.join(si_path, d)
            parquet_files = [f for f in sorted(os.listdir(partition_path)) if f.endswith('.parquet')]
            for fname in parquet_files:
                fp = os.path.join(partition_path, fname)
                try:
                    pf = pq.ParquetFile(fp)
                    actual_cols = [c.name for c in pf.schema_arrow]
                    if 'fetch_date' not in actual_cols:
                        # Need to add fetch_date via DuckDB
                        con = duckdb.connect()
                        con.execute(f"""
                            COPY (
                                SELECT *, CAST('{fetch_date}' AS DATE) AS fetch_date
                                FROM read_parquet('{fp}')
                            ) TO '{fp}.tmp' (FORMAT PARQUET)
                        """)
                        con.close()
                        shutil.move(f'{fp}.tmp', fp)
                        print(f'  [修复] stock_info/{d}/{fname}: 添加 fetch_date={fetch_date}')
                except Exception as e:
                    print(f'  [失败] stock_info/{d}/{fname}: {e}')
else:
    print('  [注意] stock_info 目录不存在')

print('\nPhase 2 完成\n')

# ================================================================
#  Phase 3: 尝试下载缺失的表
# ================================================================
print('=' * 60)
print('Phase 3: 下载缺失的数据')
print('=' * 60)

# 3a: Re-download top10_float_shareholders
print('\n--- 重新下载 top10_float_shareholders ---')
tf_path = os.path.join(CACHE, 'quarterly', 'top10_float_shareholders')
if os.path.isdir(tf_path) and not any(f for f in os.listdir(tf_path) if not f.startswith('.')):
    print('  top10_float_shareholders 目录为空，尝试重新下载...')
    result = subprocess.run(
        [sys.executable, '-m', 'analysis_v2.data_download.cli', '--table', 'top10_float_shareholders', '--backfill', '--years', '10'],
        capture_output=True, text=True, timeout=120
    )
    print(f'  退出码: {result.returncode}')
    if result.stdout:
        print(f'  stdout: {result.stdout[-2000:]}')
    if result.stderr:
        print(f'  stderr: {result.stderr[-2000:]}')
else:
    print('  top10_float_shareholders 已有数据，跳过')

# 3b: Try downloading the 22 missing tables
missing_tables = [
    # Quarterly
    'balance_detailed', 'cashflow_detailed', 'fina_indicator', 'income_detailed',
    # Daily
    'call_auction', 'convert_bond_hist', 'eco_calendar', 'index_daily_basic',
    'index_minute', 'macro_series', 'news_flash', 'stock_hot_rank', 'stock_news',
    # Event
    'disclosure_date', 'dividend_detail', 'interactive_qa', 'policy_news',
    'stock_pledge_detail', 'stock_suspend',
    # Meta
    'concept_member', 'news_sources',
    # Snapshot
    'index_spot',
]

print(f'\n--- 尝试下载 {len(missing_tables)} 个缺失的表 ---')
for tname in missing_tables:
    print(f'\n  尝试下载 {tname}...')
    result = subprocess.run(
        [sys.executable, '-m', 'analysis_v2.data_download.cli', '--table', tname, '--backfill', '--years', '5'],
        capture_output=True, text=True, timeout=120
    )
    print(f'  退出码: {result.returncode}')
    # Show stdout/stderr only if non-empty
    stdout_trunc = result.stdout[-500:].strip() if result.stdout else ''
    stderr_trunc = result.stderr[-500:].strip() if result.stderr else ''
    if stdout_trunc:
        print(f'  stdout: {stdout_trunc}')
    if stderr_trunc:
        print(f'  stderr: {stderr_trunc}')
    
    # Check if data was actually created
    if result.returncode == 0:
        for layer in ['daily', 'event', 'quarterly', 'meta', 'snapshot']:
            dp = os.path.join(CACHE, layer, tname)
            if os.path.isdir(dp):
                n = len([d for d in os.listdir(dp) if '=' in d and not d.startswith('_')])
                if n > 0:
                    print(f'  -> 成功: {n} 个分区已下载')
                    break

# 3c: Try backfilling sparse tables
sparse_tables = [
    ('bond_yield', 10),
    ('ah_premium', 10),
    ('news_sentiment_daily', 10),
    ('concept_sentiment', 5),
    ('stock_announcement', 10),
]
print(f'\n--- 尝试补充稀疏表 ---')
for tname, years in sparse_tables:
    dp = os.path.join(CACHE, 'daily', tname)
    if not os.path.isdir(dp):
        continue
    n_dirs = len([d for d in os.listdir(dp) if '=' in d and not d.startswith('_')])
    print(f'\n  尝试补充 {tname} (当前 {n_dirs} 个分区)...')
    result = subprocess.run(
        [sys.executable, '-m', 'analysis_v2.data_download.cli', '--table', tname, '--backfill', '--years', str(years)],
        capture_output=True, text=True, timeout=120
    )
    print(f'  退出码: {result.returncode}')
    if result.stderr:
        print(f'  stderr: {result.stderr[:500]}')

print('\nPhase 3 完成\n')

# ================================================================
#  Phase 4: 验证
# ================================================================
print('=' * 60)
print('Phase 4: 验证')
print('=' * 60)
result = subprocess.run(
    [sys.executable, os.path.join(PROJECT, 'scripts', 'debug', 'analyze_data.py')],
    capture_output=True, text=True, timeout=300
)
print(result.stdout[-3000:])
if result.stderr:
    print(f'stderr: {result.stderr[-1000:]}')

print('\n' + '=' * 60)
print('全部完成!')
print('=' * 60)

