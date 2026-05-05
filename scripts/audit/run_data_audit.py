"""
数据完整性审计脚本 — 检查所有41张注册表的数据状态
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys, os, glob as g
import pandas as pd

PROJECT = "/Users/fengzhi/Downloads/git2/analysis_v2"
os.chdir(PROJECT)
sys.path.insert(0, PROJECT)

from analysis_v2.data_fetch.schemas.base import TABLES

results = []

for name, table in sorted(TABLES.list_all().items()):
    layer = table.storage_layer
    base = f"data_cache/market_data/{layer}/{name}"
    
    parquet_files = g.glob(f"{base}/**/*.parquet", recursive=True)
    n_files = len(parquet_files)
    
    total_rows = 0
    date_min = None
    date_max = None
    columns = set()
    symbols = set()
    
    if n_files > 0:
        try:
            df = pd.read_parquet(parquet_files[0])
            columns = set(df.columns)
        except:
            pass
        
        # Sample a few files for date range
        sample_files = parquet_files[:min(5, len(parquet_files))]
        for f in sample_files:
            try:
                df = pd.read_parquet(f)
                total_rows += len(df)
                if 'symbol' in df.columns:
                    symbols.update(df['symbol'].dropna().unique())
                if 'date' in df.columns and not df['date'].empty:
                    dmin = df['date'].min()
                    dmax = df['date'].max()
                    date_min = min(date_min, dmin) if date_min else dmin
                    date_max = max(date_max, dmax) if date_max else dmax
            except:
                pass
    
    status = "PASS" if n_files > 0 and total_rows > 0 else "FAIL"
    
    results.append({
        "table": name,
        "layer": layer,
        "files": n_files,
        "rows": total_rows if n_files > 0 else 0,
        "symbols": len(symbols),
        "date_range": f"{date_min} ~ {date_max}" if date_min else "N/A",
        "columns": ", ".join(sorted(columns)[:10]) if columns else "N/A",
        "status": status,
    })

# 打印报告
print("=" * 90)
print(f"{'TABLE':<25} {'LAYER':<12} {'FILES':<8} {'ROWS':<10} {'SYMBOLS':<10} {'DATE RANGE':<25} {'STATUS':<8}")
print("=" * 90)
for r in results:
    print(f"{r['table']:<25} {r['layer']:<12} {r['files']:<8} {r['rows']:<10} {r['symbols']:<10} {r['date_range']:<25} {r['status']:<8}")

print("=" * 90)
pass_count = sum(1 for r in results if r['status'] == 'PASS')
fail_count = sum(1 for r in results if r['status'] == 'FAIL')
print(f"\nTotal: {len(results)} | PASS: {pass_count} | FAIL: {fail_count}")
