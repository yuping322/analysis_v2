#!/usr/bin/env python3
"""数据审计脚本：全面检查 data_cache 中所有数据目录的状态

输出：
- 每个表的完整信息（分区数、日期范围、列、数据源）
- 模式不一致的检测
- 缺失数据的汇总
- 日期空档检测
"""

import os
import sys
from datetime import datetime, timedelta
from collections import defaultdict
import pandas as pd

CACHE_DIR = "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache"
MARKET_DATA_DIR = os.path.join(CACHE_DIR, "market_data")

def scan_daily_table(table_name):
    """扫描一个 daily 表的所有分区"""
    table_path = os.path.join(MARKET_DATA_DIR, "daily", table_name)
    if not os.path.isdir(table_path):
        return None

    parts = sorted(os.listdir(table_path))
    if not parts:
        return {"table": table_name, "partitions": 0, "status": "empty"}

    # 检查开始和结束的 schema
    first_part = parts[0]
    last_part = parts[-1]
    
    first_date = first_part.replace("date=", "")
    last_date = last_part.replace("date=", "")
    
    first_file = os.path.join(table_path, first_part, "data.parquet")
    last_file = os.path.join(table_path, last_part, "data.parquet")
    
    result = {
        "table": table_name,
        "partitions": len(parts),
        "date_range": f"{first_date} ~ {last_date}",
        "start_date": first_date,
        "end_date": last_date,
        "status": "ok",
    }
    
    # Get first partition sample
    try:
        df_first = pd.read_parquet(first_file)
        result["columns"] = list(df_first.columns)
        result["ncols"] = len(df_first.columns)
        result["rows_first"] = len(df_first)
        if "_source" in df_first.columns:
            result["sources"] = df_first["_source"].dropna().unique().tolist()
        
        # Check if 'date' column exists
        result["has_date_col"] = "date" in df_first.columns
    except Exception as e:
        result["first_error"] = str(e)
    
    # Get last partition sample  
    try:
        df_last = pd.read_parquet(last_file)
        result["columns_last"] = list(df_last.columns)
        result["rows_last"] = len(df_last)
        result["has_date_col_last"] = "date" in df_last.columns
    except Exception as e:
        result["last_error"] = str(e)
    
    # Check for schema inconsistencies across 3 sample partitions
    schemas = {}
    for i, part in enumerate(parts):
        if i > 0 and i < len(parts) - 1 and i % 500 != 0:
            continue
        fp = os.path.join(table_path, part, "data.parquet")
        if not os.path.exists(fp):
            continue
        try:
            df = pd.read_parquet(fp)
            cols = tuple(sorted(df.columns))
            if cols not in schemas:
                schemas[cols] = []
            schemas[cols].append(part)
        except:
            pass
    
    result["schema_variants"] = len(schemas)
    if len(schemas) > 1:
        result["schema_issues"] = []
        for cols, sample_parts in schemas.items():
            result["schema_issues"].append({
                "columns": list(cols),
                "count": len(sample_parts),
                "samples": sample_parts[:3],
            })
    
    return result


def scan_meta_table(table_name):
    """扫描 meta 表"""
    table_path = os.path.join(MARKET_DATA_DIR, "meta", table_name)
    if not os.path.isdir(table_path):
        return None
    
    files = os.listdir(table_path)
    parquet_files = [f for f in files if f.endswith(".parquet") or f.endswith(".pq")]
    
    if not parquet_files:
        return {"table": table_name, "status": "empty", "parquet_files": 0}
    
    result = {
        "table": table_name,
        "status": "ok",
        "parquet_files": len(parquet_files),
    }
    
    first_file = os.path.join(table_path, sorted(parquet_files)[0])
    try:
        df = pd.read_parquet(first_file)
        result["columns"] = list(df.columns)
        result["rows"] = len(df)
    except Exception as e:
        result["error"] = str(e)
    
    return result


def scan_quarterly_table(table_name):
    """扫描 quarterly 表"""
    table_path = os.path.join(MARKET_DATA_DIR, "quarterly", table_name)
    if not os.path.isdir(table_path):
        return None
    
    files = os.listdir(table_path)
    parquet_files = [f for f in files if f.endswith(".parquet") or f.endswith(".pq")]
    
    if not parquet_files:
        return {"table": table_name, "status": "empty", "parquet_files": 0}
    
    result = {
        "table": table_name,
        "status": "ok",
        "parquet_files": len(parquet_files),
    }
    
    first_file = os.path.join(table_path, sorted(parquet_files)[0])
    try:
        df = pd.read_parquet(first_file)
        result["columns"] = list(df.columns)
        result["rows"] = len(df)
    except Exception as e:
        result["error"] = str(e)
    
    return result


def main():
    print("=" * 60)
    print("  数据审计报告")
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    # 1. Scan daily tables
    print("\n" + "=" * 60)
    print("  一、行情数据 (daily/)")
    print("=" * 60)
    
    daily_path = os.path.join(MARKET_DATA_DIR, "daily")
    daily_tables = sorted(os.listdir(daily_path))
    
    all_daily_results = []
    for table in daily_tables:
        if table.startswith("."):
            continue
        result = scan_daily_table(table)
        if result:
            all_daily_results.append(result)
    
    # Sort by partitions count descending
    all_daily_results.sort(key=lambda x: x.get("partitions", 0), reverse=True)
    
    print(f"\n{'Table':35s} {'Partitions':10s} {'Date Range':30s} {'Cols':5s} {'Source':15s} {'Status':10s}")
    print("-" * 110)
    for r in all_daily_results:
        if r["status"] == "empty":
            print(f"{r['table']:35s} {'EMPTY':10s} {'':30s} {'':5s} {'':15s} {'EMPTY':10s}")
        else:
            sources = ",".join(str(s) for s in r.get("sources", ["?"])[:2])
            status = "OK"
            if r.get("schema_variants", 1) > 1:
                status = f"SCHEMAx{r['schema_variants']}"
            if not r.get("has_date_col", True) or not r.get("has_date_col_last", True):
                status += " NO_DATE"
            print(f"{r['table']:35s} {r['partitions']:<10d} {r['date_range']:30s} {r.get('ncols', 0):<5d} {sources:15s} {status:10s}")
    
    print(f"\n总计: {len(all_daily_results)} 个表, 其中 {sum(1 for r in all_daily_results if r['status'] == 'empty')} 个空")
    
    # Report schema issues
    print("\n" + "=" * 60)
    print("  Schema 不一致检测")
    print("=" * 60)
    for r in all_daily_results:
        if r.get("schema_variants", 1) > 1:
            print(f"\n  ⚠️  {r['table']}: {r['schema_variants']} 种 schema")
            for issue in r.get("schema_issues", []):
                has_date = "date" in issue["columns"]
                print(f"     {issue['count']} 分区: cols={issue['columns']} (has_date={has_date})")
                print(f"     样本: {issue['samples']}")
    
    # 2. Scan meta tables
    print("\n" + "=" * 60)
    print("  二、Meta 数据 (meta/)")
    print("=" * 60)
    
    meta_path = os.path.join(MARKET_DATA_DIR, "meta")
    meta_tables = sorted(os.listdir(meta_path))
    
    empty_meta = []
    for table in meta_tables:
        if table.startswith("."):
            continue
        result = scan_meta_table(table)
        if result:
            if result["status"] == "empty":
                empty_meta.append(table)
                print(f"  ❌ {table}: EMPTY")
            else:
                print(f"  ✅ {table}: {result.get('rows', 0)} rows, cols={result.get('columns', [])}")
    
    print(f"\n  空表: {len(empty_meta)}/{len(meta_tables)}")
    
    # 3. Scan quarterly tables
    print("\n" + "=" * 60)
    print("  三、季度财务数据 (quarterly/)")
    print("=" * 60)
    
    quarterly_path = os.path.join(MARKET_DATA_DIR, "quarterly")
    quarterly_tables = sorted(os.listdir(quarterly_path))
    
    empty_quarterly = 0
    for table in quarterly_tables:
        if table.startswith("."):
            continue
        result = scan_quarterly_table(table)
        if result:
            if result["status"] == "empty":
                empty_quarterly += 1
                print(f"  ❌ {table}: EMPTY")
            else:
                print(f"  ✅ {table}: {result.get('rows', 0)} rows")
    
    print(f"\n  总计: {len(quarterly_tables)} 表, 空表: {empty_quarterly}")
    
    # 4. Scan snapshot
    print("\n" + "=" * 60)
    print("  四、Snapshot 数据 (snapshot/)")
    print("=" * 60)
    
    snapshot_path = os.path.join(MARKET_DATA_DIR, "snapshot")
    if os.path.exists(snapshot_path):
        for item in sorted(os.listdir(snapshot_path)):
            fp = os.path.join(snapshot_path, item)
            if os.path.isdir(fp):
                files = [f for f in os.listdir(fp) if f.endswith(".parquet")]
                if files:
                    print(f"  ✅ {item}: {len(files)} files")
                else:
                    print(f"  ❌ {item}: EMPTY")
    else:
        print("  snapshot/ not found")
    
    # 5. stock_minute
    print("\n" + "=" * 60)
    print("  五、分钟数据")
    print("=" * 60)
    minute_path = os.path.join(MARKET_DATA_DIR, "daily", "stock_minute")
    if os.path.isdir(minute_path):
        files = os.listdir(minute_path)
        print(f"  stock_minute: {len(files)} partitions")
    
    # 6. Factor cache
    print("\n" + "=" * 60)
    print("  六、因子缓存 (factors/)")
    print("=" * 60)
    factors_path = os.path.join(CACHE_DIR, "factors")
    if os.path.exists(factors_path):
        for item in sorted(os.listdir(factors_path)):
            fp = os.path.join(factors_path, item)
            if os.path.isdir(fp):
                files = [f for f in os.listdir(fp) if f.endswith(".parquet")]
                print(f"  factors/{item}: {len(files)} files")
    
    # 7. Summary
    print("\n" + "=" * 60)
    print("  七、问题汇总")
    print("=" * 60)
    
    # Schema issues
    schema_issue_tables = [r for r in all_daily_results if r.get("schema_variants", 1) > 1]
    print(f"\n  🔧 Schema 不一致: {len(schema_issue_tables)} 个表")
    for r in schema_issue_tables:
        print(f"     - {r['table']}: {r['schema_variants']} variant(s)")
    
    # Tables missing date column
    missing_date = [r for r in all_daily_results if r["status"] != "empty" and 
                    (not r.get("has_date_col", True) or not r.get("has_date_col_last", True))]
    print(f"\n  📅 date 列缺失: {len(missing_date)} 个表")
    for r in missing_date:
        print(f"     - {r['table']}")
    
    # Empty meta
    print(f"\n  📋 空 Meta 表: {len(empty_meta)} 个")
    for t in empty_meta:
        print(f"     - meta/{t}")
    
    # Empty quarterly
    print(f"\n  📊 空 Quarterly 表: {empty_quarterly} 个")
    
    # Tables with sparse data
    sparse = [r for r in all_daily_results if r["status"] != "empty" and r.get("partitions", 0) < 100]
    print(f"\n  📉 稀疏数据 (<100 分区): {len(sparse)} 个表")
    for r in sparse:
        print(f"     - {r['table']}: {r['partitions']} 分区, {r['date_range']}")


if __name__ == "__main__":
    main()
