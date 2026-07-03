#!/usr/bin/env python3
"""分析 data_cache 的完整现状：对比预期 schema vs 实际数据"""
import os, sys
import pyarrow.parquet as pq
from pathlib import Path

CACHE = '/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data'
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')
from analysis_v2.core.schemas import TABLES, list_tables

def get_data_schema(path):
    """Return {col: type} from a parquet file/partition"""
    if path.endswith('.parquet') and os.path.isfile(path):
        f = pq.ParquetFile(path)
        return {c.name: str(c.type) for c in f.schema_arrow}, f.metadata.num_rows
    if os.path.isdir(path):
        # Check for date= partitions
        subdirs = [d for d in os.listdir(path) if not d.startswith('_') and not d.startswith('.')]
        if not subdirs:
            return {}, 0
        # Find first parquet file
        for sd in subdirs:
            pp = os.path.join(path, sd)
            # Could be date=XXX/ or report_date=XXX/ etc
            if os.path.isdir(pp):
                data_file = os.path.join(pp, 'data.parquet')
                if os.path.exists(data_file):
                    f = pq.ParquetFile(data_file)
                    return {c.name: str(c.type) for c in f.schema_arrow}, None
                # Check for files inside
                files = [f for f in os.listdir(pp) if f.endswith('.parquet')]
                if files:
                    f = pq.ParquetFile(os.path.join(pp, files[0]))
                    return {c.name: str(c.type) for c in f.schema_arrow}, None
            else:
                # Could be a direct file
                if pp.endswith('.parquet'):
                    f = pq.ParquetFile(pp)
                    return {c.name: str(c.type) for c in f.schema_arrow}, f.metadata.num_rows
    return {}, 0

def count_partitions(path):
    if os.path.isdir(path):
        subdirs = [d for d in os.listdir(path) if not d.startswith('_') and not d.startswith('.') and os.path.isdir(os.path.join(path, d))]
        return len(subdirs)
    return 0

# ========== 1. Tables in schema but missing from disk ==========
print("=" * 80)
print("综合数据现状分析")
print("=" * 80)

storage_layers = ['daily', 'event', 'quarterly', 'meta', 'snapshot']
layer_to_dirs = {
    'daily': os.path.join(CACHE, 'daily'),
    'event': os.path.join(CACHE, 'event'),
    'quarterly': os.path.join(CACHE, 'quarterly'),
    'meta': os.path.join(CACHE, 'meta'),
    'snapshot': os.path.join(CACHE, 'snapshot'),
}

# Collect what's on disk
disk_tables = {}
for layer, lpath in layer_to_dirs.items():
    if not os.path.isdir(lpath):
        continue
    for d in os.listdir(lpath):
        if d.startswith('_') or d.startswith('.'):
            continue
        disk_tables[d] = {'layer': layer, 'path': os.path.join(lpath, d)}

print(f"\n磁盘上数据表总数: {len(disk_tables)}")
print(f"Schema中注册表总数: {len(TABLES.list_all())}")

# Schema tables not on disk
schema_names = set(TABLES.list_all().keys())
disk_names = set(disk_tables.keys())
missing_from_disk = schema_names - disk_names
extra_on_disk = disk_names - schema_names

if missing_from_disk:
    print(f"\n--- 在Schema中注册但磁盘上缺少 ({len(missing_from_disk)}) ---")
    for name in sorted(missing_from_disk):
        t = TABLES.get(name)
        storage_dir = layer_to_dirs.get(t.storage_layer, '?')
        print(f"  {name} (storage_layer={t.storage_layer}, expected_at={storage_dir})")

if extra_on_disk:
    print(f"\n--- 磁盘上存在但Schema中未注册 ({len(extra_on_disk)}) ---")
    for name in sorted(extra_on_disk):
        print(f"  {name} (layer={disk_tables[name]['layer']}, path={disk_tables[name]['path']})")

# ========== 2. Schema comparison ==========
print(f"\n{'=' * 80}")
print("各表Schema对比分析")
print(f"{'=' * 80}")

issues = []

for name in sorted(schema_names & disk_names):
    t = TABLES.get(name)
    disk_path = disk_tables[name]['path']
    
    actual_cols, num_rows = get_data_schema(disk_path)
    if not actual_cols:
        print(f"\n  {name}: 无法读取数据 (empty?)")
        continue
    
    expected_cols = t.schema
    
    actual_set = set(actual_cols.keys())
    expected_set = set(expected_cols.keys())
    
    missing_cols = expected_set - actual_set
    extra_cols = actual_set - expected_set
    
    nparts = count_partitions(disk_path)
    
    issues_list = []
    if missing_cols:
        issues_list.append(f"缺少列: {sorted(missing_cols)}")
    if extra_cols:
        issues_list.append(f"多余列: {sorted(extra_cols)}")
    if 'date' in actual_cols and 'date' in expected_cols:
        if list(actual_cols.keys()).index('date') != list(expected_cols.keys()).index('date'):
            issues_list.append(f"date列位置异常: 实际在#{list(actual_cols.keys()).index('date')}, 期望在#{list(expected_cols.keys()).index('date')}")
    
    if issues_list:
        print(f"\n  [问题] {name} ({t.storage_layer}):")
        for iss in issues_list:
            print(f"    - {iss}")
        print(f"    实际列: {list(actual_cols.keys())}")
        print(f"    期望列: {list(expected_cols.keys())}")
    else:
        print(f"  [OK]   {name} ({nparts}分区)" if nparts > 0 else f"  [OK]   {name}")

# ========== 3. Check for _source column inconsistency ==========
print(f"\n{'=' * 80}")
print("_source列分析")
print(f"{'=' * 80}")

for name in sorted(schema_names & disk_names):
    t = TABLES.get(name)
    disk_path = disk_tables[name]['path']
    actual_cols, num_rows = get_data_schema(disk_path)
    if not actual_cols:
        continue
    has_source_actual = '_source' in actual_cols
    has_source_expected = '_source' in t.schema
    
    if has_source_actual and not has_source_expected:
        print(f"  [多余_source] {name}: 数据中有_source但Schema没有")
    elif not has_source_actual and has_source_expected:
        print(f"  [缺少_source] {name}: Schema有_source但数据中没有")

print(f"\n{'=' * 80}")
print("数据覆盖率")
print(f"{'=' * 80}")

for name in sorted(schema_names & disk_names):
    t = TABLES.get(name)
    disk_path = disk_tables[name]['path']
    
    if os.path.isdir(disk_path):
        subdirs = [d for d in os.listdir(disk_path) if not d.startswith('_') and not d.startswith('.') and os.path.isdir(os.path.join(disk_path, d))]
        if subdirs:
            # Get date range from partition names
            dates = []
            for sd in subdirs:
                if '=' in sd:
                    dates.append(sd.split('=')[1])
            dates = sorted(dates)
            print(f"  {name}: {len(subdirs)} partitions, {dates[0]} ~ {dates[-1]}" if len(dates)>=2 else f"  {name}: {len(subdirs)} partitions, {dates[0]}")
        else:
            # Single file
            for f in os.listdir(disk_path):
                if f.endswith('.parquet'):
                    pp = os.path.join(disk_path, f)
                    fobj = pq.ParquetFile(pp)
                    print(f"  {name}: single file, {fobj.metadata.num_rows} rows, cols={[c.name for c in fobj.schema_arrow]}")
    
print("\n分析完成!")
