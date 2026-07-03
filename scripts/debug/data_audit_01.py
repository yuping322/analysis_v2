"""
Data Audit Script 01: Comprehensive data quality audit.

Scans all parquet data in data_cache/market_data/ and reports:
1. Schema consistency (column names, types)
2. Symbol format inconsistencies (.SH vs .sh etc.)
3. Date ranges and coverage
4. Missing/null values in key columns
5. Cross-table symbol alignment
"""

import sys
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

from pathlib import Path
from collections import defaultdict
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pyarrow.compute as pc
import pandas as pd

from analysis_v2.core.config import MARKET_DATA_DIR

REPORT = []
def log(msg):
    REPORT.append(msg)
    print(msg)

def fmt_date(d):
    if d is None: return 'None'
    return str(d)[:10]

# ===== 1. SCHEMA AUDIT =====
log("=" * 80)
log("PHASE 1: Schema Consistency Check")
log("=" * 80)

for kind in sorted(MARKET_DATA_DIR.iterdir()):
    if not kind.is_dir() or kind.name.startswith('_'):
        continue
    
    # Find all parquet file schemas in this category
    schema_map = {}  # name -> [schemas]
    schema_files = list(kind.rglob('*.parquet'))
    
    for f in schema_files:
        try:
            pf = pq.ParquetFile(f)
            name = '/'.join(f.relative_to(kind).parts[:-1])  # relative path without filename
            cols = pf.schema.names
            if name not in schema_map:
                schema_map[name] = set()
            schema_map[name].add(tuple(cols))
        except Exception:
            pass
    
    for name, schemas in sorted(schema_map.items()):
        if len(schemas) > 1:
            # Check if differences are just column order or actual missing columns
            col_sets = [set(s) for s in schemas]
            common = set.intersection(*col_sets) if col_sets else set()
            all_cols = set.union(*col_sets) if col_sets else set()
            log(f"[INCONSISTENT] {kind.name}/{name}")
            log(f"  Common cols ({len(common)}): {sorted(common)}")
            log(f"  Variant cols ({len(all_cols - common)}): {sorted(all_cols - common)}")
            for i, cols in enumerate(sorted(schemas, key=lambda x: len(x))):
                log(f"  Variant {i+1}: {sorted(cols)}")
        else:
            cols = list(schemas)[0] if schemas else []
            log(f"[OK] {kind.name}/{name}: {len(cols)} cols")

