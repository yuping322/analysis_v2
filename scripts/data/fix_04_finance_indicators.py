#!/usr/bin/env python3
"""
Fix #4: Fix finance_indicators schema conflict.

Individual partitions are fine, but the Hive partition column `report_date` 
has incompatible types across partitions when reading as a dataset.
The underlying cause is that the `report_date` column is stored as both 
timestamp[ns] and dictionary<string> in the parquet Hive partition metadata.

Solution: Re-write each partition with explicit schema, ensuring all 
columns match the expected types.
"""

from __future__ import annotations

import os
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

DATA_DIR = "data_cache/market_data/quarterly/finance_indicators"

# Expected column types from schema definition
EXPECTED_SCHEMA = {
    "symbol": pa.string(),
    "roe": pa.float64(),
    "roa": pa.float64(),
    "gross_profit_margin": pa.float64(),
    "net_profit_margin": pa.float64(),
    "debt_to_asset": pa.float64(),
    "current_ratio": pa.float64(),
    "quick_ratio": pa.float64(),
    "eps": pa.float64(),
    "eps_weighted": pa.float64(),
    "eps_adjusted": pa.float64(),
    "eps_deducted": pa.float64(),
    "eps_kc": pa.float64(),
    "eps_diluted": pa.float64(),
    "eps_yoy": pa.float64(),
    "bps": pa.float64(),
    "revenue": pa.float64(),
    "net_profit": pa.float64(),
    "operating_revenue_yoy": pa.float64(),
    "net_profit_yoy": pa.float64(),
    "net_profit_cut": pa.float64(),
    "net_profit_cut_yoy": pa.float64(),
    "operating_profit_yoy": pa.float64(),
    "ebit": pa.float64(),
    "ebitda": pa.float64(),
    "ebit_margin": pa.float64(),
    "receivables_turnover": pa.float64(),
    "inventory_turnover": pa.float64(),
    "total_asset_turnover": pa.float64(),
    "equity_multiplier": pa.float64(),
    "_source": pa.string(),
}


def normalize_schema(fpath: str) -> bool:
    """Re-write a single partition parquet with consistent schema."""
    try:
        pf = pq.ParquetFile(fpath)
        tbl = pq.read_table(fpath)
        col_names = set(tbl.column_names)

        # Cast columns to expected types
        cast_fields = []
        for name, expected_type in EXPECTED_SCHEMA.items():
            if name in col_names:
                col = tbl.column(name)
                if col.type != expected_type:
                    col = col.cast(expected_type)
                cast_fields.append(col)
            elif name != "_source":
                # Fill missing expected columns with null
                cast_fields.append(pa.nulls(len(tbl), type=expected_type))

        if len(cast_fields) != len(tbl.column_names):
            # Some columns added/dropped
            new_schema = pa.schema(
                [(name, expected_type) for name in EXPECTED_SCHEMA]
            )
            new_tbl = pa.table(
                {name: cast_fields[i] for i, name in enumerate(EXPECTED_SCHEMA)},
                schema=new_schema,
            )
        else:
            new_tbl = pa.table(cast_fields, schema=tbl.schema)

        # Check if anything changed
        if new_tbl.schema == tbl.schema and len(new_tbl.column_names) == len(
            tbl.column_names
        ):
            return False

        # Re-write
        tmp = tempfile.NamedTemporaryFile(
            dir=os.path.dirname(fpath),
            prefix=".tmp_",
            suffix=".parquet",
            delete=False,
        )
        try:
            pq.write_table(new_tbl, tmp.name, flavor="spark")
            os.replace(tmp.name, fpath)
            return True
        except Exception:
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)
            raise
    except Exception as e:
        print(f"  Error {fpath}: {e}")
        return False


def fix():
    print("=== Fix #4: Normalize finance_indicators schema ===\n")

    dirs = sorted(os.listdir(DATA_DIR))
    print(f"Partitions: {len(dirs)}")
    fixed = 0
    errors = 0

    for subdir in dirs:
        spath = os.path.join(DATA_DIR, subdir)
        if not os.path.isdir(spath):
            continue
        files = [f for f in os.listdir(spath) if f.endswith(".parquet")]
        for fname in files:
            fpath = os.path.join(spath, fname)
            if normalize_schema(fpath):
                fixed += 1
            else:
                errors += 1

    print(f"Fixed: {fixed}, Up-to-date: {errors}")


if __name__ == "__main__":
    fix()
