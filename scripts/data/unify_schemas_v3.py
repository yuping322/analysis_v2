#!/usr/bin/env python3
"""
Fix ALL remaining schema inconsistencies across all tables.

Uses ParquetFile.read() instead of pq.read_table() to handle
dictionary-encoded columns gracefully.

Issues fixed:
1. block_trade:  33 partitions with null buyer_broker/seller_broker -> string
2. cpi_data:     ALL 494 partitions - unify null columns to double
3. industry_daily: 3382 partitions - unify industry_code(string), volume(int64)
4. limit_up_pool_enriched: 14 partitions - unify yesterday_limit_time/limit_times
5. stk_limit_price: 20 partitions - remove date column from old partitions
"""

import pyarrow.parquet as pq
import pyarrow as pa
import pyarrow.compute as pc
import glob, os, shutil, sys, time, logging
from pathlib import Path

DATA_DIR = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/daily")
BACKUP_DIR = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/_backups_schema_v3")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stderr)
logger = logging.getLogger("unify_v3")

BACKUP_DIR.mkdir(parents=True, exist_ok=True)

def backup(table: str, date_key: str):
    src = DATA_DIR / table / f"date={date_key}" / "data.parquet"
    if not src.exists():
        return False
    dst = BACKUP_DIR / table
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst / f"{date_key}.parquet")
    return True

def fix_variant(table: str, need_fix_fn, fix_fn, label: str) -> int:
    """Generic variant fixer using ParquetFile.read()"""
    tdir = DATA_DIR / table
    if not tdir.exists():
        return 0
    date_dirs = sorted([d for d in tdir.iterdir() if d.name.startswith("date=")])
    fixed = 0
    skipped = 0
    errors = 0
    for dd in date_dirs:
        pq_file = dd / "data.parquet"
        if not pq_file.exists():
            continue
        try:
            pf = pq.ParquetFile(pq_file)
            schema = pf.schema_arrow
            if not need_fix_fn(schema):
                skipped += 1
                continue
            backup(table, dd.name.replace("date=", ""))
            table_data = pf.read()
            new_table = fix_fn(schema, table_data)
            pq.write_table(new_table, str(pq_file))
            fixed += 1
        except Exception as e:
            logger.warning("  Error fixing %s/%s: %s", table, dd.name, e)
            errors += 1
    logger.info("%s: %d fixed, %d skipped, %d errors", label, fixed, skipped, errors)
    return fixed, errors

# ============================================================
# 1. block_trade: null broker -> string
# ============================================================
def fix_block_trade():
    def need_fix(schema):
        if "buyer_broker" not in schema.names:
            return False
        return pa.types.is_null(schema.field("buyer_broker").type)
    def fix(schema, table):
        for col_name in ("buyer_broker", "seller_broker"):
            if col_name in schema.names and pa.types.is_null(schema.field(col_name).type):
                idx = schema.get_field_index(col_name)
                new_col = pa.array([None] * len(table), type=pa.string())
                table = table.set_column(idx, col_name, new_col)
        return table
    return fix_variant("block_trade", need_fix, fix, "block_trade null broker")

# ============================================================
# 2. cpi_data: unify schema (null -> double)
# ============================================================
def fix_cpi_data():
    def need_fix(schema):
        for col in ("cpi_mom", "cpi_yoy", "cpi_level"):
            if col in schema.names and pa.types.is_null(schema.field(col).type):
                return True
        return False
    def fix(schema, table):
        target_schema = pa.schema([
            pa.field("date", pa.timestamp("ns")),
            pa.field("cpi_mom", pa.float64()),
            pa.field("cpi_yoy", pa.float64()),
            pa.field("cpi_level", pa.float64()),
        ])
        out_cols = []
        for tgt in target_schema:
            if tgt.name in schema.names:
                col = table.column(tgt.name)
                if tgt.name == 'date':
                    # Preserve date column as-is
                    pass
                elif pa.types.is_null(col.type):
                    col = pa.array([None] * len(table), type=pa.float64())
                elif not pa.types.is_floating(col.type):
                    col = col.cast(pa.float64())
                out_cols.append(col)
            else:
                out_cols.append(pa.array([None] * len(table), type=pa.float64()))
        return pa.Table.from_arrays(out_cols, schema=target_schema)
    return fix_variant("cpi_data", need_fix, fix, "cpi_data schema")

# ============================================================
# 3. industry_daily: unify types
# ============================================================
def fix_industry_daily():
    def need_fix(schema):
        for col_name, target_type_name in [("industry_code", "string"), ("volume", "int64")]:
            if col_name in schema.names:
                t = schema.field(col_name).type
                if pa.types.is_string(t) or pa.types.is_large_string(t):
                    if target_type_name == "string":
                        continue  # string is OK
                if pa.types.is_int64(t):
                    if target_type_name == "int64":
                        continue  # int64 is OK
                return True
        return False
    def fix(schema, table):
        target_schema = pa.schema([
            pa.field("industry_code", pa.string()),
            pa.field("industry_name", pa.string()),
            pa.field("date", pa.date32()),
            pa.field("open", pa.float64()),
            pa.field("high", pa.float64()),
            pa.field("low", pa.float64()),
            pa.field("close", pa.float64()),
            pa.field("volume", pa.int64()),
            pa.field("amount", pa.float64()),
            pa.field("change_pct", pa.float64()),
        ])
        out_cols = []
        for tgt in target_schema:
            if tgt.name in schema.names:
                col = table.column(tgt.name)
                src_type = col.type
                if pa.types.is_floating(src_type) and pa.types.is_string(tgt.type):
                    # double industry_code -> string
                    mask = pc.is_null(col)
                    str_col = col.cast(pa.int64()).cast(pa.string())
                    str_col = pc.if_else(mask, pa.array([None] * len(col), type=pa.string()), str_col)
                    out_cols.append(str_col)
                elif pa.types.is_large_string(src_type) and pa.types.is_string(tgt.type):
                    out_cols.append(col.cast(pa.string()))
                elif pa.types.is_floating(src_type) and pa.types.is_int64(tgt.type):
                    out_cols.append(col.cast(pa.int64()))
                elif not src_type.equals(tgt.type):
                    out_cols.append(col.cast(tgt.type))
                else:
                    out_cols.append(col)
            else:
                out_cols.append(pa.array([None] * len(table), type=tgt.type))
        return pa.Table.from_arrays(out_cols, schema=target_schema)
    return fix_variant("industry_daily", need_fix, fix, "industry_daily schema")

# ============================================================
# 4. limit_up_pool_enriched: unify types
# ============================================================
def fix_limit_up_pool_enriched():
    def need_fix(schema):
        for col_name in ("yesterday_limit_time", "yesterday_limit_times"):
            if col_name in schema.names:
                t = schema.field(col_name).type
                if col_name == "yesterday_limit_time" and pa.types.is_string(t):
                    continue
                if col_name == "yesterday_limit_times" and pa.types.is_int64(t):
                    continue
                return True
        return False
    def fix(schema, table):
        target_schema = pa.schema([
            pa.field("rank", pa.int64()),
            pa.field("symbol", pa.string()),
            pa.field("name", pa.string()),
            pa.field("change_pct", pa.float64()),
            pa.field("close", pa.float64()),
            pa.field("limit_up_price", pa.float64()),
            pa.field("amount", pa.int64()),
            pa.field("float_mkt_cap", pa.float64()),
            pa.field("total_market_cap", pa.float64()),
            pa.field("turnover_rate", pa.float64()),
            pa.field("speed", pa.float64()),
            pa.field("amplitude", pa.float64()),
            pa.field("yesterday_limit_time", pa.string()),
            pa.field("yesterday_limit_times", pa.int64()),
            pa.field("limit_stats_str", pa.string()),
            pa.field("industry", pa.string()),
        ])
        out_cols = []
        for tgt in target_schema:
            if tgt.name in schema.names:
                col = table.column(tgt.name)
                src_type = col.type
                if pa.types.is_floating(src_type) and pa.types.is_string(tgt.type):
                    out_cols.append(col.cast(pa.string()))
                elif pa.types.is_floating(src_type) and pa.types.is_int64(tgt.type):
                    out_cols.append(col.cast(pa.int64()))
                elif not src_type.equals(tgt.type):
                    out_cols.append(col.cast(tgt.type))
                else:
                    out_cols.append(col)
            else:
                out_cols.append(pa.array([None] * len(table), type=tgt.type))
        return pa.Table.from_arrays(out_cols, schema=target_schema)
    return fix_variant("limit_up_pool_enriched", need_fix, fix, "limit_up_pool_enriched schema")

# ============================================================
# 5. stk_limit_price: remove date column from old partitions
# ============================================================
def fix_stk_limit_price():
    def need_fix(schema):
        return "date" in schema.names
    def fix(schema, table):
        cols = [table.column(i) for i in range(len(schema)) if schema.field(i).name != "date"]
        new_schema = pa.schema([schema.field(i) for i in range(len(schema)) if schema.field(i).name != "date"])
        return pa.Table.from_arrays(cols, schema=new_schema)
    return fix_variant("stk_limit_price", need_fix, fix, "stk_limit_price remove date")

# ============================================================
# Also fix daily_basic schema for any remaining inconsistent partitions
# (The 288 good partitions were from the original script)
# ============================================================
def fix_daily_basic():
    """Ensure all daily_basic partitions have consistent 20-column schema"""
    def need_fix(schema):
        return len(schema) != 20 or "close" not in schema.names
    def fix(schema, table):
        # Add missing columns with null values
        target_cols = [
            "symbol", "date", "close", "turnover_rate", "turnover_rate_f",
            "volume_ratio", "pe", "pe_ttm", "pb", "ps", "ps_ttm",
            "pcf_ttm", "pe_lyr", "dv_ratio", "dv_ttm", "total_mv", "circ_mv",
            "total_share", "float_share", "free_share",
        ]
        existing = {schema.field(i).name: table.column(i) for i in range(len(schema))}
        out_cols = []
        for name in target_cols:
            if name in existing:
                out_cols.append(existing[name])
            else:
                out_cols.append(pa.array([None] * len(table), type=pa.float64()))
        target_schema = pa.schema([
            pa.field("symbol", pa.string()),
            pa.field("date", pa.timestamp("ns")),
            pa.field("close", pa.float64()),
            pa.field("turnover_rate", pa.float64()),
            pa.field("turnover_rate_f", pa.float64()),
            pa.field("volume_ratio", pa.float64()),
            pa.field("pe", pa.float64()),
            pa.field("pe_ttm", pa.float64()),
            pa.field("pb", pa.float64()),
            pa.field("ps", pa.float64()),
            pa.field("ps_ttm", pa.float64()),
            pa.field("pcf_ttm", pa.float64()),
            pa.field("pe_lyr", pa.float64()),
            pa.field("dv_ratio", pa.float64()),
            pa.field("dv_ttm", pa.float64()),
            pa.field("total_mv", pa.float64()),
            pa.field("circ_mv", pa.float64()),
            pa.field("total_share", pa.float64()),
            pa.field("float_share", pa.float64()),
            pa.field("free_share", pa.float64()),
        ])
        return pa.Table.from_arrays(out_cols, schema=target_schema)
    return fix_variant("daily_basic", need_fix, fix, "daily_basic schema unify")

def main():
    logger.info("=" * 60)
    logger.info("Schema V3: Fixing ALL remaining schema inconsistencies")
    logger.info("=" * 60)
    
    fixes = [
        fix_block_trade,
        fix_cpi_data,
        fix_industry_daily,
        fix_limit_up_pool_enriched,
        fix_stk_limit_price,
        fix_daily_basic,
    ]
    
    total_fixed = 0
    total_errors = 0
    for fn in fixes:
        f, e = fn()
        total_fixed += f
        total_errors += e
        time.sleep(0.05)
    
    logger.info("\n" + "=" * 60)
    logger.info("All fixes done: %d partitions fixed, %d errors", total_fixed, total_errors)
    logger.info("Backups: %s", BACKUP_DIR)
    return total_fixed, total_errors

if __name__ == "__main__":
    f, e = main()
    sys.exit(1 if e > 0 else 0)
