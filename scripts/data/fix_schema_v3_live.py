#!/usr/bin/env python3
"""
Schema normalization v3 — LIVE RUN.
Fixes all remaining P0/P1 issues across 7 tables.

P0 - duplicate date columns: stk_limit_price (3275), limit_list (1)
P1 - type normalization: stock_valuation, adj_factor, money_flow, industry_daily, daily_basic

Run with: uv run python3 scripts/data/fix_schema_v3_live.py
"""
from __future__ import annotations
import os, shutil, sys
from datetime import datetime
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent.parent
DDIR = ROOT / "data_cache" / "market_data" / "daily"
BDIR = ROOT / "data_cache" / "_backups_schema_v3"
BDIR.mkdir(parents=True, exist_ok=True)

TIMESTAMP_COLS = frozenset({"date"})
STRING_COLS = frozenset({"symbol", "code", "ts_code", "stock_code", "trade_date", "_source"})
NULLABLE_DOUBLE = {
    "stock_valuation": frozenset({"circulating_shares", "total_shares", "pcf_ratio", "peg_ratio"}),
    "daily_basic": frozenset({"pcf_ttm", "pe_lyr"}),
}
INT_TO_DOUBLE = {
    "money_flow": frozenset({"large_net_inflow", "medium_net_inflow", "net_inflow", "super_large_net_inflow"}),
    "industry_daily": frozenset({"volume"}),
}

def log(m):
    print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)

def backup(tname, ds, p):
    b = BDIR / tname; b.mkdir(parents=True, exist_ok=True)
    src = p / "data.parquet"
    dst = b / f"{ds}.parquet"
    if src.exists() and not dst.exists():
        shutil.copy2(src, dst)

def normalize(tbl, tname):
    """Normalize: remove dup cols, cast types."""
    # 1. Dedup columns (keep first)
    seen = set()
    idxs = [i for i, n in enumerate(tbl.column_names) if n not in seen and not seen.add(n)]
    tbl = pa.Table.from_arrays([tbl.column(i) for i in idxs],
                                names=[tbl.column_names[i] for i in idxs],
                                metadata=tbl.schema.metadata)
    # 2. Type casting
    ndc = NULLABLE_DOUBLE.get(tname, frozenset())
    idc = INT_TO_DOUBLE.get(tname, frozenset())
    arrays, names = [], []
    for i, cn in enumerate(tbl.column_names):
        arr, ct = tbl.column(i), tbl.column(i).type
        nt = None
        if cn in TIMESTAMP_COLS:
            if pa.types.is_date32(ct) or (pa.types.is_dictionary(ct) and ct.value_type == pa.utf8()):
                nt = pa.timestamp("us")
                if pa.types.is_dictionary(ct):
                    arr = arr.cast(pa.utf8())
                    arr = pa.array([datetime.strptime(v.as_py(), "%Y-%m-%d") if v.as_py() else None for v in arr],
                                   type=pa.timestamp("us"))
                    nt = None
        elif cn in STRING_COLS and pa.types.is_large_string(ct):
            nt = pa.utf8()
        elif cn in ndc and pa.types.is_null(ct):
            nt = pa.float64()
        elif cn in idc and (pa.types.is_int64(ct) or pa.types.is_int32(ct)):
            nt = pa.float64()
        elif pa.types.is_dictionary(ct) and ct.value_type == pa.utf8():
            nt = pa.utf8()
        if nt:
            arr = arr.cast(nt)
        arrays.append(arr); names.append(cn)
    return pa.table(dict(zip(names, arrays)))

def fix_table(tname, fix_type_only=False):
    d = DDIR / tname
    if not d.is_dir(): return 0
    pts = sorted([p for p in d.iterdir() if p.name.startswith("date=")])
    fixed = 0
    for i, p in enumerate(pts):
        dp = p / "data.parquet"
        if not dp.exists(): continue
        try:
            pf = pq.ParquetFile(dp)
            s = pf.schema_arrow
            needs_fix = False
            if not fix_type_only:
                if s.names.count("date") > 1:
                    needs_fix = True
            else:
                for j in range(len(s.names)):
                    nm, ct = s.names[j], str(s.field(j).type)
                    if nm in TIMESTAMP_COLS and ("date32" in ct or "dictionary" in ct):
                        needs_fix = True
                    elif nm in STRING_COLS and "large_string" in ct:
                        needs_fix = True
                    elif (nm in NULLABLE_DOUBLE.get(tname, frozenset()) and "null" in ct):
                        needs_fix = True
                    elif (nm in INT_TO_DOUBLE.get(tname, frozenset()) and "int" in ct):
                        needs_fix = True
                    elif "dictionary" in ct and "values=string" in ct and nm not in TIMESTAMP_COLS:
                        needs_fix = True
            if not needs_fix: continue
            backup(tname, p.name.replace("date=",""), p)
            combined = pa.concat_tables([
                normalize(pf.read_row_group(gi), tname)
                for gi in range(pf.metadata.num_row_groups)
            ], promote_options="permissive")
            pq.write_table(combined, dp, version="2.6")
            fixed += 1
            if fixed % 500 == 0:
                log(f"  {tname}: {fixed}/{i+1} fixed so far...")
        except Exception as e:
            log(f"  ERROR {tname}/{p.name}: {e}")
    return fixed

def main():
    log("=" * 60)
    log("Schema Fix v3 — LIVE")
    log("=" * 60)

    # P0: Fix duplicate date cols
    for t in ["stk_limit_price", "limit_list"]:
        log(f"\nP0: {t}...")
        n = fix_table(t, fix_type_only=False)
        log(f"  {t}: {n} partitions fixed")

    # P1: Fix type normalization
    for t in ["stock_valuation", "adj_factor", "money_flow", "industry_daily", "daily_basic"]:
        log(f"\nP1: {t}...")
        n = fix_table(t, fix_type_only=True)
        log(f"  {t}: {n} partitions fixed")

    log("\n" + "=" * 60)
    log("Done! Backups saved to: data_cache/_backups_schema_v3/")

if __name__ == "__main__":
    main()
