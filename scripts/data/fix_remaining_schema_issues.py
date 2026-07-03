#!/usr/bin/env python3
"""
fix_remaining_schema_issues.py

Fix remaining schema/data issues:
1. stock_valuation: 
   - 476 parts with duplicate 'date' column (2016-01-15〜2026-07-02)
   - 740 parts with large_string types
   - All parts: ensure date=timestamp[us], symbol=string
2. adj_factor: mixed date32[day]/column ordering/large_string

Usage: python3 scripts/data/fix_remaining_schema_issues.py [--dry-run] [--verbose]
"""
from __future__ import annotations

import os, sys, shutil
from datetime import datetime
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc

ROOT = Path(__file__).resolve().parent.parent.parent
DDIR = ROOT / "data_cache" / "market_data" / "daily"
BDIR = ROOT / "data_cache" / "_backups_final_fix2"
DRY = "--dry-run" in sys.argv
VB = "--verbose" in sys.argv

BDIR.mkdir(parents=True, exist_ok=True)

stats: dict[str, int] = {}

def log(m):
    print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)

def parts(t: str):
    d = DDIR / t
    if not d.is_dir(): return []
    return sorted([e.name.replace("date=", "")
                   for e in d.iterdir() if e.name.startswith("date=")])

def ppath(t: str, ds: str) -> str:
    return f"{DDIR}/{t}/date={ds}/data.parquet"

def has_parquet(t: str, ds: str) -> bool:
    return os.path.exists(ppath(t, ds))

def backup(t: str, ds: str):
    src = ppath(t, ds)
    if not os.path.exists(src): return
    d = BDIR / t; d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, d / f"{ds}.parquet")


# ═══════════════════════════════════════════════════════════════════
# P1: Fix stock_valuation - ALL issues (dup date, large_string, date type)
# ═══════════════════════════════════════════════════════════════════
def fix_stock_valuation():
    """Fix stock_valuation comprehensively.
    
    Approach: For EVERY partition, use ParquetFile.iter_batches() to read,
    then clean up column issues (duplicates, type casting), and write back.
    This handles both dup-date and large_string issues in one pass.
    """
    t = "stock_valuation"
    fixed_dup = 0
    fixed_ls = 0
    already_clean = 0
    errors = 0
    
    for ds in parts(t):
        p = ppath(t, ds)
        if not os.path.exists(p): continue
        
        try:
            pf = pq.ParquetFile(p)
            raw_names = pf.schema_arrow.names
            # Check if there's a duplicate 'date' column by looking at raw column metadata
            # The ParquetFile schema dedupes, so check the actual Parquet schema
            col_names = [pf.metadata.schema.column(i).name for i in range(pf.metadata.num_columns)]
            has_dup = col_names.count("date") > 1
            
            # Check for large_string in the clean schema
            s = pf.schema_arrow
            cn = list(s.names)
            has_ls = any(
                (n == "symbol" or n == "_source") and 
                i < len(s.types) and pa.types.is_large_string(s.types[i])
                for i, n in enumerate(cn)
            )
            
            # Check date type
            date_type = None
            if "date" in cn:
                di = cn.index("date")
                date_type = str(s.types[di]) if di < len(s.types) else None
            
            if not has_dup and not has_ls and date_type == "timestamp[us]":
                already_clean += 1
                continue
            
            if VB:
                issues = []
                if has_dup: issues.append("dup")
                if has_ls: issues.append("large_str")
                if date_type and date_type != "timestamp[us]": issues.append(date_type)
                log(f"  {t}/{ds}: fixing {','.join(issues)}")
            
            if DRY:
                if has_dup: fixed_dup += 1
                if has_ls: fixed_ls += 1
                continue
            
            backup(t, ds)
            
            # Read all batches (iter_batches handles duplicates)
            batches = []
            for batch in pf.iter_batches():
                bcn = list(batch.schema.names)
                # Check for duplicate names in the batch
                if bcn.count("date") > 1:
                    # Find the last occurrence of 'date' and drop it
                    last_idx = max(i for i, n in enumerate(bcn) if n == "date")
                    keep_idx = [i for i in range(len(bcn)) if i != last_idx]
                    bcn = [bcn[i] for i in keep_idx]
                    batch = pa.RecordBatch.from_arrays(
                        [batch.column(i) for i in keep_idx],
                        names=bcn
                    )
                
                # Cast columns
                for i, n in enumerate(bcn):
                    col = batch.column(i)
                    if n == "date" and str(col.type) != "timestamp[us]":
                        # Convert date32[day] or dict<string> to timestamp[us]
                        if str(col.type) != "timestamp[us]":
                            # Try parsing string dates
                            if pa.types.is_dictionary(col.type):
                                col = pa.chunked_array(col).combine_chunks().dictionary_decode()
                            if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
                                col = pc.strptime(col, format="%Y-%m-%d", unit="us")
                            elif str(col.type) == "date32[day]":
                                col = col.cast(pa.timestamp("us"))
                            else:
                                col = col.cast(pa.timestamp("us"))
                        elif str(col.type) == "timestamp[ns]":
                            col = col.cast(pa.timestamp("us"))
                        batch = batch.set_column(i, "date", col)
                    elif n == "date" and str(col.type) == "timestamp[ns]":
                        col = col.cast(pa.timestamp("us"))
                        batch = batch.set_column(i, "date", col)
                    elif n in ("symbol", "_source") and pa.types.is_large_string(col.type):
                        col = col.cast(pa.utf8())
                        batch = batch.set_column(i, n, col)
                
                batches.append(batch)
            
            if batches:
                tbl = pa.Table.from_batches(batches)
                pq.write_table(tbl, p, version="2.6")
                if has_dup: fixed_dup += 1
                if has_ls: fixed_ls += 1
                stats["fixed_all"] = stats.get("fixed_all", 0) + 1
            
        except Exception as e:
            log(f"  ERROR {t}/{ds}: {e}")
            errors += 1
            stats["errors"] = stats.get("errors", 0) + 1
    
    stats["sv_dup"] = fixed_dup
    stats["sv_ls"] = fixed_ls
    stats["sv_clean"] = already_clean
    stats["sv_err"] = errors
    log(f"  {t}: {fixed_dup} dup-fixed, {fixed_ls} large_str-fixed, {already_clean} clean, {errors} errors")


# ═══════════════════════════════════════════════════════════════════
# P2: Fix adj_factor schema
# ═══════════════════════════════════════════════════════════════════
def fix_adj_factor():
    """Standardize adj_factor to [symbol(string), date(timestamp[us]), adj_factor(double)].
    
    Current state:
      old: [symbol(large_string), adj_factor(double), date(timestamp[us])]
      new: [symbol(string), date(date32[day]), adj_factor(double)]
    Target: [symbol(string), date(timestamp[us]), adj_factor(double)]
    """
    t = "adj_factor"
    fixed = 0
    canon = ["symbol", "date", "adj_factor"]
    
    for ds in parts(t):
        p = ppath(t, ds)
        if not os.path.exists(p): continue
        try:
            s = pq.ParquetFile(p).schema_arrow
            cn = list(s.names)
            
            # Check if already canonical
            if (cn == canon and 
                str(s.types[0]) == "string" and 
                str(s.types[1]) == "timestamp[us]" and
                str(s.types[2]) == "double"):
                continue
            
            if VB: log(f"  {t}/{ds}: fixing ({cn}, date={s.types[cn.index('date')] if 'date' in cn else '?'})")
            if DRY:
                fixed += 1
                continue
            
            backup(t, ds)
            
            tbl = pq.read_table(p)
            cols = {}
            for n in cn:
                col = tbl.column(n)
                if n == "symbol" and pa.types.is_large_string(col.type):
                    col = col.cast(pa.utf8())
                elif n == "date":
                    dt = str(col.type)
                    if dt == "date32[day]":
                        col = col.cast(pa.timestamp("us"))
                    elif dt == "timestamp[us]":
                        pass  # fine as-is
                    else:
                        col = col.cast(pa.timestamp("us"))
                cols[n] = col
            
            new_cols = [cols[n] for n in canon if n in cols]
            tbl2 = pa.Table.from_arrays(new_cols, names=[n for n in canon if n in cols])
            pq.write_table(tbl2, p, version="2.6")
            fixed += 1
            stats["fixed_all"] = stats.get("fixed_all", 0) + 1
        except Exception as e:
            log(f"  ERROR {t}/{ds}: {e}")
            stats["errors"] = stats.get("errors", 0) + 1
    
    stats["af_fixed"] = fixed
    log(f"  {t}: {fixed} partitions fixed")


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════
def main():
    log(f"DRY={'dry-run' if DRY else 'exec'} VB={VB}")
    if DRY: log("  (dry-run - no changes)")
    log("="*60)
    
    log("P1: Fix stock_valuation (dup date + large_string)")
    fix_stock_valuation()
    
    log("P2: Fix adj_factor schema")
    fix_adj_factor()
    
    log("="*60)
    log("SUMMARY")
    for k, v in sorted(stats.items()):
        log(f"  {k}: {v}")
    if DRY: log("  (dry-run)")
    
    # Verify
    log("\nVerification:")
    import subprocess
    vcmds = [
        ("stock_valuation dup check",
         'python3 -c "import pyarrow.parquet as pq; from pathlib import Path; '
         'd=Path(\'data_cache/market_data/daily/stock_valuation\'); '
         'parts=[p for p in d.iterdir() if p.name.startswith(\'date=\')]; '
         'n=sum(1 for p in parts if pq.ParquetFile(p/\'data.parquet\').metadata.schema.column_names.count(\'date\')>1); '
         'print(f\'\\n  {len(parts)} parts, {n} have dup date\')"'),
        ("adj_factor schema check",
         'python3 -c "import pyarrow.parquet as pq; from pathlib import Path; '
         'd=Path(\'data_cache/market_data/daily/adj_factor\'); '
         'parts=[p for p in d.iterdir() if p.name.startswith(\'date=\')]; '
         'd32=sum(1 for p in parts if '
         '  str(pq.ParquetFile(p/\'data.parquet\').schema_arrow.field(1).type)==\'date32[day]\'); '
         'print(f\'  {len(parts)} parts, {d32} have date32[day]\')"'),
    ]
    for label, cmd in vcmds:
        print(f"  {label}:")
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
        if r.returncode == 0:
            print(r.stdout.rstrip())
        else:
            print(f"  ERROR: {r.stderr[:150]}")

if __name__ == "__main__":
    main()
