#!/usr/bin/env python3
"""
Fix remaining schema issues in data_cache/market_data.

P0 - CRITICAL
  1. stock_valuation: 476+ parts missing 'date' -> add from dir name
  2. dragon_tiger: _source <NA>, reason string -> utf8

P1 - IMPORTANT
  3. daily_basic: drop extra cols (close,pe,ps), fix missing date on last part
  4. money_flow: add missing cols to old partitions
  5. margin_trading/adj_factor: convert string dates -> timestamp[us]

P2 - Date unification
  - Convert string/ts[ns] dates to timestamp[us] across ALL tables

Usage: python3 fix_all_remaining.py [--dry-run] [--verbose]
"""
from __future__ import annotations
import os, sys, shutil
from datetime import datetime, date
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc

ROOT = Path(__file__).resolve().parent.parent.parent
DDIR = ROOT / "data_cache" / "market_data" / "daily"
BDIR = ROOT / "data_cache" / "_backups_final_fix"
DRY = "--dry-run" in sys.argv
VB = "--verbose" in sys.argv
BDIR.mkdir(parents=True, exist_ok=True)
stats = {}

def log(m):
    print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)

def bkup(t, ds):
    s = DDIR / t / f"date={ds}" / "data.parquet"
    if s.exists():
        d = BDIR / t; d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, d / f"{ds}.parquet")

def parts(t):
    d = DDIR / t
    if not d.is_dir(): return []
    return sorted((e.name.replace("date=",""), str(e))
                  for e in d.iterdir() if e.name.startswith("date="))

def rdt(p):
    return pq.read_table(p)

def wtt(tbl, p):
    pq.write_table(tbl, p, version="2.6")

# ── P0.1 stock_valuation missing date ─────────────────────────────
def fix_sv():
    t = "stock_valuation"; n = 0
    for ds, pp in parts(t):
        p = f"{pp}/data.parquet"; 
        if not os.path.exists(p): continue
        s = pq.ParquetFile(p).schema_arrow
        if "date" not in s.names:
            log(f"  {t}/{ds}: add date col")
            if not DRY:
                bkup(t, ds)
                tbl = rdt(p)
                a = pa.array([datetime.strptime(ds,"%Y-%m-%d")]*len(tbl), type=pa.timestamp("us"))
                tbl = tbl.add_column(0, "date", a)
                wtt(tbl, p)
            n += 1
    stats["sv_date"] = n
    log(f"  {t}: {n} partitions fixed")

# ── P0.2 dragon_tiger ────────────────────────────────────────────
def fix_dt():
    t = "dragon_tiger"; n = 0
    for ds, pp in parts(t):
        p = f"{pp}/data.parquet"
        s = pq.ParquetFile(p).schema_arrow
        need = False
        for c in ["_source","reason"]:
            i = s.get_field_index(c)
            if i >= 0 and s.field(i).type == pa.string(): need = True
        if not need: continue
        log(f"  {t}/{ds}: fix _source/reason")
        if not DRY:
            bkup(t, ds)
            tbl = rdt(p)
            for c in ["_source","reason"]:
                i = tbl.schema.get_field_index(c)
                if i >= 0 and tbl.schema.field(i).type == pa.string():
                    col = tbl.column(c)
                    if c == "_source": col = pc.fill_null(col, "normalized")
                    tbl = tbl.set_column(i, c, col.cast(pa.utf8()))
            wtt(tbl, p)
        n += 1
    stats["dt"] = n
    log(f"  {t}: {n} partitions fixed")

# ── P1.1 daily_basic ─────────────────────────────────────────────
def fix_db():
    t = "daily_basic"
    canon = {"symbol","date","pe_ttm","pe_lyr","pb","ps_ttm","pcf_ttm",
             "dv_ratio","dv_ttm","total_mv","circ_mv","turnover_rate",
             "turnover_rate_f","volume_ratio","total_share","float_share","free_share"}
    n = 0
    for ds, pp in parts(t):
        p = f"{pp}/data.parquet"
        s = pq.ParquetFile(p).schema_arrow
        cur = set(s.names)
        extra = cur - canon
        missing = canon - cur
        if not extra and not missing:
            continue
        log(f"  {t}/{ds}: extra={extra} missing={missing}")
        if not DRY:
            bkup(t, ds)
            tbl = rdt(p)
            # Drop extra
            for c in extra:
                tbl = tbl.drop([c])
            # Add missing with nulls
            for c in missing:
                if c == "date":
                    a = pa.array([datetime.strptime(ds,"%Y-%m-%d")]*len(tbl), type=pa.timestamp("us"))
                    tbl = tbl.add_column(0, "date", a)
                else:
                    tbl = tbl.append_column(c, pa.nulls(len(tbl), type=pa.float64()))
            wtt(tbl, p)
        n += 1
    stats["db"] = n
    log(f"  {t}: {n} partitions fixed")

# ── P1.2 money_flow ──────────────────────────────────────────────
def fix_mf():
    t = "money_flow"
    canon = {"symbol","date","net_inflow","super_large_net_inflow",
             "large_net_inflow","medium_net_inflow","small_net_inflow",
             "net_inflow_pct","super_large_net_inflow_pct",
             "large_net_inflow_pct","medium_net_inflow_pct",
             "small_net_inflow_pct","_source"}
    n = 0
    for ds, pp in parts(t):
        p = f"{pp}/data.parquet"
        s = pq.ParquetFile(p).schema_arrow
        cur = set(s.names)
        missing = canon - cur
        if not missing: continue
        if VB: log(f"  {t}/{ds}: add {missing}")
        if not DRY:
            bkup(t, ds)
            tbl = rdt(p)
            for c in missing:
                tbl = tbl.append_column(c, pa.nulls(len(tbl), type=pa.float64()))
            wtt(tbl, p)
        n += 1
    stats["mf"] = n
    log(f"  {t}: {n} partitions fixed")

# ── P1.3 margin_trading date type ────────────────────────────────
def fix_date_ts(t):
    n = 0
    for ds, pp in parts(t):
        p = f"{pp}/data.parquet"
        s = pq.ParquetFile(p).schema_arrow
        if "date" not in s.names: continue
        dt = s.field("date").type
        # Convert string dates -> timestamp[us]
        if dt in (pa.utf8(), pa.large_utf8()):
            log(f"  {t}/{ds}: {dt} -> ts[us]")
            if not DRY:
                bkup(t, ds)
                tbl = rdt(p)
                dc = pc.strptime(tbl.column("date"), format="%Y-%m-%d", unit="us")
                tbl = tbl.set_column(tbl.schema.get_field_index("date"),"date",
                                     dc.cast(pa.timestamp("us")))
                wtt(tbl, p)
            n += 1
    stats[f"{t}_date"] = n
    log(f"  {t}: {n} partitions")

# ── P2 Unified date fix (string/ts[ns] -> ts[us]) ────────────────
def fix_dates_all():
    total = 0
    # Skip tables already handled by P1.3 or that don't need it
    skip = {"stock_valuation","dragon_tiger","money_flow"}
    tables = sorted(e for e in os.listdir(DDIR)
                    if (DDIR/e).is_dir() and not e.startswith("_") and e not in skip)
    for t in tables:
        n = 0
        for ds, pp in parts(t):
            p = f"{pp}/data.parquet"
            if not os.path.exists(p): continue
            try:
                s = pq.ParquetFile(p).schema_arrow
                if "date" not in s.names: continue
                dt = s.field("date").type
                need = (dt in (pa.utf8(),pa.large_utf8()) or
                        (pa.types.is_timestamp(dt) and str(dt) != "timestamp[us]"))
                if not need: continue
                if VB: log(f"  {t}/{ds}: {dt}")
                if not DRY:
                    bkup(t, ds)
                    tbl = rdt(p)
                    dc = tbl.column("date")
                    if dc.type in (pa.utf8(),pa.large_utf8()):
                        dc = pc.strptime(dc, format="%Y-%m-%d", unit="us")
                    tbl = tbl.set_column(tbl.schema.get_field_index("date"),"date",
                                         dc.cast(pa.timestamp("us")))
                    wtt(tbl, p)
                n += 1
            except Exception as e:
                log(f"  ERROR {t}/{ds}: {e}")
        if n:
            log(f"  {t}: {n} partitions")
            total += n
    stats["date_all"] = total
    log(f"  Total: {total} partitions")

# ── Main ─────────────────────────────────────────────────────────
def main():
    log(f"DRY={DRY}"); 
    if DRY: log("(dry-run)")
    log("="*60)
    log("P0.1 stock_valuation date"); fix_sv()
    log("P0.2 dragon_tiger source"); fix_dt()
    log("P1.1 daily_basic cols"); fix_db()
    log("P1.2 money_flow cols"); fix_mf()
    log("P1.3 margin_trading date"); fix_date_ts("margin_trading")
    log("P1.3 adj_factor date"); fix_date_ts("adj_factor")
    log("P2 unify dates"); fix_dates_all()
    log("="*60); log("SUMMARY"); log("="*60)
    for k,v in sorted(stats.items()): log(f"  {k}: {v}")
    if DRY: log("(dry-run)")
    log("\nFinal audit:")
    for t in ["stock_valuation","daily_basic","money_flow","margin_trading","adj_factor","dragon_tiger"]:
        ps = parts(t)
        if not ps: log(f"  {t}: NO DATA"); continue
        for lbl,(ds,pp) in [("first",ps[0]),("last",ps[-1])]:
            p = f"{pp}/data.parquet"
            if os.path.exists(p):
                s = pq.ParquetFile(p).schema_arrow
                dt = str(s.field("date").type) if "date" in s.names else "MISSING"
                log(f"  {t}({lbl},{ds}): {len(s.names)} cols, date={dt}")

if __name__ == "__main__":
    main()
