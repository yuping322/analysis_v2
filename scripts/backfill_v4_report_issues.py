"""
backfill_v4_report_issues.py — 修复 data_unify_v4_report.md 中所有可修复的数据质量问题

修复清单:
  1. stock_daily.date 列空值 → 从分区键回填 (26.5% → 0%)
  2. stock_daily.pre_close → 用前日 close 回填 (LAG)
  3. stock_daily.change/change_pct/amplitude → 计算回填
  4. fund_portfolio 旧 ann_date 分区 → 清理删除
  5. stock_valuation.date 列空值 → 从分区键回填 (7.5% → 0%)
  6. stock_valuation.turnover_ratio → 从 stock_daily.volume/total_shares 推算
"""

import shutil, sys, time
import duckdb
import pyarrow.parquet as pq
import pyarrow as pa
from pathlib import Path
from datetime import datetime

DATA_DIR = Path("data_cache/market_data/daily")


def log(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def fmt(n):
    if n >= 1_000_000: return f"{n/1_000_000:.2f}M"
    if n >= 1_000: return f"{n/1_000:.1f}K"
    return str(n)


# ──────────── FIX 1: stock_daily.date from partition key ────────────
def fix_date_column(table_name):
    """For Hive-partitioned tables where date column has nulls, backfill from path."""
    base = DATA_DIR / table_name
    if not base.exists():
        log(f"  SKIP: {table_name} not found")
        return

    parts = sorted([d for d in base.iterdir() if d.is_dir()])
    fixed = 0
    rows = 0

    for p in parts:
        df_path = p / "data.parquet"
        if not df_path.exists():
            continue

        pf = pq.ParquetFile(str(df_path))
        if "date" not in pf.schema_arrow.names:
            continue

        tbl = pf.read()
        nulls = tbl.column("date").null_count
        if nulls == 0:
            continue

        pdate = p.name.split("=")[1]  # e.g., "2026-07-03"
        old = tbl.column("date")
        new_vals = [pdate if v is None else str(v) for v in old.to_pylist()]
        new_c = pa.array(new_vals, type=pa.date32())

        cols = []
        for i, name in enumerate(pf.schema_arrow.names):
            cols.append(new_c if name == "date" else tbl.column(i))

        pq.write_table(pa.table(dict(zip(pf.schema_arrow.names, cols))), str(df_path))
        fixed += 1
        rows += nulls

    log(f"  {table_name}: fixed {fixed} partitions, {fmt(rows)} rows")
    return fixed, rows


# ──────────── FIX 2+3: stock_daily pre_close/change/amplitude ────────────
def fix_stock_daily_derived():
    """Use DuckDB LAG to fill pre_close, then compute change/change_pct/amplitude."""
    log("══════ FIX 2+3: stock_daily pre_close + derived ──────")
    base = DATA_DIR / "stock_daily"
    staging = base.parent / "_sd_fix_staging"

    con = duckdb.connect()
    con.execute("SET threads=4")

    try:
        # Read only 2024+ partitions (that's where nulls are concentrated)
        # But for LAG to work we need the preceding data too, so read ALL
        con.execute(f"""
            CREATE OR REPLACE TEMP VIEW sd_raw AS
            SELECT * FROM read_parquet('{base}/**/data.parquet',
                hive_partitioning=true, hive_types={{'date': 'DATE'}})
        """)

        # Count fixable
        fixable = con.execute("""
            SELECT COUNT(*) FROM (
                SELECT *,
                    COALESCE(pre_close, LAG(close) OVER (PARTITION BY symbol ORDER BY date)) AS _pc
                FROM sd_raw
            ) sub WHERE pre_close IS NULL AND _pc IS NOT NULL
        """).fetchone()[0]
        log(f"  Rows fixable via LAG: {fmt(fixable)}")

        if fixable == 0:
            log("  Nothing to fix")
            return

        # Write fixed data via COPY (handles ALL columns, only computes the 4 derived)
        if staging.exists():
            shutil.rmtree(staging)

        con.execute(f"""
            COPY (
                WITH fixed AS (
                    SELECT *,
                        COALESCE(pre_close, LAG(close) OVER (PARTITION BY symbol ORDER BY date)) AS _pc
                    FROM sd_raw
                )
                SELECT
                    symbol, open, high, low, close,
                    _pc AS pre_close,
                    CASE WHEN fixed.change IS NOT NULL THEN fixed.change
                         WHEN _pc IS NOT NULL AND close IS NOT NULL THEN close - _pc
                         ELSE NULL END AS change,
                    CASE WHEN fixed.change_pct IS NOT NULL THEN fixed.change_pct
                         WHEN _pc IS NOT NULL AND _pc != 0 AND close IS NOT NULL
                         THEN (close - _pc) / _pc
                         ELSE NULL END AS change_pct,
                    CASE WHEN fixed.amplitude IS NOT NULL THEN fixed.amplitude
                         WHEN _pc IS NOT NULL AND _pc != 0 AND high IS NOT NULL AND low IS NOT NULL
                         THEN (high - low) / _pc
                         ELSE NULL END AS amplitude,
                    volume, amount, turnover_rate, adjust, _source,
                    date
                FROM fixed
            ) TO '{staging}' (FORMAT PARQUET, PARTITION_BY (date), OVERWRITE_OR_IGNORE)
        """)

        # Move files back
        log("  Moving files back...")
        moved = 0
        for sp in staging.iterdir():
            if not sp.is_dir():
                continue
            target = base / sp.name
            src = sp / "data.parquet"
            dst = target / "data.parquet"
            if not src.exists():
                continue
            if not target.exists():
                target.mkdir(parents=True)
            shutil.copy2(str(src), str(dst))
            moved += 1

        log(f"  Updated {moved} partitions")
    finally:
        con.close()
        if staging.exists():
            shutil.rmtree(staging)


# ──────────── FIX 4: fund_portfolio cleanup ────────────
def clean_fund_portfolio():
    """Remove old partitions where weight/shares are ~100% null (ann_date style)."""
    log("══════ FIX 4: fund_portfolio old partitions ──────")
    base = DATA_DIR / "fund_portfolio"
    removed = 0
    rows = 0

    for p in sorted(base.iterdir()):
        if not p.is_dir():
            continue
        df_path = p / "data.parquet"
        if not df_path.exists():
            continue

        pf = pq.ParquetFile(str(df_path))
        if "weight" not in pf.schema_arrow.names:
            continue

        tbl = pf.read()
        n = len(tbl)
        w_nulls = tbl.column("weight").null_count
        if w_nulls / n > 0.50:  # >50% null = old-style partition
            shutil.rmtree(p)
            removed += 1
            rows += n
            log(f"  Removed {p.name} ({n} rows, {w_nulls/n*100:.0f}% weight null)")

    log(f"  Removed {removed} partitions, {fmt(rows)} rows")


# ──────────── FIX 6: stock_valuation.turnover_ratio ────────────
def fix_turnover_ratio():
    """Compute turnover_ratio from stock_daily.volume / stock_valuation.total_shares."""
    log("══════ FIX 6: stock_valuation.turnover_ratio ──────")
    sv_base = DATA_DIR / "stock_valuation"
    sd_base = DATA_DIR / "stock_daily"
    staging = sv_base.parent / "_sv_tr_staging"

    con = duckdb.connect()
    con.execute("SET threads=4")

    try:
        con.execute(f"""
            CREATE OR REPLACE TEMP VIEW sv AS
            SELECT * FROM read_parquet('{sv_base}/**/data.parquet',
                hive_partitioning=true, hive_types={{'date': 'DATE'}})
        """)
        con.execute(f"""
            CREATE OR REPLACE TEMP VIEW sd AS
            SELECT * FROM read_parquet('{sd_base}/**/data.parquet',
                hive_partitioning=true, hive_types={{'date': 'DATE'}})
        """)

        fixable = con.execute("""
            SELECT COUNT(*) FROM sv
            WHERE turnover_ratio IS NULL AND total_shares IS NOT NULL AND total_shares > 0
        """).fetchone()[0]
        log(f"  Rows fixable: {fmt(fixable)}")

        if fixable == 0:
            log("  Nothing to fix")
            return

        if staging.exists():
            shutil.rmtree(staging)

        con.execute(f"""
            COPY (
                SELECT sv.symbol, pe_ratio, pb_ratio, ps_ratio, pcf_ratio, peg_ratio,
                       market_cap, circulating_market_cap,
                       total_shares, circulating_shares,
                       CASE WHEN sv.turnover_ratio IS NOT NULL THEN sv.turnover_ratio
                            WHEN sv.total_shares IS NOT NULL AND sv.total_shares > 0
                                 AND sd.volume IS NOT NULL
                            THEN CAST(sd.volume AS DOUBLE) / sv.total_shares * 100.0
                            ELSE NULL END AS turnover_ratio,
                       dv_ratio, dv_ttm,
                       sv.date, sv._source
                FROM sv
                LEFT JOIN sd ON sv.symbol = sd.symbol AND sv.date = sd.date
            ) TO '{staging}' (FORMAT PARQUET, PARTITION_BY (date), OVERWRITE_OR_IGNORE)
        """)

        log("  Moving files back...")
        for sp in staging.iterdir():
            if not sp.is_dir():
                continue
            target = sv_base / sp.name
            src = sp / "data.parquet"
            dst = target / "data.parquet"
            if not src.exists():
                continue
            if not target.exists():
                target.mkdir(parents=True)

            # Update only the turnover_ratio column
            stbl = pq.read_table(str(src))
            otbl = pq.read_table(str(dst))
            if len(otbl) != len(stbl):
                log(f"  SKIP {sp.name}: row count mismatch")
                continue

            tr = stbl.column("turnover_ratio")
            tr_idx = otbl.schema.get_field_index("turnover_ratio")
            cols = [stbl.column(i) if i == tr_idx else otbl.column(i)
                    for i in range(len(otbl.schema.names))]
            pq.write_table(pa.table(dict(zip(otbl.schema.names, cols))), str(dst))

        # Report result
        con.execute(f"""
            CREATE OR REPLACE TEMP VIEW sv2 AS
            SELECT * FROM read_parquet('{sv_base}/**/data.parquet',
                hive_partitioning=true, hive_types={{'date': 'DATE'}})
        """)
        remaining = con.execute("SELECT COUNT(*) FROM sv2 WHERE turnover_ratio IS NULL").fetchone()[0]
        total = con.execute("SELECT COUNT(*) FROM sv2").fetchone()[0]
        log(f"  Result: turnover_ratio nulls = {fmt(remaining)}/{fmt(total)} ({remaining/total*100:.1f}%)")

    finally:
        con.close()
        if staging.exists():
            shutil.rmtree(staging)


# ──────────── Main ────────────
if __name__ == "__main__":
    log("═══ Comprehensive data quality fix ═══")
    log(f"Data dir: {DATA_DIR.resolve()}")

    # Fix 1: stock_daily date column
    fix_date_column("stock_daily")

    # Fix 2+3: stock_daily pre_close/change/amplitude
    fix_stock_daily_derived()

    # Fix 4: fund_portfolio cleanup
    clean_fund_portfolio()

    # Fix 5: stock_valuation date column
    fix_date_column("stock_valuation")

    # Fix 6: turnover_ratio
    fix_turnover_ratio()

    log("═══ ALL FIXES COMPLETE ═══")
