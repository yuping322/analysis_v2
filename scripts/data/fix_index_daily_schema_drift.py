"""Fix index_daily schema drift — old files used `index_code` (9 cols),
new files use `ts_code` (13 cols). Migrate all old files to the new schema
by adding ts_code, symbol, pre_close, change, pct_chg columns.

This is a one-time migration. New files are already correct.
"""

from __future__ import annotations

import logging
import pathlib

import duckdb

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("fix_index_daily")

ROOT = pathlib.Path("data_cache/market_data/daily/index_daily")

NEW_SCHEMA_COLS = [
    "ts_code",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "pre_close",
    "change",
    "pct_chg",
    "symbol",
    "_source",
]


def main() -> None:
    con = duckdb.connect()
    # Find all old-schema files (date partitions with index_code but no ts_code)
    old_files = con.execute(f"""
        SELECT file
        FROM glob('{ROOT}/date=*/data.parquet')
        WHERE file NOT LIKE '%tmp%'
    """).fetchall()
    log.info("scanning %d index_daily files", len(old_files))

    fixed = 0
    already_new = 0
    errors = 0
    for (path_str,) in old_files:
        path = pathlib.Path(path_str)
        path_str = str(path).replace(chr(39), chr(39) + chr(39))
        # Check current schema
        cols = [
            c[0]
            for c in con.execute(
                f"DESCRIBE SELECT * FROM read_parquet('{path}', union_by_name=true)"
            ).fetchall()
        ]
        if "ts_code" in cols and "index_code" not in cols:
            already_new += 1
            continue
        if "index_code" not in cols:
            log.warning("unknown schema for %s: %s", path, cols)
            errors += 1
            continue
        # Rewrite with new schema
        try:
            con.execute(f"""
                COPY (
                    SELECT
                      index_code        AS ts_code,
                      date,
                      open, high, low, close, volume, amount,
                      NULL::DOUBLE      AS pre_close,
                      NULL::DOUBLE      AS change,
                      NULL::DOUBLE      AS pct_chg,
                      LOWER(index_code) AS symbol,
                      _source
                    FROM read_parquet('{path}', union_by_name=true)
                ) TO '{path}.new' (FORMAT PARQUET, COMPRESSION 'snappy')
            """)
            # Atomic replace
            pathlib.Path(path).rename(path.with_suffix(".bak"))
            pathlib.Path(f"{path}.new").rename(path)
            fixed += 1
        except Exception as e:
            log.error("failed %s: %s", path, e)
            errors += 1
            pathlib.Path(f"{path}.new").unlink(missing_ok=True)

    log.info("fixed %d files, %d already new, %d errors", fixed, already_new, errors)


if __name__ == "__main__":
    main()
