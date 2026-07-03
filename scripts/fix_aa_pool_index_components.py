"""
修复 AA Pool 的 index_components 快照缺失问题。

问题：data sync daily 刷新后，000985.SH（中证全指）成分股丢失，
导致 get_stock_pool('AA') 返回空列表。

修复方式：从 stock_daily 数据中提取所有标的，按 AA pool 规则过滤，
写入 index_components 快照的每个分区。

用法：
    .venv/bin/python3 scripts/fix_aa_pool_index_components.py
"""
from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path

import duckdb

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
SNAP_DIR = ROOT / "data_cache" / "market_data" / "snapshot" / "index_components"
STOCK_DAILY_DIR = ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"


def get_aa_pool_symbols() -> list[str]:
    """从 stock_daily 提取 AA pool 标的。"""
    conn = duckdb.connect()
    try:
        daily_path = str(STOCK_DAILY_DIR)
        sql = f"""
            SELECT DISTINCT symbol
            FROM read_parquet('{daily_path}/**/*.parquet',
                              hive_partitioning=true,
                              union_by_name=true)
            WHERE symbol IS NOT NULL
              AND symbol != ''
              AND NOT regexp_matches(symbol, '^[3468]')
              AND NOT regexp_matches(symbol, '^68')
        """
        result = conn.execute(sql).fetchdf()
        symbols = sorted(result["symbol"].tolist())
        logger.info("AA pool: %d symbols from stock_daily", len(symbols))
        return symbols
    except Exception as e:
        logger.error("Failed to read stock_daily: %s", e)
        return []
    finally:
        conn.close()


def build_values_clause(symbols: list[str]) -> str:
    """Build a DuckDB VALUES clause from symbols list."""
    parts = []
    for s in symbols:
        safe = s.replace("'", "''")
        parts.append(f"('{safe}')")
    return ",\n".join(parts)


def main() -> int:
    logger.info("=== Fix AA Pool Index Components ===")

    if not SNAP_DIR.exists() or not STOCK_DAILY_DIR.exists():
        logger.error("Required directories not found")
        return 1

    symbols = get_aa_pool_symbols()
    if not symbols:
        logger.error("No symbols extracted!")
        return 1

    partitions = sorted([d.name for d in SNAP_DIR.iterdir() if d.is_dir() and d.name.startswith("date=")])
    logger.info("Found %d partitions", len(partitions))

    if not partitions:
        logger.error("No partitions found!")
        return 1

    # Build VALUES clause once
    values_clause = build_values_clause(symbols)

    conn = duckdb.connect()
    updated = 0
    skipped = 0
    failed = 0

    for part in partitions:
        part_dir = SNAP_DIR / part
        out_file = part_dir / "data.parquet"
        date_str = part.replace("date=", "")

        try:
            if out_file.exists():
                # Check if 000985.SH already exists
                has_it = conn.execute(f"""
                    SELECT COUNT(*) > 0
                    FROM read_parquet('{out_file}')
                    WHERE index_code = '000985.SH'
                    LIMIT 1
                """).fetchone()[0]

                if has_it:
                    skipped += 1
                    continue

            # Write merged data via temp file
            with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False, dir=str(part_dir)) as tmp:
                tmp_path = tmp.name

            if out_file.exists():
                merge_sql = f"""
                    COPY (
                        SELECT * FROM read_parquet('{out_file}')
                        WHERE index_code != '000985.SH'
                        UNION ALL
                        SELECT
                            '000985.SH'::VARCHAR AS index_code,
                            '{date_str}'::DATE AS date,
                            t.symbol::VARCHAR
                        FROM (VALUES {values_clause}) AS t(symbol)
                    ) TO '{tmp_path}' (FORMAT PARQUET)
                """
            else:
                merge_sql = f"""
                    COPY (
                        SELECT
                            '000985.SH'::VARCHAR AS index_code,
                            '{date_str}'::DATE AS date,
                            t.symbol::VARCHAR
                        FROM (VALUES {values_clause}) AS t(symbol)
                    ) TO '{tmp_path}' (FORMAT PARQUET)
                """

            conn.execute(merge_sql)
            # Atomically replace
            import shutil
            shutil.move(tmp_path, str(out_file))
            updated += 1

            if updated % 20 == 0:
                logger.info("  Progress: %d/%d partitions updated", updated, len(partitions))

        except Exception as e:
            logger.error("  %s: FAILED - %s", part, e)
            failed += 1
            # Clean up temp file
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except NameError:
                pass

    conn.close()

    logger.info("Summary: %d updated, %d skipped, %d failed", updated, skipped, failed)

    # Verify
    conn = duckdb.connect()
    try:
        snap_path = str(SNAP_DIR)
        result = conn.execute(f"""
            SELECT index_code, COUNT(DISTINCT date) as partitions, COUNT(*) as rows
            FROM read_parquet('{snap_path}/**/*.parquet', hive_partitioning=true)
            WHERE index_code = '000985.SH'
            GROUP BY index_code
        """).fetchdf()
        if not result.empty:
            logger.info("Verification PASSED: 000985.SH has %d rows across %d partitions",
                       result.iloc[0]["rows"], result.iloc[0]["partitions"])
        else:
            logger.warning("Verification FAILED: 000985.SH still not found!")
    finally:
        conn.close()

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
