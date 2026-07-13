#!/usr/bin/env python3
"""clean_financial_extras.py — Migration: drop stray Chinese columns from existing partitions.

Background
----------
``eastmoney_adapter.get_financial`` historically returned the original Sina API
Chinese-named columns alongside their English-mapped copies (via
``df[new] = df[old]`` without dropping ``old``). This caused ~148 extra columns
in ``financial_balance`` partitions and ~83 in ``financial_income``.

Commit 7b263c9 fixed the adapter to drop Chinese columns after mapping; this
script cleans up *existing* partitions already on disk so they match the new
schema.

Behavior
- Iterates partitions in:
    ``data_cache/market_data/quarterly/financial_balance/``,
    ``data_cache/market_data/quarterly/financial_income/``,
    ``data_cache/market_data/quarterly/financial_cashflow/``,
    ``data_cache/market_data/quarterly/finance_indicators/``.
- For each ``data.parquet`` found:
    1. Reads it via ``pyarrow.parquet``.
    2. Drops columns whose name contains a CJK character (regex
       ``[\\u4e00-\\u9fff]``), including the original Sina Chinese columns
       that were left behind by the old adapter.
    3. If no such columns exist, skips rewriting — the script is idempotent.
    4. Otherwise writes the cleaned DataFrame back to the same path,
       preserving the partition structure (Hive-style ``key=value`` dirs).
- Uses a ``ThreadPoolExecutor`` with up to 8 workers for parallelism.
- Prints progress every 50 partitions per table.
- Handles errors per-partition (logs and continues).

Usage
-----
```
uv run python3 scripts/migrate/clean_financial_extras.py
```
"""

from __future__ import annotations

import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd  # noqa: TC002
import pyarrow as pa
import pyarrow.parquet as pq

# Detects CJK Unified Ideographs — original Sina API column names.
_CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")

# Number of worker threads for parallel partition processing.
MAX_WORKERS = 8

# Progress print cadence (every N partitions).
PROGRESS_EVERY = 50

# Project root — script lives at <root>/scripts/migrate/.
ROOT = Path(__file__).resolve().parent.parent.parent

# Tables to clean, relative to data_cache/market_data/quarterly/.
TABLES = [
    "financial_balance",
    "financial_income",
    "financial_cashflow",
    "finance_indicators",
]


def _has_chinese_cols(df: pd.DataFrame) -> list[str]:
    """Return the list of columns containing CJK characters."""
    return [c for c in df.columns if isinstance(c, str) and _CHINESE_RE.search(c)]


def _clean_one(path: Path) -> tuple[bool, int, int, str]:
    """Clean one partition parquet file.

    Returns
    -------
    (rewrote, n_cols_before, n_cols_after, msg)
        rewon=True if file was rewritten; False if skipped (idempotent).
    """
    try:
        # Read directly via ParquetFile — pq.read_table would treat the path
        # as a Hive dataset (parent dir is `report_date=...`) and try to merge
        # the partition column with the in-file column, which fails when the
        # in-file column has a different type (date32 vs string-from-path).
        pf = pq.ParquetFile(path)
        df = pf.read().to_pandas()
        chinese = _has_chinese_cols(df)
        if not chinese:
            return (False, len(df.columns), len(df.columns), "skip (no chinese cols)")
        before = len(df.columns)
        df = df.drop(columns=chinese, errors="ignore")
        after = len(df.columns)
        # Write back via pyarrow to preserve column types. The Hive-style
        # partition `report_date=<value>` is encoded in the path; the parquet
        # file itself contains the full schema including `report_date`.
        out_table = pa.Table.from_pandas(df, preserve_index=True)
        pq.write_table(out_table, path, compression="snappy")
        return (True, before, after, f"dropped {len(chinese)} chinese cols")
    except Exception as e:
        return (False, 0, 0, f"ERROR: {type(e).__name__}: {e!s}"[:200])


def _gather_partitions(table_dir: Path) -> list[Path]:
    """Find all data.parquet files under `table_dir` (recursive)."""
    if not table_dir.exists():
        return []
    return sorted(table_dir.rglob("data.parquet"))


def _process_table(table: str) -> dict:
    """Process all partitions for one table."""
    table_dir = ROOT / "data_cache" / "market_data" / "quarterly" / table
    paths = _gather_partitions(table_dir)
    n_total = len(paths)
    n_rewritten = 0
    n_skipped = 0
    n_errors = 0
    print(f"\n=== {table} ({n_total} partitions) ===")
    if not paths:
        print("  (no partitions found)")
        return {
            "table": table,
            "total": 0,
            "rewritten": 0,
            "skipped": 0,
            "errors": 0,
        }
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(_clean_one, p): p for p in paths}
        for i, fut in enumerate(as_completed(futures), start=1):
            path = futures[fut]
            try:
                rewrote, _before, _after, msg = fut.result()
            except Exception as e:
                n_errors += 1
                print(
                    f"  [{i}/{n_total}] {path.name}: FATAL {type(e).__name__}: {e!s}"[
                        :200
                    ]
                )
                continue
            if rewrote:
                n_rewritten += 1
            else:
                n_skipped += 1
                if "ERROR" in msg:
                    n_errors += 1
            if i % PROGRESS_EVERY == 0 or i == n_total:
                print(
                    f"  [{i}/{n_total}] rewritten={n_rewritten} "
                    f"skipped={n_skipped} errors={n_errors}"
                )
    return {
        "table": table,
        "total": n_total,
        "rewritten": n_rewritten,
        "skipped": n_skipped,
        "errors": n_errors,
    }


def main() -> int:
    """Run the migration. Returns 0 on success, 1 if any partition errored."""
    print("=" * 60)
    print("clean_financial_extras — drop stray Chinese columns from partitions")
    print(f"root: {ROOT}")
    print(f"tables: {TABLES}")
    print("=" * 60)
    summary = []
    any_errors = False
    for table in TABLES:
        result = _process_table(table)
        summary.append(result)
        if result["errors"] > 0:
            any_errors = True
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for r in summary:
        print(
            f"  {r['table']:<22} total={r['total']:>5} "
            f"rewritten={r['rewritten']:>5} "
            f"skipped={r['skipped']:>5} errors={r['errors']:>3}"
        )
    print("=" * 60)
    print("Done.")
    return 1 if any_errors else 0


if __name__ == "__main__":
    sys.exit(main())
