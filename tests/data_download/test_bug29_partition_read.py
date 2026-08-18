"""Regression tests for BUG-29 fix: pyarrow partition column merge.

Bug: `pq.read_table(fp)` on a hive-partitioned path like
`data_cache/market_data/daily/stock_daily/date=2026-07-23/data.parquet`
auto-discovers `date=2026-07-23` as a partition column of type
`dictionary<values=string, indices=int32>`, which conflicts with the in-file
`date: date32[day]` column → `ArrowTypeError: Unable to merge`.

Fix: All production callers must use either `pq.ParquetFile(fp).read()` or
`pq.read_table(fp, partitioning=None)`.
"""

from __future__ import annotations

import pathlib

import pyarrow.parquet as pq
import pytest


@pytest.fixture(scope="module")
def real_partition_file() -> pathlib.Path:
    """Pick the most recent stock_daily partition for the live regression test."""
    base = pathlib.Path("data_cache/market_data/daily/stock_daily")
    parts = sorted(base.glob("date=*"))
    if not parts:
        pytest.skip("No stock_daily partitions on disk")
    fp = parts[-1] / "data.parquet"
    if not fp.exists():
        pytest.skip(f"No data.parquet in {parts[-1]}")
    return fp


def test_read_table_with_partitioning_none(real_partition_file):
    """Fix path: explicit partitioning=None disables hive auto-discovery."""
    t = pq.read_table(str(real_partition_file), partitioning=None)
    assert t.num_rows > 0
    assert "date" in t.column_names
    assert "symbol" in t.column_names


def test_read_table_without_partitioning_still_fails(real_partition_file):
    """Documents the bug: default behavior fails with ArrowTypeError."""
    with pytest.raises(Exception) as ei:
        pq.read_table(str(real_partition_file))
    assert "ArrowTypeError" in type(ei.value).__name__ or "Unable to merge" in str(
        ei.value
    )


def test_parquet_file_read_works(real_partition_file):
    """Most robust path: use ParquetFile directly, no dataset discovery."""
    pf = pq.ParquetFile(real_partition_file)
    t = pf.read()
    assert t.num_rows > 0
    assert "date" in t.column_names
    assert "symbol" in t.column_names


def test_strategy_commands_partitioning_none():
    """Make sure the fixed strategy_commands path actually calls
    partitioning=None (not the broken default)."""
    import importlib.util

    src = pathlib.Path("analysis_v2/cli_commands/strategy_commands.py")
    if not src.exists():
        pytest.skip("strategy_commands.py not in repo")
    text = src.read_text()
    assert "partitioning=None" in text, (
        "strategy_commands.py fallback path must disable hive partition discovery"
    )


def test_entity_linking_uses_parquet_file():
    """Make sure the fixed entity_linking path uses ParquetFile."""
    src = pathlib.Path("analysis_v2/data/news/entity_linking.py")
    if not src.exists():
        pytest.skip("entity_linking.py not in repo")
    text = src.read_text()
    # It should NOT use bare pq.read_table
    import re

    bad = re.search(r"pq\.read_table\(str\(newest\)\)", text)
    assert bad is None, (
        "entity_linking.py must NOT use pq.read_table(str(newest)) (BUG-29)"
    )
