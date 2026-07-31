"""Regression tests for stock_monthly dedup fix.

Bug: 76/87 partitions had been written with each (symbol, date) pair duplicated —
every row appeared twice. Cause: an old sync path wrote each row twice (once via
auto-handler path, once via explicit handler). 68828 duplicate rows removed.

Fix:
  1. scripts/data/fix_stock_monthly_dups.py — atomic rewrite dropping duplicate
     PK pairs (keep="last" preserves any re-updated values).
  2. Verified post-fix: 87 partitions, all sigs uniform (string + date32[day]).

These tests guard against regression in both dedup and schema drift.
"""
from __future__ import annotations

import pathlib

import pyarrow.parquet as pq
import pytest


DDIR = pathlib.Path("data_cache/market_data/daily/stock_monthly")
PK = ["symbol", "date"]


@pytest.fixture(scope="module")
def stock_monthly_partitions():
    if not DDIR.exists():
        pytest.skip("stock_monthly not on disk")
    return sorted(DDIR.glob("date=*"))


def test_no_partition_has_duplicate_pk(stock_monthly_partitions):
    """No partition may have duplicate (symbol, date) pairs."""
    bad = []
    for p in stock_monthly_partitions:
        fp = p / "data.parquet"
        if not fp.exists():
            continue
        try:
            df = pq.ParquetFile(fp).read().to_pandas()
        except Exception:  # noqa: S112 - tolerate corrupt/missing partitions
            continue
        if df.empty:
            continue
        missing_pk = [c for c in PK if c not in df.columns]
        if missing_pk:
            bad.append((p.name, f"missing PK cols: {missing_pk}"))
            continue
        n_dups = df.duplicated(subset=PK).sum()
        if n_dups > 0:
            bad.append((p.name, int(n_dups)))
    assert not bad, f"{len(bad)} partition(s) with duplicate PK pairs: {bad[:3]}"


def test_all_partitions_use_uniform_schema(stock_monthly_partitions):
    """All partitions must use string (not large_string) for symbol/_source/adjust
    and date32[day] for date — the schema-registered physical types."""
    bad = []
    expected_string_cols = {"symbol", "_source", "adjust"}
    for p in stock_monthly_partitions:
        fp = p / "data.parquet"
        if not fp.exists():
            continue
        try:
            schema = pq.ParquetFile(fp).schema_arrow
        except Exception:  # noqa: S112
            continue
        for field in schema:
            if field.name in expected_string_cols and str(field.type) == "large_string":
                bad.append((p.name, field.name, "large_string"))
                break
            if field.name == "date" and str(field.type) != "date32[day]":
                bad.append((p.name, "date", str(field.type)))
                break
    assert not bad, f"{len(bad)} partition(s) with schema drift: {bad[:3]}"


def test_fix_stock_monthly_dups_script_exists():
    """The fix script must be present in scripts/data/."""
    fp = pathlib.Path("scripts/data/fix_stock_monthly_dups.py")
    assert fp.exists(), f"{fp} not found"
    text = fp.read_text()
    assert "def fix_one" in text
    assert "drop_duplicates" in text
    # Must use explicit pa.schema with string types (not default large_string)
    assert "pa.string()" in text
    assert "pa.date32()" in text
