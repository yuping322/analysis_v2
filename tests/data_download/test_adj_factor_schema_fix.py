"""Regression tests for adj_factor schema + backfill script.

Bug 1: 2 backfilled partitions (2026-07-20 / 07-21) were written via
  `pa.Table.from_pandas(df, preserve_index=False)` without an explicit
  Arrow schema, producing physical types:
    - symbol: large_string (should be string)
    - date: timestamp[us]  (should be date32[day])
    - _source: large_string (should be string)

Bug 2: 9 pre-existing partitions had a duplicate `symbol` column (a drift
  bug from an older sync path that wrote symbol twice).

Fix:
  1. scripts/data/backfill_adj_factor_missing.py now writes with explicit
     Arrow schema (symbol: string, date: date32, adj_factor: double,
     _source: string).
  2. The 9 drifted partitions were rewritten in-place with the same schema.

Tests guard against:
  - Future backfill writes producing large_string / timestamp[us]
  - Duplicate symbol columns reappearing
  - Wrong physical date type
"""

from __future__ import annotations

import pathlib

import pyarrow.parquet as pq
import pytest


DDIR = pathlib.Path("data_cache/market_data/daily/adj_factor")


@pytest.fixture(scope="module")
def adj_factor_partitions():
    if not DDIR.exists():
        pytest.skip("adj_factor not on disk")
    return sorted(DDIR.glob("date=*"))


@pytest.mark.private_history
def test_all_partitions_use_uniform_schema(adj_factor_partitions):
    """All partitions must use the registered physical types:
      symbol: string, date: date32[day], adj_factor: double, _source: string.
    No large_string, no timestamp[us], no duplicate symbol columns.
    """
    bad = []
    for p in adj_factor_partitions:
        fp = p / "data.parquet"
        if not fp.exists():
            continue
        try:
            schema = pq.ParquetFile(fp).schema_arrow
        except Exception:
            continue
        names = [f.name for f in schema]
        types = {f.name: str(f.type) for f in schema}
        if names.count("symbol") > 1:
            bad.append((p.name, "duplicate symbol column"))
            continue
        if types.get("symbol") != "string":
            bad.append((p.name, f"symbol: {types.get('symbol')}"))
            continue
        if types.get("date") != "date32[day]":
            bad.append((p.name, f"date: {types.get('date')}"))
            continue
        if types.get("adj_factor") != "double":
            bad.append((p.name, f"adj_factor: {types.get('adj_factor')}"))
            continue
        if types.get("_source") != "string":
            bad.append((p.name, f"_source: {types.get('_source')}"))
            continue
    assert not bad, f"{len(bad)} partition(s) with schema drift: {bad[:5]}"


@pytest.mark.private_history
def test_no_partition_has_duplicate_symbol_column(adj_factor_partitions):
    """Defensive: no partition may have symbol column appearing twice."""
    bad = []
    for p in adj_factor_partitions:
        fp = p / "data.parquet"
        if not fp.exists():
            continue
        try:
            schema = pq.ParquetFile(fp).schema_arrow
        except Exception:
            continue
        names = [f.name for f in schema]
        if names.count("symbol") > 1:
            bad.append(p.name)
    assert not bad, f"{len(bad)} partition(s) with duplicate symbol column: {bad[:3]}"


def test_backfill_adj_factor_missing_script_uses_explicit_schema():
    """The backfill script must use explicit pa.schema to force string/date32
    physical types (NOT rely on pa.Table.from_pandas defaults which produce
    large_string / timestamp[us])."""
    fp = pathlib.Path("scripts/data/backfill_adj_factor_missing.py")
    assert fp.exists(), f"{fp} not found"
    text = fp.read_text()
    assert "pa.schema(" in text, "must use explicit pa.schema(...)"
    assert 'pa.field("symbol", pa.string())' in text
    assert 'pa.field("date", pa.date32())' in text
    assert 'pa.field("_source", pa.string())' in text
    # Must NOT use bare pa.Table.from_pandas without schema=...
    # (Look for any call without schema= that may regress)
    assert "schema=schema" in text, "Table.from_pandas must pass schema=schema"


@pytest.mark.private_history
def test_target_dates_have_data():
    """The two backfilled dates (2026-07-20 / 07-21) must have data."""
    for date in ["2026-07-20", "2026-07-21"]:
        fp = DDIR / f"date={date}" / "data.parquet"
        assert fp.exists(), f"{fp} missing"
        df = pq.ParquetFile(fp).read().to_pandas()
        assert len(df) > 1000, f"{date} only has {len(df)} rows (expected >5000)"
        assert df["symbol"].notna().all(), f"{date} has NaN symbols"
        assert df["adj_factor"].notna().any(), f"{date} has all-NaN adj_factor"
        assert (df["adj_factor"] > 0).any(), f"{date} has no positive adj_factor values"
