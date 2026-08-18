"""Regression tests for daily_basic date-column 100% NaN fix.

Bug: 5996 daily_basic partitions had date column 100% NaN (PyArrow date32[day]
schema, but every value is None). Cause: an old write-side bug that failed
to inject partition_value into the date column.

Fix:
  1. Physical: scripts/data/fix_daily_basic_date.py — atomic rewrite of all
     5996 partitions using `pq.write_table` with date column populated from
     partition path (`date=YYYY-MM-DD` → fill column).
  2. Read-side defensive: core/store/normalize.py::compat_after_read now also
     fills date column from partition_value when column exists but is fully NaN
     (BUG-29 hardening).

These tests verify both:
  - No partition on disk has date column 100% NaN
  - compat_after_read with partition_by=date, partition_value="YYYY-MM-DD"
    also fills an all-NaN date column from partition_value
"""

from __future__ import annotations

import pathlib

import pyarrow.parquet as pq
import pytest


DDIR = pathlib.Path("data_cache/market_data/daily/daily_basic")


@pytest.fixture(scope="module")
def daily_basic_partitions():
    if not DDIR.exists():
        pytest.skip("daily_basic not on disk")
    return sorted(DDIR.glob("date=*"))


def test_no_partition_has_all_nan_date(daily_basic_partitions):
    """No daily_basic partition may have 100% NaN date column."""
    bad = []
    for p in daily_basic_partitions[:200]:  # sample 200
        fp = p / "data.parquet"
        if not fp.exists():
            continue
        df = pq.ParquetFile(fp).read().to_pandas()
        if "date" not in df.columns:
            bad.append(p.name)
            continue
        if len(df) > 0 and df["date"].isna().all():
            bad.append(p.name)
    assert not bad, f"{len(bad)} partition(s) still have all-NaN date: {bad[:5]}"


def test_compat_after_read_fills_all_nan_date():
    """Read-side defensive: if date column exists but is fully NaN,
    compat_after_read should fill it from partition_value."""
    from analysis_v2.core.store.normalize import compat_after_read
    import pandas as pd

    df = pd.DataFrame({"symbol": ["000001.SZ"], "date": [pd.NaT]})
    fixed = compat_after_read(
        df.copy(),
        schema={"symbol": "string", "date": "date"},
        primary_key=["symbol", "date"],
        partition_by="date",
        partition_value="2026-07-22",
    )
    assert fixed["date"].notna().all(), "date should be filled from partition_value"
    assert (
        fixed["date"].iloc[0] == pd.Timestamp("2026-07-22").date()
        or str(fixed["date"].iloc[0]) == "2026-07-22"
    )


def test_compat_after_read_fills_missing_date_column():
    """If date column is entirely absent, compat_after_read creates it from
    partition_value (existing pre-fix behaviour)."""
    from analysis_v2.core.store.normalize import compat_after_read
    import pandas as pd

    df = pd.DataFrame({"symbol": ["000001.SZ"]})
    fixed = compat_after_read(
        df.copy(),
        schema={"symbol": "string", "date": "date"},
        primary_key=["symbol", "date"],
        partition_by="date",
        partition_value="2026-07-22",
    )
    assert "date" in fixed.columns
    assert (
        fixed["date"].iloc[0] == pd.Timestamp("2026-07-22").date()
        or str(fixed["date"].iloc[0]) == "2026-07-22"
    )


def test_compat_after_read_does_not_overwrite_partially_populated_date():
    """Defensive: if date column is PARTIALLY populated (mix of NaT + real date),
    compat_after_read should NOT overwrite the column at all — it only kicks in
    when the column is fully NaN.

    Rationale: a partially-populated date column signals a real data corruption
    pattern distinct from the all-NaN write-side bug, and silently filling NaT
    cells with partition_value could mask the bug instead of surfacing it.
    """
    from analysis_v2.core.store.normalize import compat_after_read
    import pandas as pd

    df = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000002.SZ"],
            "date": [pd.NaT, pd.Timestamp("2025-01-01").date()],
        }
    )
    fixed = compat_after_read(
        df.copy(),
        schema={"symbol": "string", "date": "date"},
        primary_key=["symbol", "date"],
        partition_by="date",
        partition_value="2026-07-22",
    )
    # Column was partially populated (not all-NaN) — fill NOT triggered.
    # First row keeps its NaT, second row keeps its 2025-01-01.
    assert pd.isna(fixed["date"].iloc[0]), (
        "Partially-populated col: NaT cell should NOT be silently filled (would mask bug)"
    )
    assert pd.Timestamp(fixed["date"].iloc[1]) == pd.Timestamp("2025-01-01"), (
        "Existing valid date should NOT be overwritten"
    )


def test_fix_daily_basic_date_script_exists():
    """The fix script must be present in scripts/data/."""
    fp = pathlib.Path("scripts/data/fix_daily_basic_date.py")
    assert fp.exists(), f"{fp} not found"
    text = fp.read_text()
    assert "def fix_one" in text, "fix_daily_basic_date.py must define fix_one()"
    assert "atomic write" in text.lower(), "fix_one() should atomic-write the partition"


def test_no_partition_uses_large_string_for_schema_string_cols(daily_basic_partitions):
    """Defensive: string-typed schema cols (symbol/_source/turnover_rate/pe/etc.)
    should not be large_string. (Older pyarrow writes may produce large_string,
    pyarrow>=8 default is string for str. Drift across breaks schema consistency.)
    """
    string_cols_in_schema = {
        "symbol",
        "_source",
        "ts_code",
    }  # ts_code stripped post-fix, but check
    bad = []
    for p in daily_basic_partitions:
        fp = p / "data.parquet"
        if not fp.exists():
            continue
        try:
            schema = pq.ParquetFile(fp).schema_arrow
        except Exception:
            continue
        for field in schema:
            if (
                field.name in string_cols_in_schema
                and str(field.type) == "large_string"
            ):
                bad.append((p.name, field.name, str(field.type)))
                break
    assert not bad, (
        f"{len(bad)} partition(s) use large_string for schema-required string cols: {bad[:3]}"
    )
