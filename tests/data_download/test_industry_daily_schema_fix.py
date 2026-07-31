"""Regression test for industry_daily schema drift fix.

Bug: 12 partitions (2026-07-02 ~ 2026-07-17) had tushare raw column names
(ts_code/name/pct_change/vol) instead of the registered schema names
(industry_code/industry_name/change_pct/volume). Cause: the adapter only
renamed `trade_date → date` and missed the other 4 schema-required columns.

Fix:
  1. analysis_v2/data/tushare_adapter.py::get_industry_daily now performs
     full col_map (ts_code/name/pct_change/vol → schema names) + drops
     tushare-extra columns (pe/pb/float_mv/total_mv/change/symbol).
  2. The 12 broken partitions were physically re-written by
     scripts/data/fix_industry_daily_schema.py with the same col_map.
"""
from __future__ import annotations

import pathlib

import pyarrow.parquet as pq
import pytest


DDIR = pathlib.Path("data_cache/market_data/daily/industry_daily")


@pytest.fixture(scope="module")
def industry_partitions():
    if not DDIR.exists():
        pytest.skip("industry_daily not on disk")
    return sorted(DDIR.glob("date=*"))


def test_no_partition_uses_tushare_raw_columns(industry_partitions):
    forbidden = {"ts_code", "pct_change", "vol"}
    bad = []
    for p in industry_partitions:
        fp = p / "data.parquet"
        if not fp.exists():
            continue
        cols = set(pq.ParquetFile(fp).schema_arrow.names)
        if cols & forbidden:
            bad.append(p.name)
    assert not bad, f"{len(bad)} partition(s) still use tushare raw cols: {bad[:5]}"


def test_known_broken_dates_are_fixed(industry_partitions):
    """The 12 partitions known to have been broken must NOT use tushare raw cols."""
    known_bad_dates = {
        "2026-07-02", "2026-07-03", "2026-07-06", "2026-07-07",
        "2026-07-08", "2026-07-09", "2026-07-10", "2026-07-13",
        "2026-07-14", "2026-07-15", "2026-07-16", "2026-07-17",
    }
    bad = []
    for p in industry_partitions:
        if p.name.replace("date=", "") not in known_bad_dates:
            continue
        fp = p / "data.parquet"
        if not fp.exists():
            continue
        cols = set(pq.ParquetFile(fp).schema_arrow.names)
        if "ts_code" in cols or "pct_change" in cols:
            bad.append(p.name)
    assert not bad, f"Known-bad dates re-appeared with tushare raw cols: {bad}"


def test_adapter_get_industry_daily_uses_full_col_map():
    fp = pathlib.Path("analysis_v2/data/tushare_adapter.py")
    text = fp.read_text()
    assert '"ts_code": "industry_code"' in text
    assert '"pct_change": "change_pct"' in text
    assert '"vol": "volume"' in text


def test_fix_script_exists():
    fp = pathlib.Path("scripts/data/fix_industry_daily_schema.py")
    assert fp.exists()
    text = fp.read_text()
    assert "def fix_one" in text
    assert '"ts_code": "industry_code"' in text
    assert '"pct_change": "change_pct"' in text


def test_string_columns_use_string_not_large_string(industry_partitions):
    """Defensive: string-typed schema columns (industry_code/industry_name/_source)
    must be physical `string`, not `large_string`. Otherwise schema-consistency
    check passes today but downstream code that builds Hive partitions or DuckDB
    will see type drift when re-fetched."""
    bad = []
    string_cols = {"industry_code", "industry_name", "_source"}
    for p in industry_partitions:
        fp = p / "data.parquet"
        if not fp.exists():
            continue
        try:
            schema = pq.ParquetFile(fp).schema_arrow
        except Exception:  # noqa: S112 - tolerate corrupt/missing partitions
            continue
        for field in schema:
            if field.name in string_cols and str(field.type) == "large_string":
                bad.append((p.name, field.name, str(field.type)))
                break
    assert not bad, f"{len(bad)} partition(s) use large_string for schema-required string cols: {bad[:3]}"
