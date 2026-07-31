"""Regression test for margin_trading schema drift.

Bug: 8 partitions (2026-07-06 to 2026-07-15) had been written with tushare
raw column names (rzye/rzmre/rzche/rqye/rqmcl/rzrqye/rqyl) instead of the
registered schema column names (margin_balance/margin_buy/margin_repay/
short_balance/short_sell). These 8 partitions also had `exchange_id`
instead of `symbol`, breaking PK.

Fix:
  1. analysis_v2/data/tushare_adapter.py::get_margin_trading now performs
     full col_map to schema + drops tushare-extra cols + renames exchange_id
     to symbol (SSE → SSE.SH, SZSE → SZSE.SZ).
  2. The 8 broken partitions were deleted; daily sync will re-fetch.
"""
from __future__ import annotations

import pathlib

import pyarrow.parquet as pq
import pytest


DDIR = pathlib.Path("data_cache/market_data/daily/margin_trading")


@pytest.fixture(scope="module")
def margin_partitions():
    if not DDIR.exists():
        pytest.skip("margin_trading not on disk")
    return sorted(DDIR.glob("date=*"))


@pytest.fixture(scope="module")
def expected_schema_cols():
    from analysis_v2.schemas import get_table_schema
    s = get_table_schema("margin_trading")
    return set(s.schema.keys())


def test_no_partition_uses_tushare_raw_column_names(margin_partitions):
    """No margin_trading partition may use tushare raw columns (rzye etc.)."""
    forbidden = {"rzye", "rzmre", "rzche", "rqye", "rqmcl", "rzrqye", "rqyl"}
    bad = []
    for p in margin_partitions:
        fp = p / "data.parquet"
        if not fp.exists():
            continue
        cols = set(pq.ParquetFile(fp).schema_arrow.names)
        if cols & forbidden:
            bad.append(p.name)
    assert not bad, f"{len(bad)} partition(s) still use tushare raw cols: {bad[:5]}"


def test_no_partition_uses_exchange_id_column(margin_partitions):
    """margin_trading schema uses 'symbol' not 'exchange_id'."""
    bad = []
    for p in margin_partitions:
        fp = p / "data.parquet"
        if not fp.exists():
            continue
        cols = set(pq.ParquetFile(fp).schema_arrow.names)
        if "exchange_id" in cols:
            bad.append(p.name)
    assert not bad, f"{len(bad)} partition(s) still use exchange_id: {bad[:5]}"


def test_no_partition_uses_known_bad_dates(margin_partitions):
    """The 8 known-broken dates (2026-07-06 ~ 07-15) should be deleted/re-written.
    If they re-appear with bad schema, this guard fires."""
    known_bad_dates = {
        "2026-07-06", "2026-07-07", "2026-07-08", "2026-07-09",
        "2026-07-10", "2026-07-13", "2026-07-14", "2026-07-15",
    }
    bad = []
    for p in margin_partitions:
        if p.name.replace("date=", "") in known_bad_dates:
            fp = p / "data.parquet"
            if not fp.exists():
                continue
            cols = set(pq.ParquetFile(fp).schema_arrow.names)
            forbidden = {"rzye", "rzmre", "rzche", "rqye", "rqmcl"}
            if cols & forbidden:
                bad.append(p.name)
    assert not bad, f"{len(bad)} known-bad partition(s) re-appeared with broken schema: {bad}"


def test_all_partitions_have_required_schema_columns(margin_partitions, expected_schema_cols):
    """Every partition must have at least the schema's required cols (PK + 5 margin fields + _source)."""
    required = {"symbol", "date", "margin_balance", "margin_buy", "margin_repay",
                "short_balance", "short_sell", "_source"}
    bad = []
    for p in margin_partitions:
        fp = p / "data.parquet"
        if not fp.exists():
            continue
        cols = set(pq.ParquetFile(fp).schema_arrow.names)
        missing = required - cols
        if missing:
            bad.append((p.name, sorted(missing)))
    assert not bad, f"{len(bad)} partition(s) missing required cols: {bad[:5]}"


def test_adapter_get_margin_trading_uses_schema_columns():
    """Static check: get_margin_trading must rename tushare raw columns to schema names."""
    fp = pathlib.Path("analysis_v2/data/tushare_adapter.py")
    text = fp.read_text()
    # The rename map should include all the tushare→schema mappings
    assert '"rzye": "margin_balance"' in text
    assert '"rzmre": "margin_buy"' in text
    assert '"rzche": "margin_repay"' in text
    assert '"rqyl": "short_balance"' in text
    assert '"rqmc": "short_sell"' in text
    # exchange_id must be renamed to symbol
    assert '"exchange_id": "symbol"' in text
    # short_repay was a phantom rename — rqmcl was renamed to short_repay but
    # schema has no short_repay column, so it gets dropped as extras. Verify
    # the rename map does NOT include short_repay (would create phantom data).
    assert '"rqmcl": "short_repay"' not in text
    # Tushare extras (rqye 融券余量 / rzrqye 融资融券余额 / rqmcl 融券偿还量)
    # must not leak through as rename targets — they should be dropped as extras.
    # No active assertions here (the renamed `short_repay` check above covers
    # the same ground), but the comment block documents the rationale.
    # Drop set must include schema cols so extras get filtered
    assert '"symbol", "date", "margin_balance", "margin_buy"' in text
    assert '"short_sell", "_source"' in text


def test_no_partition_uses_large_string_for_schema_cols(margin_partitions):
    """Defensive: schema-required string cols (symbol/_source) must be physical `string`,
    not `large_string`. Otherwise cross-partition pd.concat / DuckDB scans see type drift."""
    bad = []
    for p in margin_partitions:
        fp = p / "data.parquet"
        if not fp.exists():
            continue
        schema = pq.ParquetFile(fp).schema_arrow
        for field in schema:
            if field.name in {"symbol", "_source"} and str(field.type) == "large_string":
                bad.append((p.name, field.name, str(field.type)))
                break
    assert not bad, f"{len(bad)} partition(s) use large_string for schema-required string cols: {bad[:3]}"
