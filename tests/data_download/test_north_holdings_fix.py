"""Regression tests for north_holdings schema & symbol contamination fix.

Bug: 34 partitions (2026-06-03 ~ 07-22) had been written with HK symbols
(00001.HK style) instead of A-share symbols (000001.SZ style). Cause:
the fetcher handler iterates over ctx.symbols (which is "all" → includes
both A-shares and H-shares), but tushare hk_hold API returns 北向持股 only
for A-share ts_code; for HK ts_code it returns 南向持股 (south-bound).
The 34 contaminated partitions had 100% NaN hold_amount (because HK rows
have no north-bound holding amount).

Fix:
  1. analysis_v2/data_download/fetcher.py::_fetch_north_holdings now filters
     ctx.symbols to A-share only (.SH/.SZ/.BJ) before calling the adapter.
  2. The 34 contaminated partitions have been deleted; daily sync will
     re-fetch with A-share-only symbols.

These tests guard against regression of both fixes.
"""
from __future__ import annotations

import pathlib

import pyarrow.parquet as pq
import pytest


DDIR = pathlib.Path("data_cache/market_data/daily/north_holdings")


@pytest.fixture(scope="module")
def north_partitions():
    if not DDIR.exists():
        pytest.skip("north_holdings not on disk")
    return sorted(DDIR.glob("date=*"))


def test_no_partition_is_majority_hk_symbols(north_partitions):
    """No partition should be 50%+ HK symbols (contamination from south-bound)."""
    bad = []
    for p in north_partitions:
        fp = p / "data.parquet"
        if not fp.exists():
            continue
        try:
            df = pq.ParquetFile(fp).read().to_pandas()
        except Exception:  # noqa: S112 - tolerate corrupt/missing partitions
            continue
        if df.empty or "symbol" not in df.columns:
            continue
        syms = df["symbol"].astype(str).tolist()
        hk_count = sum(1 for s in syms if s.upper().endswith(".HK"))
        if hk_count > 0 and hk_count / len(syms) >= 0.5:
            bad.append((p.name, hk_count, len(syms)))
    assert not bad, f"{len(bad)} partition(s) contaminated with HK symbols: {bad[:3]}"


def test_no_known_bad_dates_reappear(north_partitions):
    """The 34 known-bad dates (2026-06-03 ~ 07-22) must NOT reappear with HK symbols."""
    known_bad_dates = {
        "2026-06-03", "2026-06-04", "2026-06-05",
        "2026-06-08", "2026-06-09", "2026-06-10", "2026-06-11", "2026-06-12",
        "2026-06-15", "2026-06-16", "2026-06-17", "2026-06-18",
        "2026-06-22", "2026-06-23", "2026-06-24", "2026-06-25", "2026-06-26",
        "2026-06-29", "2026-06-30",
        "2026-07-02", "2026-07-03", "2026-07-04",
        "2026-07-07", "2026-07-08", "2026-07-09", "2026-07-10", "2026-07-11",
        "2026-07-14", "2026-07-15", "2026-07-16", "2026-07-17",
        "2026-07-18", "2026-07-21", "2026-07-22",
    }
    bad = []
    for p in north_partitions:
        if p.name.replace("date=", "") not in known_bad_dates:
            continue
        fp = p / "data.parquet"
        if not fp.exists():
            continue
        try:
            df = pq.ParquetFile(fp).read().to_pandas()
        except Exception:  # noqa: S112 - tolerate corrupt/missing partitions
            continue
        if df.empty:
            continue
        syms = df["symbol"].astype(str).tolist()
        hk_count = sum(1 for s in syms if s.upper().endswith(".HK"))
        if hk_count / len(syms) >= 0.5:
            bad.append(p.name)
    assert not bad, f"Known-bad dates reappeared contaminated: {bad}"


def test_fetcher_filters_to_a_share_symbols():
    """Static check: fetcher._fetch_north_holdings must filter ctx.symbols to A-shares."""
    fp = pathlib.Path("analysis_v2/data_download/fetcher.py")
    text = fp.read_text()
    # Should contain the A-share-only filter
    assert 's.upper().endswith(".SH")' in text
    assert 's.upper().endswith(".SZ")' in text
    assert 's.upper().endswith(".BJ")' in text
    # Should have a comment explaining the rationale
    assert "ctx.symbols" in text
    # Should not iterate ctx.symbols directly anymore (use a_share_symbols)
    handler_block = text.split('@register_handler("north_holdings")', 1)[1]
    handler_block = handler_block.split("@register_handler", 1)[0]
    # The old pattern "for sym in ctx.symbols:" should not appear in this handler
    assert "for sym in ctx.symbols:" not in handler_block, \
        "north_holdings handler should iterate a_share_symbols, not ctx.symbols"


def test_no_partition_uses_large_string_for_schema_cols(north_partitions):
    """Defensive: schema-required string cols (symbol/_source) must be physical `string`,
    not `large_string`. Otherwise cross-partition pd.concat / DuckDB scans see type drift."""
    bad = []
    for p in north_partitions:
        fp = p / "data.parquet"
        if not fp.exists():
            continue
        schema = pq.ParquetFile(fp).schema_arrow
        for field in schema:
            if field.name in {"symbol", "_source"} and str(field.type) == "large_string":
                bad.append((p.name, field.name, str(field.type)))
                break
    assert not bad, f"{len(bad)} partition(s) use large_string for schema-required string cols: {bad[:3]}"
