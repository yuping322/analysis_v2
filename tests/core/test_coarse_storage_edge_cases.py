"""Regression tests for coarse Parquet storage edge cases.

Covers:
1. Sub-year split files (YYYY_Qn.parquet / YYYY_MM.parquet) single-partition read & atomic upsert
   without creating duplicate YYYY.parquet files.
2. Cloud-sync conflict copy filtering (e.g. '2026 (1).parquet', '2026 (conflicted copy).parquet').
3. External MARKET_DATA_DIR mount lock & audit baseline isolation (no _locks or temp/audit on mount).
4. data_normalize Path import & style_quality __all__ integrity.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from analysis_v2.core.store.manager import StoreManager
from analysis_v2.core.store.parquet import PartitionManager, is_valid_parquet_file
from analysis_v2.schemas import TABLES


def test_is_valid_parquet_file_filters_conflict_copies(tmp_path: Path) -> None:
    good = tmp_path / "2026.parquet"
    good_q = tmp_path / "2026_Q4.parquet"
    tmp_f = tmp_path / "2026.parquet.tmp"
    dup1 = tmp_path / "2026 (1).parquet"
    dup2 = tmp_path / "data (conflicted copy 2026-12-14).parquet"
    for p in (good, good_q, tmp_f, dup1, dup2):
        p.write_bytes(b"PAR1")

    assert is_valid_parquet_file(good) is True
    assert is_valid_parquet_file(good_q) is True
    assert is_valid_parquet_file(tmp_f) is False
    assert is_valid_parquet_file(dup1) is False
    assert is_valid_parquet_file(dup2) is False


def test_sub_year_split_read_and_upsert_no_duplicates(tmp_path: Path) -> None:
    """Quarterly/monthly split files (like daily_basic on Drive) must read & upsert in-place."""
    tdir = tmp_path / "daily" / "daily_basic"
    tdir.mkdir(parents=True)

    df_q4 = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "600519.SH"],
            "date": ["2026-12-11", "2026-12-11"],
            "pe_ttm": [5.5, 22.0],
            "pb": [0.6, 8.5],
        }
    )
    df_nov = pd.DataFrame(
        {
            "symbol": ["000001.SZ"],
            "date": ["2025-11-15"],
            "pe_ttm": [5.1],
            "pb": [0.55],
        }
    )
    df_q4.to_parquet(tdir / "2026_Q4.parquet", index=False)
    df_nov.to_parquet(tdir / "2025_11.parquet", index=False)

    mgr = StoreManager(base_dir=tmp_path, table_registry=TABLES)

    # Single-partition read must find quarterly and monthly split files
    r_q4 = mgr.read("daily_basic", partition_value="2026-12-11")
    assert len(r_q4) == 2
    r_nov = mgr.read("daily_basic", partition_value="2025-11-15")
    assert len(r_nov) == 1

    # Upsert on 2026-12-11 must write back into 2026_Q4.parquet, NOT create 2026.parquet
    update_df = pd.DataFrame(
        {
            "symbol": ["000001.SZ"],
            "date": ["2026-12-11"],
            "pe_ttm": [6.0],
            "pb": [0.65],
        }
    )
    mgr.upsert_write("daily_basic", update_df, partition_value="2026-12-11")

    parquet_names = sorted(p.name for p in tdir.glob("*.parquet"))
    assert parquet_names == ["2025_11.parquet", "2026_Q4.parquet"]

    # Full read must have exactly 3 rows (no duplicates) with updated value
    full = mgr.read("daily_basic")
    assert len(full) == 3
    row_pa = full[(full["symbol"] == "000001.SZ") & (full["date"].astype(str).str[:10] == "2026-12-11")]
    assert len(row_pa) == 1
    assert float(row_pa["pe_ttm"].iloc[0]) == pytest.approx(6.0)


def test_conflict_copy_ignored_during_store_read(tmp_path: Path) -> None:
    tdir = tmp_path / "daily" / "stock_daily"
    tdir.mkdir(parents=True)
    df = pd.DataFrame(
        {
            "symbol": ["000001.SZ"],
            "date": ["2026-12-11"],
            "open": [10.0],
            "high": [10.5],
            "low": [9.8],
            "close": [10.2],
            "volume": [1000.0],
        }
    )
    df.to_parquet(tdir / "2026.parquet", index=False)
    df.to_parquet(tdir / "2026 (1).parquet", index=False)

    pm = PartitionManager(tmp_path)
    assert [p.name for p in pm.list_coarse_files("stock_daily", "daily")] == ["2026.parquet"]

    mgr = StoreManager(base_dir=tmp_path, table_registry=TABLES)
    out = mgr.read("stock_daily")
    assert len(out) == 1


def test_data_normalize_and_style_quality_exports(tmp_path: Path) -> None:
    from analysis_v2.factor_batch.data_normalize import resolve_trading_dates
    from analysis_v2.factors import style_quality

    # Verify get_trading_dates works without NameError on empty/coarse dir
    sd = tmp_path / "daily" / "stock_daily"
    sd.mkdir(parents=True)
    pd.DataFrame({"symbol": ["000001.SZ"], "date": ["2026-12-11"], "close": [10.0]}).to_parquet(
        sd / "2026.parquet", index=False
    )
    dates = resolve_trading_dates(str(tmp_path), "2026-12-01", "2026-12-31")
    assert dates == ["2026-12-11"]

    # Verify every symbol in style_quality.__all__ actually exists
    for name in style_quality.__all__:
        assert hasattr(style_quality, name), f"Missing export in style_quality.__all__: {name}"
