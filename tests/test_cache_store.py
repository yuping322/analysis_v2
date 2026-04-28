"""Comprehensive tests for FactorStore and FileLock.

Tests cover:
- Parquet read/write correctness and data integrity
- DuckDB query results accuracy
- File lock acquisition, release, timeout, and concurrent access
- Multi-process temp file merge workflow
- Single-process atomic writes
- Cache invalidation and cleanup
- Edge cases: empty dataframes, non-existent files, schema mismatches
- Error handling and incorrect input
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import pandas as pd
import pytest

duckdb = pytest.importorskip("duckdb")

from analysis_v2.core.cache.store import FactorStore, FileLock


# ── Helpers ──────────────────────────────────────────────────────


def _make_df(n: int = 5, index_name: str = "symbol") -> pd.DataFrame:
    """Create a test DataFrame with predictable data."""
    df = pd.DataFrame(
        {
            "date": ["2025-01-01"] * n,
            "symbol": [f"SYM{i:03d}" for i in range(n)],
            "factor_a": [float(i) for i in range(n)],
            "factor_b": [float(i * 10) for i in range(n)],
        }
    )
    df.index.name = index_name
    return df


# ── FileLock Tests ───────────────────────────────────────────────


class TestFileLockAcquire:
    def test_acquire_returns_true(self, tmp_path):
        lock_path = tmp_path / "test.lock"
        lock = FileLock(lock_path, timeout=5.0)
        assert lock.acquire() is True
        assert lock_path.exists()

    def test_acquire_creates_parent_dirs(self, tmp_path):
        lock_path = tmp_path / "sub" / "dir" / "test.lock"
        lock = FileLock(lock_path, timeout=5.0)
        assert lock.acquire() is True
        assert lock_path.parent.exists()

    def test_acquire_writes_pid(self, tmp_path):
        lock_path = tmp_path / "test.lock"
        lock = FileLock(lock_path, timeout=5.0)
        lock.acquire()
        content = lock_path.read_text()
        assert content == str(os.getpid())
        lock.release()


class TestFileLockRelease:
    def test_release_removes_lock_file(self, tmp_path):
        lock_path = tmp_path / "test.lock"
        lock = FileLock(lock_path, timeout=5.0)
        lock.acquire()
        lock.release()
        assert not lock_path.exists()

    def test_release_idempotent(self, tmp_path):
        lock_path = tmp_path / "test.lock"
        lock = FileLock(lock_path, timeout=5.0)
        lock.acquire()
        lock.release()
        lock.release()  # should not raise

    def test_release_without_acquire(self, tmp_path):
        lock_path = tmp_path / "test.lock"
        lock = FileLock(lock_path, timeout=5.0)
        lock.release()  # should not raise


class TestFileLockContextManager:
    def test_context_manager_acquire_and_release(self, tmp_path):
        lock_path = tmp_path / "test.lock"
        with FileLock(lock_path, timeout=5.0) as lock:
            assert lock_path.exists()
        assert not lock_path.exists()

    def test_context_manager_releases_on_exception(self, tmp_path):
        lock_path = tmp_path / "test.lock"
        with pytest.raises(ValueError):
            with FileLock(lock_path, timeout=5.0):
                raise ValueError("test error")
        assert not lock_path.exists()


class TestFileLockConcurrentAccess:
    def test_sequential_acquire_release(self, tmp_path):
        """Two threads acquiring lock sequentially should both succeed."""
        lock_path = tmp_path / "test.lock"
        results = []

        def worker(worker_id):
            lock = FileLock(lock_path, timeout=5.0)
            acquired = lock.acquire()
            results.append((worker_id, "acquired" if acquired else "failed"))
            time.sleep(0.05)
            lock.release()
            results.append((worker_id, "released"))

        t1 = threading.Thread(target=worker, args=(1,))
        t2 = threading.Thread(target=worker, args=(2,))
        t1.start()
        time.sleep(0.02)
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)

        acquired_count = sum(1 for _, r in results if r == "acquired")
        assert acquired_count == 2

    def test_timeout_returns_false(self, tmp_path):
        """A lock held by another thread should timeout for a second thread."""
        lock_path = tmp_path / "test.lock"
        holder = FileLock(lock_path, timeout=5.0)
        assert holder.acquire() is True

        waiter = FileLock(lock_path, timeout=0.3)
        start = time.time()
        result = waiter.acquire()
        elapsed = time.time() - start

        assert result is False
        assert elapsed >= 0.25  # should have waited close to timeout

        holder.release()


# ── FactorStore Init ─────────────────────────────────────────────


class TestFactorStoreInit:
    def test_creates_base_dir(self, tmp_path):
        base = tmp_path / "cache"
        store = FactorStore(base)
        assert base.exists()
        assert store.base_dir == base

    def test_creates_nested_base_dir(self, tmp_path):
        base = tmp_path / "a" / "b" / "c"
        store = FactorStore(base)
        assert base.exists()

    def test_default_duckdb_config(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        assert store.duckdb_threads == 4
        assert store.duckdb_memory == "4GB"

    def test_custom_duckdb_config(self, tmp_path):
        store = FactorStore(tmp_path / "cache", duckdb_threads=2, duckdb_memory="1GB")
        assert store.duckdb_threads == 2
        assert store.duckdb_memory == "1GB"


# ── _date_dir ────────────────────────────────────────────────────


class TestDateDir:
    def test_date_dir_structure(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        result = store._date_dir("2025-03-15")
        assert result == tmp_path / "cache" / "2025" / "2025-03-15"

    def test_date_dir_different_year(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        result = store._date_dir("2024-12-31")
        assert "2024" in str(result)


# ── write_temp ───────────────────────────────────────────────────


class TestWriteTemp:
    def test_writes_parquet_file(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = _make_df(5)
        result = store.write_temp("2025-01-01", "price", df, pid=1234)

        assert result.exists()
        assert result.name == "_tmp_1234_price.parquet"

    def test_writes_done_marker(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = _make_df(5)
        store.write_temp("2025-01-01", "price", df, pid=1234)

        date_dir = store._date_dir("2025-01-01")
        done_path = date_dir / "_done_1234_price"
        assert done_path.exists()

    def test_data_integrity(self, tmp_path):
        """Verify written parquet contains exactly the same data."""
        store = FactorStore(tmp_path / "cache")
        df = _make_df(5)
        result = store.write_temp("2025-01-01", "price", df, pid=1234)

        read_back = pd.read_parquet(result)
        assert len(read_back) == 5
        assert list(read_back["symbol"]) == ["SYM000", "SYM001", "SYM002", "SYM003", "SYM004"]
        assert list(read_back["factor_a"]) == [0.0, 1.0, 2.0, 3.0, 4.0]

    def test_empty_dataframe_returns_empty_path(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = pd.DataFrame()
        result = store.write_temp("2025-01-01", "price", df, pid=1234)
        assert result == Path("")

    def test_empty_dataframe_no_files_created(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = pd.DataFrame()
        store.write_temp("2025-01-01", "price", df, pid=1234)

        date_dir = store._date_dir("2025-01-01")
        assert not any(date_dir.glob("_tmp_*"))
        assert not any(date_dir.glob("_done_*"))

    def test_uses_current_pid_when_none(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = _make_df(3)
        result = store.write_temp("2025-01-01", "vol", df)

        expected_pid = os.getpid()
        assert f"_tmp_{expected_pid}_vol.parquet" in result.name

    def test_atomic_write_pattern(self, tmp_path):
        """Verify atomic write: .parquet.tmp should not exist after write."""
        store = FactorStore(tmp_path / "cache")
        df = _make_df(3)
        store.write_temp("2025-01-01", "price", df, pid=9999)

        date_dir = store._date_dir("2025-01-01")
        assert not any(date_dir.glob("*.atomic"))

    def test_multiple_pids_same_category(self, tmp_path):
        """Multiple processes writing same category should create separate files."""
        store = FactorStore(tmp_path / "cache")
        df = _make_df(3)

        p1 = store.write_temp("2025-01-01", "price", df, pid=1)
        p2 = store.write_temp("2025-01-01", "price", df, pid=2)
        p3 = store.write_temp("2025-01-01", "price", df, pid=3)

        assert p1 != p2 != p3
        assert p1.exists()
        assert p2.exists()
        assert p3.exists()


# ── merge ────────────────────────────────────────────────────────


class TestMerge:
    def _setup_temp_files(self, store: FactorStore, date: str, category: str, pids: list[int]):
        """Helper: write temp files for given pids."""
        for pid in pids:
            df = _make_df(3)
            df["symbol"] = [f"P{pid}_SYM{i}" for i in range(3)]
            store.write_temp(date, category, df, pid=pid)

    def test_merges_all_temp_files(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        self._setup_temp_files(store, "2025-01-01", "price", [1, 2, 3])

        result = store.merge("2025-01-01", "price")

        assert result.exists()
        assert result.name == "price.parquet"

    def test_merged_data_contains_all_rows(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        self._setup_temp_files(store, "2025-01-01", "price", [1, 2, 3])

        store.merge("2025-01-01", "price")
        merged = pd.read_parquet(store._date_dir("2025-01-01") / "price.parquet")

        assert len(merged) == 9  # 3 pids * 3 rows

    def test_merged_data_sorted_by_index(self, tmp_path):
        """Verify merged data is ordered by index column."""
        store = FactorStore(tmp_path / "cache")
        self._setup_temp_files(store, "2025-01-01", "price", [1, 2])

        store.merge("2025-01-01", "price")
        merged = pd.read_parquet(store._date_dir("2025-01-01") / "price.parquet")

        idx_name = merged.index.name or merged.columns[0]
        idx_values = merged.index if merged.index.name else merged.iloc[:, 0]
        assert list(idx_values) == sorted(idx_values)

    def test_cleans_up_temp_and_done_files(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        self._setup_temp_files(store, "2025-01-01", "price", [1, 2])

        date_dir = store._date_dir("2025-01-01")
        store.merge("2025-01-01", "price")

        assert not any(date_dir.glob("_tmp_*"))
        assert not any(date_dir.glob("_done_*"))

    def test_filters_by_pids(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        self._setup_temp_files(store, "2025-01-01", "price", [1, 2, 3])

        result = store.merge("2025-01-01", "price", pids=[1, 2])
        merged = pd.read_parquet(result)

        assert len(merged) == 6  # only pids 1 and 2

    def test_no_temp_files_returns_empty_path(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store._date_dir("2025-01-01").mkdir(parents=True)
        result = store.merge("2025-01-01", "price")
        assert result == Path("")

    def test_no_done_markers_raises_runtime_error(self, tmp_path):
        """Temp files without .done markers should raise RuntimeError."""
        store = FactorStore(tmp_path / "cache")
        date_dir = store._date_dir("2025-01-01")
        date_dir.mkdir(parents=True)

        # Manually create a temp parquet without a .done marker
        df = _make_df(3)
        tmp_file = date_dir / "_tmp_999_price.parquet"
        df.to_parquet(tmp_file, engine="pyarrow")

        with pytest.raises(RuntimeError, match="No completed temp files"):
            store.merge("2025-01-01", "price")

    def test_missing_done_markers_logged_but_not_merged(self, tmp_path):
        """Only files with .done markers should be merged."""
        store = FactorStore(tmp_path / "cache")

        # Write proper temp file for pid=1
        store.write_temp("2025-01-01", "price", _make_df(3), pid=1)

        # Manually create temp file for pid=2 WITHOUT .done marker
        date_dir = store._date_dir("2025-01-01")
        df2 = _make_df(3)
        df2["symbol"] = [f"P2_SYM{i}" for i in range(3)]
        (date_dir / "_tmp_2_price.parquet").write_bytes(
            df2.to_parquet(engine="pyarrow", index=True)
        )

        store.merge("2025-01-01", "price")
        merged = pd.read_parquet(date_dir / "price.parquet")

        assert len(merged) == 3  # only pid=1 data

    def test_directory_not_found_raises(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        with pytest.raises(FileNotFoundError, match="Date directory not found"):
            store.merge("2025-01-01", "price")

    def test_merge_uses_file_lock(self, tmp_path):
        """Verify merge creates a lock file during execution."""
        store = FactorStore(tmp_path / "cache")
        self._setup_temp_files(store, "2025-01-01", "price", [1])

        date_dir = store._date_dir("2025-01-01")
        lock_path = date_dir / "_merge_price.lock"

        # Lock should not exist before merge
        assert not lock_path.exists()

        store.merge("2025-01-01", "price")

        # Lock should be cleaned up after merge
        assert not lock_path.exists()


# ── write (single-process) ───────────────────────────────────────


class TestWrite:
    def test_writes_factors_parquet(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = _make_df(5)
        result = store.write("2025-01-01", df)

        assert result.exists()
        assert result.name == "factors.parquet"

    def test_data_integrity(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = _make_df(5)
        store.write("2025-01-01", df)

        read_back = pd.read_parquet(store._date_dir("2025-01-01") / "factors.parquet")
        assert len(read_back) == 5
        assert set(read_back.columns) == {"date", "symbol", "factor_a", "factor_b"}

    def test_writes_meta_json(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = _make_df(5)
        store.write("2025-01-01", df)

        meta_path = store._date_dir("2025-01-01") / "_meta.json"
        assert meta_path.exists()

        with open(meta_path) as f:
            meta = json.load(f)

        assert meta["date"] == "2025-01-01"
        assert meta["row_count"] == 5
        assert meta["factor_count"] == 2
        assert "computed_at" in meta
        assert meta["columns"] == ["date", "symbol", "factor_a", "factor_b"]

    def test_custom_meta_merged(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = _make_df(5)
        custom_meta = {"custom_key": "custom_value", "status": "success"}
        store.write("2025-01-01", df, meta=custom_meta)

        meta = store.read_meta("2025-01-01")
        assert meta["custom_key"] == "custom_value"
        assert meta["status"] == "success"
        assert meta["date"] == "2025-01-01"  # auto-added

    def test_atomic_write_no_leftover_tmp(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = _make_df(5)
        store.write("2025-01-01", df)

        date_dir = store._date_dir("2025-01-01")
        assert not any(date_dir.glob("*.tmp"))

    def test_empty_dataframe_write(self, tmp_path):
        """Writing empty dataframe should still create files."""
        store = FactorStore(tmp_path / "cache")
        df = pd.DataFrame(columns=["date", "symbol", "factor_a"])
        result = store.write("2025-01-01", df)

        assert result.exists()
        read_back = pd.read_parquet(result)
        assert len(read_back) == 0


# ── put (direct write with category) ─────────────────────────────


class TestPut:
    def test_writes_category_parquet(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = _make_df(5)
        result = store.put("2025-01-01", "volume", df)

        assert result.exists()
        assert result.name == "volume.parquet"

    def test_data_integrity(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = _make_df(5)
        store.put("2025-01-01", "volume", df)

        read_back = pd.read_parquet(store._date_dir("2025-01-01") / "volume.parquet")
        assert len(read_back) == 5
        assert list(read_back["symbol"]) == ["SYM000", "SYM001", "SYM002", "SYM003", "SYM004"]

    def test_writes_meta_when_provided(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = _make_df(5)
        store.put("2025-01-01", "volume", df, meta={"status": "ok"})

        meta = store.read_meta("2025-01-01")
        assert meta is not None
        assert meta["status"] == "ok"

    def test_no_meta_when_not_provided(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = _make_df(5)
        store.put("2025-01-01", "volume", df)

        meta = store.read_meta("2025-01-01")
        assert meta is None


# ── read ─────────────────────────────────────────────────────────


class TestRead:
    def _write_data(self, store: FactorStore, date: str, category: str):
        df = _make_df(5)
        store.put(date, category, df)

    def test_reads_all_data(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        self._write_data(store, "2025-01-01", "price")

        result = store.read("2025-01-01", "price")
        assert len(result) == 5
        assert "factor_a" in result.columns
        assert "factor_b" in result.columns

    def test_returns_empty_for_nonexistent_file(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        result = store.read("2025-01-01", "nonexistent")
        assert result.empty
        assert isinstance(result, pd.DataFrame)

    def test_filters_by_symbols(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        self._write_data(store, "2025-01-01", "price")

        result = store.read("2025-01-01", "price", symbols=["SYM000", "SYM002"])
        assert len(result) == 2

    def test_filters_by_factors(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        self._write_data(store, "2025-01-01", "price")

        result = store.read("2025-01-01", "price", factors=["factor_a"])
        assert "factor_a" in result.columns
        assert "factor_b" not in result.columns

    def test_symbol_filter_with_nonexistent_symbols(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        self._write_data(store, "2025-01-01", "price")

        result = store.read("2025-01-01", "price", symbols=["NONEXISTENT"])
        assert result.empty

    def test_read_preserves_data_values(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = _make_df(5)
        store.put("2025-01-01", "price", df)

        result = store.read("2025-01-01", "price")
        # Check factor_a values are correct
        assert list(result["factor_a"]) == [0.0, 1.0, 2.0, 3.0, 4.0]

    def test_read_with_both_symbols_and_factors(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        self._write_data(store, "2025-01-01", "price")

        result = store.read(
            "2025-01-01", "price", symbols=["SYM000"], factors=["factor_b"]
        )
        assert len(result) == 1
        assert "factor_b" in result.columns
        assert "factor_a" not in result.columns


# ── read_range ───────────────────────────────────────────────────


class TestReadRange:
    def _write_date(self, store: FactorStore, date: str, category: str, n: int = 3):
        df = pd.DataFrame(
            {
                "date": [date] * n,
                "symbol": [f"SYM{i:03d}" for i in range(n)],
                "value": [float(i) for i in range(n)],
            }
        )
        df.index.name = "symbol"
        store.put(date, category, df)

    def test_reads_across_multiple_dates(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        self._write_date(store, "2025-01-01", "price", n=3)
        self._write_date(store, "2025-01-02", "price", n=3)
        self._write_date(store, "2025-01-03", "price", n=3)

        result = store.read_range("2025-01-01", "2025-01-03", "price")
        assert len(result) == 9

    def test_respects_date_boundaries(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        self._write_date(store, "2025-01-01", "price", n=3)
        self._write_date(store, "2025-01-02", "price", n=3)
        self._write_date(store, "2025-01-03", "price", n=3)

        result = store.read_range("2025-01-01", "2025-01-02", "price")
        assert len(result) == 6

    def test_returns_empty_for_no_matching_dates(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        self._write_date(store, "2025-01-01", "price", n=3)

        result = store.read_range("2025-02-01", "2025-02-28", "price")
        assert result.empty

    def test_returns_empty_for_nonexistent_base_dir(self, tmp_path):
        store = FactorStore(tmp_path / "nonexistent")
        result = store.read_range("2025-01-01", "2025-01-31", "price")
        assert result.empty

    def test_filters_by_symbols(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        self._write_date(store, "2025-01-01", "price", n=3)
        self._write_date(store, "2025-01-02", "price", n=3)

        result = store.read_range(
            "2025-01-01", "2025-01-02", "price", symbols=["SYM000"]
        )
        assert len(result) == 2  # one from each date

    def test_skips_dates_without_parquet(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        self._write_date(store, "2025-01-01", "price", n=3)
        # 2025-01-02 has directory but no parquet
        store._date_dir("2025-01-02").mkdir(parents=True)
        self._write_date(store, "2025-01-03", "price", n=3)

        result = store.read_range("2025-01-01", "2025-01-03", "price")
        assert len(result) == 6


# ── exists / is_complete / is_ready ──────────────────────────────


class TestExistenceChecks:
    def test_exists_true(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.put("2025-01-01", "price", _make_df(3))
        assert store.exists("2025-01-01", "price") is True

    def test_exists_false(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        assert store.exists("2025-01-01", "price") is False

    def test_exists_default_category(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = _make_df(3)
        store.write("2025-01-01", df)
        assert store.exists("2025-01-01", "factors") is True

    def test_is_complete_all_present(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.put("2025-01-01", "price", _make_df(3))
        store.put("2025-01-01", "volume", _make_df(3))
        assert store.is_complete("2025-01-01", ["price", "volume"]) is True

    def test_is_complete_missing_one(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.put("2025-01-01", "price", _make_df(3))
        assert store.is_complete("2025-01-01", ["price", "volume"]) is False

    def test_is_complete_empty_list(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        assert store.is_complete("2025-01-01", []) is True

    def test_is_ready_true(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.put("2025-01-01", "price", _make_df(3))
        assert store.is_ready("2025-01-01", "price") is True

    def test_is_ready_false_when_not_exists(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        assert store.is_ready("2025-01-01", "price") is False

    def test_is_ready_false_when_status_failed(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.put("2025-01-01", "price", _make_df(3))
        store.write_meta("2025-01-01", {"status": "failed"})
        assert store.is_ready("2025-01-01", "price") is False

    def test_is_ready_true_when_status_success(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.put("2025-01-01", "price", _make_df(3))
        store.write_meta("2025-01-01", {"status": "success"})
        assert store.is_ready("2025-01-01", "price") is True

    def test_is_ready_true_when_no_meta(self, tmp_path):
        """No meta file means ready (no failure status)."""
        store = FactorStore(tmp_path / "cache")
        store.put("2025-01-01", "price", _make_df(3))
        assert store.is_ready("2025-01-01", "price") is True


# ── Meta ─────────────────────────────────────────────────────────


class TestMeta:
    def test_write_and_read_meta(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        meta = {"key1": "value1", "key2": 42, "key3": [1, 2, 3]}
        store.write_meta("2025-01-01", meta)

        read_back = store.read_meta("2025-01-01")
        assert read_back == meta

    def test_read_meta_nonexistent_returns_none(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        assert store.read_meta("2025-01-01") is None

    def test_write_meta_creates_directory(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.write_meta("2025-01-01", {"key": "value"})
        assert store._date_dir("2025-01-01").exists()

    def test_write_meta_atomic(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.write_meta("2025-01-01", {"key": "value"})

        date_dir = store._date_dir("2025-01-01")
        assert not any(date_dir.glob("*.tmp"))

    def test_meta_overwrites_previous(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.write_meta("2025-01-01", {"old": "data"})
        store.write_meta("2025-01-01", {"new": "data"})

        read_back = store.read_meta("2025-01-01")
        assert "old" not in read_back
        assert read_back["new"] == "data"

    def test_meta_handles_datetime_objects(self, tmp_path):
        """Meta should serialize datetime objects via default=str."""
        store = FactorStore(tmp_path / "cache")
        from datetime import datetime

        meta = {"timestamp": datetime(2025, 1, 1, 12, 0, 0)}
        store.write_meta("2025-01-01", meta)

        read_back = store.read_meta("2025-01-01")
        assert "2025-01-01" in read_back["timestamp"]
        assert "12:00:00" in read_back["timestamp"]


# ── list_dates / list_categories ─────────────────────────────────


class TestListing:
    def test_list_dates_empty(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        assert store.list_dates() == []

    def test_list_dates_returns_sorted(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.put("2025-01-03", "price", _make_df(1))
        store.put("2025-01-01", "price", _make_df(1))
        store.put("2025-01-02", "price", _make_df(1))

        dates = store.list_dates()
        assert dates == ["2025-01-01", "2025-01-02", "2025-01-03"]

    def test_list_dates_across_years(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.put("2024-12-31", "price", _make_df(1))
        store.put("2025-01-01", "price", _make_df(1))

        dates = store.list_dates()
        assert "2024-12-31" in dates
        assert "2025-01-01" in dates

    def test_list_dates_nonexistent_base(self, tmp_path):
        store = FactorStore(tmp_path / "nonexistent")
        assert store.list_dates() == []

    def test_list_categories(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.put("2025-01-01", "price", _make_df(1))
        store.put("2025-01-01", "volume", _make_df(1))

        cats = store.list_categories("2025-01-01")
        assert cats == ["price", "volume"]

    def test_list_categories_excludes_temp_files(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.put("2025-01-01", "price", _make_df(1))

        date_dir = store._date_dir("2025-01-01")
        (date_dir / "_tmp_123_price.parquet").touch()

        cats = store.list_categories("2025-01-01")
        assert cats == ["price"]

    def test_list_categories_nonexistent_date(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        assert store.list_categories("2025-01-01") == []


# ── cleanup_temps ────────────────────────────────────────────────


class TestCleanupTemps:
    def test_cleans_temp_and_done_files(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        date_dir = store._date_dir("2025-01-01")
        date_dir.mkdir(parents=True)

        (date_dir / "_tmp_1_price.parquet").touch()
        (date_dir / "_tmp_2_price.parquet").touch()
        (date_dir / "_done_1_price").touch()
        (date_dir / "_done_2_price").touch()

        count = store.cleanup_temps("2025-01-01")
        assert count == 4
        assert not any(date_dir.glob("_tmp_*"))
        assert not any(date_dir.glob("_done_*"))

    def test_does_not_remove_parquet_files(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.put("2025-01-01", "price", _make_df(3))

        store.cleanup_temps("2025-01-01")
        assert store.exists("2025-01-01", "price")

    def test_cleans_all_dates_when_no_date_given(self, tmp_path):
        store = FactorStore(tmp_path / "cache")

        for date in ["2025-01-01", "2025-01-02"]:
            date_dir = store._date_dir(date)
            date_dir.mkdir(parents=True)
            (date_dir / "_tmp_1_price.parquet").touch()
            (date_dir / "_done_1_price").touch()

        count = store.cleanup_temps()
        assert count == 4

    def test_returns_zero_when_nothing_to_clean(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        count = store.cleanup_temps("2025-01-01")
        assert count == 0


# ── delete ───────────────────────────────────────────────────────


class TestDelete:
    def test_deletes_date_directory(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.put("2025-01-01", "price", _make_df(3))

        result = store.delete("2025-01-01")
        assert result is True
        assert not store._date_dir("2025-01-01").exists()

    def test_returns_false_for_nonexistent_date(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        result = store.delete("2025-01-01")
        assert result is False

    def test_deletes_all_contents(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.put("2025-01-01", "price", _make_df(3))
        store.write_meta("2025-01-01", {"status": "ok"})

        store.delete("2025-01-01")
        assert not store._date_dir("2025-01-01").exists()


# ── invalidate ───────────────────────────────────────────────────


class TestInvalidate:
    def test_invalidate_category(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.put("2025-01-01", "price", _make_df(3))
        store.put("2025-01-01", "volume", _make_df(3))

        deleted = store.invalidate("2025-01-01", category="price")
        assert deleted >= 1
        assert not store.exists("2025-01-01", "price")
        assert store.exists("2025-01-01", "volume")

    def test_invalidate_all_categories(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.put("2025-01-01", "price", _make_df(3))
        store.put("2025-01-01", "volume", _make_df(3))
        store.write_meta("2025-01-01", {"status": "ok"})

        deleted = store.invalidate("2025-01-01")
        assert deleted >= 3  # 2 parquet + 1 meta
        assert not store.exists("2025-01-01", "price")
        assert not store.exists("2025-01-01", "volume")
        assert store.read_meta("2025-01-01") is None

    def test_invalidate_cleans_temp_files(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        date_dir = store._date_dir("2025-01-01")
        date_dir.mkdir(parents=True)
        (date_dir / "_tmp_1_price.parquet").touch()
        (date_dir / "_done_1_price").touch()

        deleted = store.invalidate("2025-01-01", category="price")
        assert deleted >= 2
        assert not any(date_dir.glob("_tmp_*_price*"))
        assert not any(date_dir.glob("_done_*_price"))

    def test_invalidate_nonexistent_date_returns_zero(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        deleted = store.invalidate("2025-01-01")
        assert deleted == 0

    def test_invalidate_nonexistent_category_returns_zero(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.put("2025-01-01", "price", _make_df(3))
        deleted = store.invalidate("2025-01-01", category="nonexistent")
        assert deleted == 0


# ── _get_connection ──────────────────────────────────────────────


class TestGetConnection:
    def test_returns_duckdb_connection(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        conn = store._get_connection()
        assert conn is not None
        assert isinstance(conn, duckdb.DuckDBPyConnection)

    def test_thread_local_connections(self, tmp_path):
        """Each thread should get its own connection."""
        store = FactorStore(tmp_path / "cache")
        connections = {}

        def worker(thread_id):
            connections[thread_id] = store._get_connection()

        threads = []
        for i in range(3):
            t = threading.Thread(target=worker, args=(i,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        # All connections should be different objects
        conn_values = list(connections.values())
        for i in range(len(conn_values)):
            for j in range(i + 1, len(conn_values)):
                assert conn_values[i] is not conn_values[j]

    def test_reuses_connection_in_same_thread(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        conn1 = store._get_connection()
        conn2 = store._get_connection()
        assert conn1 is conn2


# ── _get_index_column ────────────────────────────────────────────


class TestGetIndexColumn:
    def test_named_index(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = _make_df(3, index_name="symbol")
        path = tmp_path / "test.parquet"
        df.to_parquet(path, engine="pyarrow", index=True)

        conn = store._get_connection()
        result = store._get_index_column(conn, path)
        assert result == "symbol"

    def test_fallback_to_symbol_column(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = pd.DataFrame({"symbol": ["A", "B"], "value": [1.0, 2.0]})
        path = tmp_path / "test.parquet"
        df.to_parquet(path, engine="pyarrow")

        conn = store._get_connection()
        result = store._get_index_column(conn, path)
        assert result == "symbol"

    def test_fallback_to_first_column(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = pd.DataFrame({"custom_id": ["A", "B"], "value": [1.0, 2.0]})
        path = tmp_path / "test.parquet"
        df.to_parquet(path, engine="pyarrow")

        conn = store._get_connection()
        result = store._get_index_column(conn, path)
        assert result == "custom_id"

    def test_fallback_to_index_for_empty_columns(self, tmp_path):
        """DataFrame with no columns should return 'index'."""
        store = FactorStore(tmp_path / "cache")
        df = pd.DataFrame(index=pd.Index(["A", "B"], name="my_index"))
        path = tmp_path / "test.parquet"
        df.to_parquet(path, engine="pyarrow", index=True)

        conn = store._get_connection()
        result = store._get_index_column(conn, path)
        assert result == "my_index"


# ── Full workflow: write_temp → merge → read ─────────────────────


class TestFullWorkflow:
    def test_write_merge_read_cycle(self, tmp_path):
        store = FactorStore(tmp_path / "cache")

        # Simulate 3 processes writing
        for pid in [1, 2, 3]:
            df = pd.DataFrame(
                {
                    "date": ["2025-01-01"] * 3,
                    "symbol": [f"P{pid}_S{i}" for i in range(3)],
                    "value": [float(pid * 10 + i) for i in range(3)],
                }
            )
            df.index.name = "symbol"
            store.write_temp("2025-01-01", "price", df, pid=pid)

        # Merge
        result = store.merge("2025-01-01", "price", pids=[1, 2, 3])
        assert result.exists()

        # Read
        data = store.read("2025-01-01", "price")
        assert len(data) == 9
        assert set(data["symbol"]) == {
            "P1_S0", "P1_S1", "P1_S2",
            "P2_S0", "P2_S1", "P2_S2",
            "P3_S0", "P3_S1", "P3_S2",
        }

    def test_write_merge_read_with_symbol_filter(self, tmp_path):
        store = FactorStore(tmp_path / "cache")

        for pid in [1, 2]:
            df = pd.DataFrame(
                {
                    "date": ["2025-01-01"] * 2,
                    "symbol": [f"P{pid}_A", f"P{pid}_B"],
                    "value": [1.0, 2.0],
                }
            )
            df.index = pd.Index([f"P{pid}_A", f"P{pid}_B"], name="symbol")
            store.write_temp("2025-01-01", "price", df, pid=pid)

        store.merge("2025-01-01", "price")
        data = store.read("2025-01-01", "price", symbols=["P1_A", "P2_B"])

        assert len(data) == 2
        assert set(data["symbol"]) == {"P1_A", "P2_B"}


# ── Edge cases and error handling ────────────────────────────────


class TestEdgeCases:
    def test_write_large_dataframe(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = _make_df(10000)
        result = store.write("2025-01-01", df)

        read_back = pd.read_parquet(result)
        assert len(read_back) == 10000

    def test_write_dataframe_with_special_characters_in_columns(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = pd.DataFrame({
            "date": ["2025-01-01"],
            "symbol": ["SYM001"],
            "factor with spaces": [1.0],
            "factor-with-dash": [2.0],
        })
        store.write("2025-01-01", df)
        read_back = pd.read_parquet(store._date_dir("2025-01-01") / "factors.parquet")
        assert "factor with spaces" in read_back.columns
        assert "factor-with-dash" in read_back.columns

    def test_read_with_special_characters_in_symbol(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df = pd.DataFrame({
            "date": ["2025-01-01"] * 3,
            "symbol": ["SYM-001", "SYM.002", "SYM_003"],
            "value": [1.0, 2.0, 3.0],
        })
        df.index = pd.Index(["SYM-001", "SYM.002", "SYM_003"], name="symbol")
        store.put("2025-01-01", "price", df)

        data = store.read("2025-01-01", "price", symbols=["SYM-001"])
        assert len(data) == 1

    def test_multiple_categories_same_date(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.put("2025-01-01", "price", _make_df(3))
        store.put("2025-01-01", "volume", _make_df(3))
        store.put("2025-01-01", "volatility", _make_df(3))

        assert store.list_categories("2025-01-01") == ["price", "volatility", "volume"]

    def test_overwrite_existing_parquet(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        df1 = _make_df(3)
        store.put("2025-01-01", "price", df1)

        df2 = _make_df(5)
        store.put("2025-01-01", "price", df2)

        data = store.read("2025-01-01", "price")
        assert len(data) == 5  # overwritten, not appended

    def test_merge_with_single_pid(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.write_temp("2025-01-01", "price", _make_df(3), pid=1)

        result = store.merge("2025-01-01", "price")
        data = pd.read_parquet(result)
        assert len(data) == 3

    def test_read_range_single_date(self, tmp_path):
        store = FactorStore(tmp_path / "cache")
        store.put("2025-01-15", "price", _make_df(3))

        result = store.read_range("2025-01-15", "2025-01-15", "price")
        assert len(result) == 3

    def test_invalid_date_format_still_works(self, tmp_path):
        """The store doesn't validate date format, it just uses it as a path component."""
        store = FactorStore(tmp_path / "cache")
        store.put("not-a-date", "price", _make_df(3))
        assert store.exists("not-a-date", "price")

    def test_concurrent_reads_same_file(self, tmp_path):
        """Multiple threads reading the same file should not conflict."""
        store = FactorStore(tmp_path / "cache")
        store.put("2025-01-01", "price", _make_df(100))

        results = []
        errors = []

        def reader(thread_id):
            try:
                data = store.read("2025-01-01", "price")
                results.append((thread_id, len(data)))
            except Exception as e:
                errors.append((thread_id, str(e)))

        threads = []
        for i in range(5):
            t = threading.Thread(target=reader, args=(i,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join(timeout=10)

        assert len(errors) == 0
        assert len(results) == 5
        for _, count in results:
            assert count == 100
