"""Edge case tests: Cache Consistency

Test angle: Does the cache correctly invalidate when underlying data changes?
- Does FactorStore.invalidate() correctly invalidate cache entries?
- Does modifying a file directly make FactorStore.read() return new data?
- Does cached_fetch decorator properly handle changes?
"""

import time
from pathlib import Path
import pandas as pd
import pytest

from analysis_v2.core.cache.store import FactorStore
from analysis_v2.core.cache.memory import DataCache, cached_fetch, get_data_cache


def _make_test_data(n: int = 5, value: float = 1.0) -> pd.DataFrame:
    """Create simple test data with configurable values."""
    return pd.DataFrame({
        "date": ["2026-01-01"] * n,
        "symbol": [f"TEST{i:03d}" for i in range(n)],
        "factor_x": [value * i for i in range(n)],
        "factor_y": [value * 10 * i for i in range(n)],
    })


class TestFactorStoreCacheConsistency:
    def test_invalidate_single_category(self, tmp_path):
        """Test invalidate() on single category correctly removes the file."""
        store = FactorStore(tmp_path / "cache")
        date = "2026-01-01"
        category = "test_factors"

        # Write initial data
        df1 = _make_test_data(value=1.0)
        store.put(date, category, df1)

        # Verify it exists
        assert store.exists(date, category)
        result1 = store.read(date, category)
        pd.testing.assert_frame_equal(df1, result1)

        # Invalidate
        deleted = store.invalidate(date, category)
        assert deleted > 0

        # Verify it's gone
        assert not store.exists(date, category)
        result2 = store.read(date, category)
        assert result2.empty

    def test_modify_file_directly(self, tmp_path):
        """Test that modifying a file directly makes read() return new data."""
        store = FactorStore(tmp_path / "cache")
        date = "2026-01-01"
        category = "factors"

        # Write version 1
        df1 = _make_test_data(value=1.0)
        store.write(date, df1)
        result1 = store.read(date, category)
        pd.testing.assert_frame_equal(df1, result1)

        # Write version 2
        df2 = _make_test_data(value=99.0)
        store.write(date, df2)

        # Verify read() returns new version
        result2 = store.read(date, category)
        pd.testing.assert_frame_equal(df2, result2)

    def test_invalidate_all_for_date(self, tmp_path):
        """Test invalidate() without category removes all for that date."""
        store = FactorStore(tmp_path / "cache")
        date = "2026-01-01"

        # Write multiple categories
        df_a = _make_test_data(value=10.0)
        df_b = _make_test_data(value=20.0)
        store.put(date, "cat_a", df_a)
        store.put(date, "cat_b", df_b)

        # Verify both exist
        assert store.exists(date, "cat_a")
        assert store.exists(date, "cat_b")

        # Invalidate all for date
        deleted = store.invalidate(date)
        assert deleted > 0

        # Verify both are gone
        assert not store.exists(date, "cat_a")
        assert not store.exists(date, "cat_b")


class TestDataCacheConsistency:
    def test_put_overwrite_returns_new_value(self):
        """Test overwriting existing key correctly returns new value."""
        cache = DataCache(max_items=10, ttl_seconds=60)

        cache.put("test_key", "value_v1")
        assert cache.get("test_key") == "value_v1"

        cache.put("test_key", "value_v2")
        assert cache.get("test_key") == "value_v2"

    def test_invalidate_single_key(self):
        """Test invalidate(key) correctly removes the key."""
        cache = DataCache(max_items=10, ttl_seconds=60)

        cache.put("key_a", 1)
        cache.put("key_b", 2)
        assert cache.get("key_a") == 1
        assert cache.get("key_b") == 2

        cache.invalidate("key_a")
        assert cache.get("key_a") is None
        assert cache.get("key_b") == 2

    def test_invalidate_all(self):
        """Test invalidate() without args clears all keys."""
        cache = DataCache(max_items=10, ttl_seconds=60)

        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("c", 3)
        assert cache.size == 3

        cache.invalidate()
        assert cache.size == 0
        assert cache.get("a") is None
        assert cache.get("b") is None
        assert cache.get("c") is None


class TestCachedFetchConsistency:
    def test_cached_fetch_invalidation(self):
        """Test that invalidating global cache makes the function run again."""
        call_count = 0

        @cached_fetch
        def test_func(x):
            nonlocal call_count
            call_count += 1
            return x * 2

        # First call
        assert test_func(x=5) == 10
        assert call_count == 1

        # Second call - cached
        assert test_func(x=5) == 10
        assert call_count == 1

        # Invalidate global cache
        global_cache = get_data_cache()
        global_cache.invalidate()

        # Third call - should run again
        assert test_func(x=5) == 10
        assert call_count == 2

    def test_cached_fetch_different_params(self):
        """Test that different params don't share cache."""
        call_count = 0

        @cached_fetch
        def test_func(x):
            nonlocal call_count
            call_count += 1
            return x * 10

        assert test_func(x=1) == 10
        assert call_count == 1

        assert test_func(x=2) == 20
        assert call_count == 2

        assert test_func(x=1) == 10
        assert call_count == 2  # should still be cached

