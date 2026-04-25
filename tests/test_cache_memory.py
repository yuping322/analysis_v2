"""Comprehensive tests for the memory cache module.

Tests cover DataCache (TTL, capacity, eviction, stats, thread safety),
make_cache_key (consistency, collisions, edge cases), and cached_fetch
(caching behavior, TTL, DataFrame handling, None/empty results).
"""

import threading
import time
from unittest.mock import patch

import pandas as pd
import pytest

from analysis_v2.core.cache.memory import (
    DataCache,
    cached_fetch,
    get_data_cache,
    make_cache_key,
)


# ---------------------------------------------------------------------------
# DataCache – basic get / put
# ---------------------------------------------------------------------------

class TestDataCacheBasic:
    def test_put_and_get(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        cache.put("key1", "value1")
        assert cache.get("key1") == "value1"

    def test_get_missing_key_returns_none(self):
        cache = DataCache()
        assert cache.get("nonexistent") is None

    def test_put_overwrites_existing_key(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        cache.put("key", "old")
        cache.put("key", "new")
        assert cache.get("key") == "new"

    def test_put_various_types(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        cache.put("int", 42)
        cache.put("float", 3.14)
        cache.put("list", [1, 2, 3])
        cache.put("dict", {"a": 1})
        cache.put("none", None)
        cache.put("df", pd.DataFrame({"x": [1, 2]}))

        assert cache.get("int") == 42
        assert cache.get("float") == 3.14
        assert cache.get("list") == [1, 2, 3]
        assert cache.get("dict") == {"a": 1}
        assert cache.get("none") is None
        assert isinstance(cache.get("df"), pd.DataFrame)

    def test_size_reflects_item_count(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        assert cache.size == 0
        cache.put("a", 1)
        assert cache.size == 1
        cache.put("b", 2)
        assert cache.size == 2

    def test_size_decreases_after_invalidate(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.invalidate("a")
        assert cache.size == 1


# ---------------------------------------------------------------------------
# DataCache – TTL expiration
# ---------------------------------------------------------------------------

class TestDataCacheTTL:
    def test_item_expires_after_ttl(self):
        cache = DataCache(max_items=10, ttl_seconds=1)
        cache.put("key", "value")
        assert cache.get("key") == "value"
        time.sleep(1.1)
        assert cache.get("key") is None

    def test_item_still_valid_before_ttl(self):
        cache = DataCache(max_items=10, ttl_seconds=5)
        cache.put("key", "value")
        time.sleep(0.1)
        assert cache.get("key") == "value"

    def test_zero_ttl_immediately_expires(self):
        """With ttl_seconds=0, any item should expire immediately because
        time.time() - ts > 0 is always True for a freshly inserted item
        (the subtraction yields a small positive float)."""
        cache = DataCache(max_items=10, ttl_seconds=0)
        cache.put("key", "value")
        # Due to floating-point timing, the very first get *might* succeed
        # if time.time() - ts == 0, but in practice it will be > 0.
        # We test the behaviour: after a tiny sleep it must be gone.
        time.sleep(0.01)
        assert cache.get("key") is None

    def test_negative_ttl(self):
        """Negative TTL: the condition `time.time() - ts > negative` is
        always True, so every item should be treated as expired."""
        cache = DataCache(max_items=10, ttl_seconds=-1)
        cache.put("key", "value")
        assert cache.get("key") is None

    def test_expired_item_removed_from_internal_dict(self):
        """After TTL expires, the key should be deleted from _cache,
        not just return None."""
        cache = DataCache(max_items=10, ttl_seconds=1)
        cache.put("key", "value")
        assert "key" in cache._cache
        time.sleep(1.1)
        cache.get("key")  # triggers expiration
        assert "key" not in cache._cache

    def test_different_items_have_independent_ttl(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        # Manually insert with different timestamps by patching time.time
        with patch("analysis_v2.core.cache.memory.time") as mock_time:
            mock_time.time.return_value = 100.0
            cache.put("early", "early_value")

            mock_time.time.return_value = 110.0
            cache.put("late", "late_value")

        # Now set time so "early" expires but "late" does not
        # early: inserted at 100, ttl=60, expires at 160
        # late:  inserted at 110, ttl=60, expires at 170
        with patch("analysis_v2.core.cache.memory.time") as mock_time:
            mock_time.time.return_value = 165.0
            assert cache.get("early") is None
            assert cache.get("late") == "late_value"


# ---------------------------------------------------------------------------
# DataCache – capacity and eviction
# ---------------------------------------------------------------------------

class TestDataCacheCapacity:
    def test_capacity_limit_with_eviction(self):
        cache = DataCache(max_items=3, ttl_seconds=60)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("c", 3)
        assert cache.size == 3
        cache.put("d", 4)
        # Should evict the oldest (a) to make room
        assert cache.size == 3
        assert cache.get("a") is None  # evicted
        assert cache.get("d") == 4

    def test_evicts_oldest_by_timestamp(self):
        """Verify that the item with the oldest timestamp is evicted,
        not just the first inserted key."""
        cache = DataCache(max_items=3, ttl_seconds=60)

        with patch("analysis_v2.core.cache.memory.time") as mock_time:
            mock_time.time.return_value = 100.0
            cache.put("old", "old_value")

            mock_time.time.return_value = 110.0
            cache.put("mid", "mid_value")

            mock_time.time.return_value = 120.0
            cache.put("new", "new_value")

            # Now add one more – should evict "old" (oldest at 100)
            cache.put("newer", "newer_value")

            # All items within TTL (current time 120, oldest surviving is 110)
            assert cache.get("old") is None
            assert cache.get("mid") == "mid_value"
            assert cache.get("new") == "new_value"
            assert cache.get("newer") == "newer_value"

    def test_capacity_one(self):
        cache = DataCache(max_items=1, ttl_seconds=60)
        cache.put("first", 1)
        assert cache.size == 1
        cache.put("second", 2)
        assert cache.size == 1
        assert cache.get("first") is None
        assert cache.get("second") == 2

    def test_cache_never_exceeds_max_items(self):
        cache = DataCache(max_items=5, ttl_seconds=60)
        for i in range(100):
            cache.put(f"key{i}", i)
        assert cache.size <= 5

    def test_eviction_on_exact_capacity_boundary(self):
        """When cache is exactly at max_items, the next put should evict."""
        cache = DataCache(max_items=2, ttl_seconds=60)
        cache.put("a", 1)
        cache.put("b", 2)
        assert cache.size == 2
        cache.put("c", 3)
        assert cache.size == 2
        # One of a or b should be gone (a is oldest)
        assert cache.get("a") is None or cache.get("b") is None

    def test_evict_oldest_on_empty_cache_raises(self):
        """Calling _evict_oldest on an empty cache should raise ValueError
        because min() on an empty sequence fails."""
        cache = DataCache(max_items=10, ttl_seconds=60)
        with pytest.raises(ValueError):
            cache._evict_oldest()


# ---------------------------------------------------------------------------
# DataCache – hit / miss tracking and stats
# ---------------------------------------------------------------------------

class TestDataCacheStats:
    def test_hit_increments_on_cache_hit(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        cache.put("key", "value")
        cache.get("key")
        assert cache._hits == 1
        assert cache._misses == 0

    def test_miss_increments_on_cache_miss(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        cache.get("missing")
        assert cache._hits == 0
        assert cache._misses == 1

    def test_miss_increments_on_expired_item(self):
        cache = DataCache(max_items=10, ttl_seconds=1)
        cache.put("key", "value")
        time.sleep(1.1)
        cache.get("key")
        assert cache._misses == 1
        assert cache._hits == 0

    def test_hit_rate_zero_when_no_access(self):
        cache = DataCache()
        assert cache.hit_rate == 0.0

    def test_hit_rate_100_percent_all_hits(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        cache.put("key", "value")
        for _ in range(5):
            cache.get("key")
        assert cache.hit_rate == 1.0

    def test_hit_rate_0_percent_all_misses(self):
        cache = DataCache()
        for _ in range(5):
            cache.get("missing")
        assert cache.hit_rate == 0.0

    def test_hit_rate_50_percent(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        cache.put("key", "value")
        cache.get("key")       # hit
        cache.get("missing")   # miss
        assert cache.hit_rate == 0.5

    def test_stats_returns_correct_dict(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.get("a")  # hit
        cache.get("c")  # miss
        stats = cache.stats()
        assert stats["size"] == 2
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["hit_rate"] == 0.5

    def test_stats_hit_rate_rounded_to_4_decimals(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        cache.put("key", "value")
        # 1 hit, 2 misses => 1/3 = 0.3333...
        cache.get("key")
        cache.get("miss1")
        cache.get("miss2")
        stats = cache.stats()
        assert stats["hit_rate"] == round(1 / 3, 4)


# ---------------------------------------------------------------------------
# DataCache – invalidate
# ---------------------------------------------------------------------------

class TestDataCacheInvalidate:
    def test_invalidate_single_key(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        cache.put("key", "value")
        result = cache.invalidate("key")
        assert result is True  # key existed
        assert cache.get("key") is None

    def test_invalidate_nonexistent_key(self):
        cache = DataCache()
        result = cache.invalidate("nonexistent")
        assert result is False  # key did not exist

    def test_invalidate_all_keys(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("c", 3)
        count = cache.invalidate()
        assert count == 3
        assert cache.size == 0
        assert cache.get("a") is None
        assert cache.get("b") is None
        assert cache.get("c") is None

    def test_invalidate_all_on_empty_cache(self):
        cache = DataCache()
        count = cache.invalidate()
        assert count == 0

    def test_invalidate_single_key_preserves_others(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.invalidate("a")
        assert cache.get("a") is None
        assert cache.get("b") == 2


# ---------------------------------------------------------------------------
# DataCache – thread safety
# ---------------------------------------------------------------------------

class TestDataCacheThreadSafety:
    def test_concurrent_puts_dont_corrupt_cache(self):
        cache = DataCache(max_items=1000, ttl_seconds=60)
        errors = []

        def worker(start):
            try:
                for i in range(100):
                    cache.put(f"key-{start}-{i}", i)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Errors during concurrent puts: {errors}"
        assert cache.size <= 1000

    def test_concurrent_gets_and_puts(self):
        cache = DataCache(max_items=500, ttl_seconds=60)
        errors = []

        def putter():
            try:
                for i in range(200):
                    cache.put(f"key-{i}", i)
                    time.sleep(0.001)
            except Exception as e:
                errors.append(e)

        def getter():
            try:
                for i in range(200):
                    cache.get(f"key-{i}")
                    time.sleep(0.001)
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=putter),
            threading.Thread(target=getter),
            threading.Thread(target=putter),
            threading.Thread(target=getter),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Errors during concurrent access: {errors}"

    def test_concurrent_puts_respect_capacity(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        threads = []

        def worker(start):
            for i in range(50):
                cache.put(f"key-{start}-{i}", i)

        for t in range(10):
            threads.append(threading.Thread(target=worker, args=(t,)))
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert cache.size <= 10

    def test_stats_thread_safe(self):
        cache = DataCache(max_items=100, ttl_seconds=60)
        errors = []

        def putter():
            try:
                for i in range(100):
                    cache.put(f"key-{i}", i)
            except Exception as e:
                errors.append(e)

        def stats_reader():
            try:
                for _ in range(100):
                    cache.stats()
            except Exception as e:
                errors.append(e)

        t1 = threading.Thread(target=putter)
        t2 = threading.Thread(target=stats_reader)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert not errors, f"Errors during stats access: {errors}"


# ---------------------------------------------------------------------------
# make_cache_key
# ---------------------------------------------------------------------------

class TestMakeCacheKey:
    def test_consistent_keys_for_same_inputs(self):
        key1 = make_cache_key("func1", a=1, b=2)
        key2 = make_cache_key("func1", a=1, b=2)
        assert key1 == key2

    def test_different_keys_for_different_func_names(self):
        key1 = make_cache_key("func1", a=1)
        key2 = make_cache_key("func2", a=1)
        assert key1 != key2

    def test_different_keys_for_different_kwargs(self):
        key1 = make_cache_key("func", a=1)
        key2 = make_cache_key("func", a=2)
        assert key1 != key2

    def test_key_order_independence(self):
        """kwargs passed in different order should produce the same key."""
        key1 = make_cache_key("func", a=1, b=2, c=3)
        key2 = make_cache_key("func", c=3, a=1, b=2)
        assert key1 == key2

    def test_key_prefix(self):
        key = make_cache_key("func", a=1)
        assert key.startswith("data:")

    def test_key_length(self):
        key = make_cache_key("func", a=1)
        # "data:" (5) + 16 hex chars = 21
        assert len(key) == 21

    def test_key_contains_hex_chars(self):
        key = make_cache_key("func", a=1, b="test")
        hex_part = key.split("data:")[1]
        assert all(c in "0123456789abcdef" for c in hex_part)

    def test_skips_dataframe_in_key(self):
        df1 = pd.DataFrame({"x": [1, 2]})
        df2 = pd.DataFrame({"x": [99, 99]})
        # DataFrames should be skipped, so keys should be identical
        key1 = make_cache_key("func", df=df1)
        key2 = make_cache_key("func", df=df2)
        assert key1 == key2

    def test_list_sorted_in_key(self):
        key1 = make_cache_key("func", items=["c", "a", "b"])
        key2 = make_cache_key("func", items=["a", "b", "c"])
        assert key1 == key2

    def test_empty_list(self):
        key1 = make_cache_key("func", items=[])
        key2 = make_cache_key("func", items=[])
        assert key1 == key2

    def test_no_kwargs(self):
        key = make_cache_key("func")
        assert key.startswith("data:")

    def test_various_value_types(self):
        """Key generation should handle strings, ints, floats, bools."""
        key1 = make_cache_key("func", s="hello", i=42, f=3.14, b=True)
        key2 = make_cache_key("func", s="hello", i=42, f=3.14, b=True)
        assert key1 == key2

    def test_none_value(self):
        key1 = make_cache_key("func", a=None)
        key2 = make_cache_key("func", a=None)
        assert key1 == key2

    def test_key_collision_resistance(self):
        """Different inputs should produce different keys."""
        keys = set()
        for i in range(100):
            key = make_cache_key("func", param=f"value_{i}")
            keys.add(key)
        assert len(keys) == 100, "Key collision detected!"

    def test_tuple_vs_list_same_key(self):
        """Lists are converted to tuples in the key, so same elements
        should produce the same key regardless of original type."""
        key1 = make_cache_key("func", items=["a", "b"])
        # The function converts lists to tuples internally
        assert key1 == make_cache_key("func", items=["b", "a"])  # sorted


# ---------------------------------------------------------------------------
# cached_fetch decorator
# ---------------------------------------------------------------------------

class TestCachedFetch:
    def test_caches_result_on_first_call(self):
        call_count = 0

        @cached_fetch
        def expensive_func(x):
            nonlocal call_count
            call_count += 1
            return x * 2

        result1 = expensive_func(x=5)
        result2 = expensive_func(x=5)
        assert result1 == 10
        assert result2 == 10
        assert call_count == 1, "Function should only be called once due to caching"

    def test_different_kwargs_bypass_cache(self):
        call_count = 0

        @cached_fetch
        def func(x):
            nonlocal call_count
            call_count += 1
            return x

        func(x=1)
        func(x=2)
        assert call_count == 2, "Different kwargs should not share cache"

    def test_returns_none_when_func_returns_none(self):
        @cached_fetch
        def func_returns_none():
            return None

        result = func_returns_none()
        assert result is None

    def test_does_not_cache_none_result(self):
        """None results should not be cached, so if the function later
        returns a value, it should be returned."""
        call_count = 0

        @cached_fetch
        def func_sometimes_none(x):
            nonlocal call_count
            call_count += 1
            if x == 1:
                return None
            return x * 10

        assert func_sometimes_none(x=1) is None
        assert call_count == 1
        # Second call with x=1 should call the function again (not cached)
        assert func_sometimes_none(x=1) is None
        assert call_count == 2

    def test_does_not_cache_empty_dataframe(self):
        call_count = 0

        @cached_fetch
        def func_empty_df(x):
            nonlocal call_count
            call_count += 1
            if x == 1:
                return pd.DataFrame()  # empty
            return pd.DataFrame({"a": [1, 2]})

        func_empty_df(x=1)
        func_empty_df(x=1)
        assert call_count == 2, "Empty DataFrame should not be cached"

    def test_caches_non_empty_dataframe(self):
        call_count = 0

        @cached_fetch
        def func_df(x):
            nonlocal call_count
            call_count += 1
            return pd.DataFrame({"a": [1, 2]})

        func_df(x=1)
        func_df(x=1)
        assert call_count == 1, "Non-empty DataFrame should be cached"

    def test_returns_copy_of_cached_dataframe(self):
        """Cached DataFrames should be returned as copies to prevent
        mutation of the cached value."""

        @cached_fetch
        def func_df():
            return pd.DataFrame({"a": [1, 2], "b": [3, 4]})

        df1 = func_df()
        df2 = func_df()
        # They should be equal but not the same object
        assert df1 is not df2
        pd.testing.assert_frame_equal(df1, df2)

        # Mutating df1 should not affect df2
        df1.iloc[0, 0] = 999
        assert df2.iloc[0, 0] == 1

    def test_non_dataframe_not_copied(self):
        """Non-DataFrame values should be returned as-is (not copied)."""
        original_list = [1, 2, 3]

        @cached_fetch
        def func_list():
            return original_list

        result1 = func_list()
        result2 = func_list()
        assert result1 is result2, "Non-DataFrame values should be the same object"

    def test_ttl_expiration_with_decorator(self):
        call_count = 0

        @cached_fetch
        def func_with_ttl(x):
            nonlocal call_count
            call_count += 1
            return x

        # Use the global cache but set a very short TTL
        global_cache = get_data_cache()
        original_ttl = global_cache.ttl_seconds
        global_cache.ttl_seconds = 1

        try:
            func_with_ttl(x=42)
            assert call_count == 1
            func_with_ttl(x=42)
            assert call_count == 1  # cached

            time.sleep(1.1)
            func_with_ttl(x=42)
            assert call_count == 2  # expired, called again
        finally:
            global_cache.ttl_seconds = original_ttl
            # Clean up the key
            global_cache.invalidate()

    def test_decorator_passes_args_correctly(self):
        @cached_fetch
        def func_positional(a, b):
            return a + b

        # Note: decorator only uses kwargs for cache key,
        # positional args are passed through to the function
        result = func_positional(3, 4)
        assert result == 7

    def test_decorator_with_multiple_kwargs(self):
        call_count = 0

        @cached_fetch
        def complex_func(a, b, c, d):
            nonlocal call_count
            call_count += 1
            return a + b + c + d

        result1 = complex_func(a=1, b=2, c=3, d=4)
        result2 = complex_func(a=1, b=2, c=3, d=4)
        result3 = complex_func(a=1, b=2, c=3, d=5)

        assert result1 == 10
        assert result2 == 10
        assert result3 == 11
        assert call_count == 2  # two distinct cache keys


# ---------------------------------------------------------------------------
# get_data_cache / global cache
# ---------------------------------------------------------------------------

class TestGlobalCache:
    def test_get_data_cache_returns_singleton(self):
        cache1 = get_data_cache()
        cache2 = get_data_cache()
        assert cache1 is cache2

    def test_global_cache_default_settings(self):
        cache = get_data_cache()
        assert cache.max_items == 2000
        assert cache.ttl_seconds == 7200

    def test_global_cache_is_datacache_instance(self):
        assert isinstance(get_data_cache(), DataCache)


# ---------------------------------------------------------------------------
# Edge cases and integration
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_put_none_value(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        cache.put("key", None)
        # get returns None for both missing keys and None values,
        # but the key should still exist in the cache
        assert cache.get("key") is None
        assert "key" in cache._cache

    def test_put_empty_string(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        cache.put("key", "")
        assert cache.get("key") == ""

    def test_put_zero(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        cache.put("key", 0)
        assert cache.get("key") == 0

    def test_put_false(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        cache.put("key", False)
        assert cache.get("key") is False

    def test_put_empty_list(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        cache.put("key", [])
        assert cache.get("key") == []

    def test_put_empty_dict(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        cache.put("key", {})
        assert cache.get("key") == {}

    def test_put_empty_dataframe(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        df = pd.DataFrame()
        cache.put("key", df)
        result = cache.get("key")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_rapid_put_get_cycle(self):
        cache = DataCache(max_items=100, ttl_seconds=60)
        for i in range(1000):
            cache.put(f"key-{i}", i)
        for i in range(1000):
            if i < 900:
                # First 900 were evicted
                assert cache.get(f"key-{i}") is None
            else:
                assert cache.get(f"key-{i}") == i

    def test_cache_key_with_special_characters(self):
        key = make_cache_key("func", path="/some/path?query=1&foo=bar")
        assert key.startswith("data:")

    def test_cache_key_with_unicode(self):
        key1 = make_cache_key("func", name="测试")
        key2 = make_cache_key("func", name="测试")
        assert key1 == key2

    def test_large_value(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        large_list = list(range(100000))
        cache.put("large", large_list)
        assert cache.get("large") == large_list

    def test_nested_dict_value(self):
        cache = DataCache(max_items=10, ttl_seconds=60)
        nested = {"a": {"b": {"c": [1, 2, {"d": "e"}]}}}
        cache.put("nested", nested)
        assert cache.get("nested") == nested

    def test_invalidate_during_iteration(self):
        """Ensure invalidate works even when cache is being accessed."""
        cache = DataCache(max_items=10, ttl_seconds=60)
        for i in range(10):
            cache.put(f"key-{i}", i)
        # Invalidate all while accessing
        count = cache.invalidate()
        assert count == 10
        assert cache.size == 0

    def test_eviction_then_new_insert(self):
        cache = DataCache(max_items=2, ttl_seconds=60)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("c", 3)  # evicts a
        assert cache.get("a") is None
        assert cache.get("b") == 2
        assert cache.get("c") == 3
        cache.put("d", 4)  # evicts b
        assert cache.get("b") is None
        assert cache.get("c") == 3
        assert cache.get("d") == 4

    def test_get_does_not_update_timestamp(self):
        """A get operation should not refresh the TTL timestamp.
        Items should still expire based on their original put time."""
        cache = DataCache(max_items=10, ttl_seconds=1)
        cache.put("key", "value")
        time.sleep(0.6)
        cache.get("key")  # should not refresh TTL
        time.sleep(0.6)  # total > 1s from original put
        assert cache.get("key") is None
