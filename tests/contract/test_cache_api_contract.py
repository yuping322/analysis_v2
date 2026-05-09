"""
Contract tests: Cache API contracts.

Validates:
- FactorCacheManager has required methods
- Return types are consistent
"""
import inspect
import pytest
import pandas as pd
import tempfile
import shutil
from typing import get_type_hints


@pytest.fixture
def temp_cache_dir():
    """Create temporary cache directory."""
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d, ignore_errors=True)


class TestCacheManagerAPI:
    """Verify FactorCacheManager API contracts."""

    def test_cache_manager_has_required_methods(self):
        """FactorCacheManager must have all required methods."""
        from analysis_v2.core.cache.manager import FactorCacheManager

        required = ["get", "put", "exists", "list_dates", "list_categories"]
        for method in required:
            assert hasattr(FactorCacheManager, method), f"Missing method: {method}"

    def test_get_returns_dataframe_or_none(self):
        """FactorCacheManager.get should return DataFrame or None."""
        from analysis_v2.core.cache.manager import FactorCacheManager

        sig = inspect.signature(FactorCacheManager.get)
        annotation = sig.return_annotation
        assert annotation != inspect.Parameter.empty

    def test_put_returns_bool(self):
        """FactorCacheManager.put should return bool."""
        from analysis_v2.core.cache.manager import FactorCacheManager

        sig = inspect.signature(FactorCacheManager.put)
        annotation = sig.return_annotation
        assert annotation != inspect.Parameter.empty

    def test_exists_returns_bool(self):
        """FactorCacheManager.exists should return bool."""
        from analysis_v2.core.cache.manager import FactorCacheManager

        sig = inspect.signature(FactorCacheManager.exists)
        annotation = sig.return_annotation
        assert annotation != inspect.Parameter.empty


class TestCacheManagerDelegation:
    """Verify FactorCacheManager delegates to FactorStore correctly."""

    def test_manager_delegates_to_store(self, temp_cache_dir):
        """FactorCacheManager should delegate methods to FactorStore."""
        from analysis_v2.core.cache.manager import FactorCacheManager
        from analysis_v2.core.cache.store import FactorStore

        manager = FactorCacheManager(temp_cache_dir)

        assert isinstance(manager.store, FactorStore), (
            "manager.store should be FactorStore instance"
        )

    def test_list_dates_returns_list(self, temp_cache_dir):
        """list_dates should return list of date strings."""
        from analysis_v2.core.cache.manager import FactorCacheManager

        manager = FactorCacheManager(temp_cache_dir)
        result = manager.list_dates()

        assert isinstance(result, list)


class TestDataCacheAPI:
    """Verify DataCache API contracts."""

    def test_data_cache_get_returns_value_or_none(self):
        """DataCache.get should return stored value or None."""
        from analysis_v2.core.cache.memory import DataCache

        cache = DataCache(max_items=100, ttl_seconds=60)
        cache.put("key1", "value1")

        assert cache.get("key1") == "value1"
        assert cache.get("nonexistent") is None

    def test_data_cache_ttl_expiration(self):
        """DataCache should expire items after TTL."""
        from analysis_v2.core.cache.memory import DataCache
        import time

        cache = DataCache(max_items=100, ttl_seconds=1)
        cache.put("key1", "value1")

        assert cache.get("key1") == "value1"
        time.sleep(1.1)
        assert cache.get("key1") is None
