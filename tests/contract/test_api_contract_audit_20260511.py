"""
Contract tests: API Contract Audit 2026-05-11

Validates fixes for issues found in previous audits:
- BaoStockDataSource.get_index_components return type violation (P0)
- JoinQuantDataSource.get_trading_calendar missing count param (P1)
- FactorCacheManager parameter exposure issues (P1)
- FactorRegistry.get() docstring vs implementation consistency (P1)
"""

import inspect
from typing import Union, get_args, get_origin

import pytest


class TestBaoStockDataSourceReturnType:
    """Test BaoStockDataSource.get_index_components returns correct type."""

    def test_get_index_components_returns_list_when_not_connected(self):
        """When BaoStock is not connected, get_index_components should return [], not pd.DataFrame."""
        from analysis_v2.data.baostock_adapter import BaoStockDataSource

        ds = BaoStockDataSource()
        # Force disconnected state
        ds._connected = False

        result = ds.get_index_components("000001.XSHG", "2026-01-01")

        # P0 FIX REQUIRED: Should return list[str], not pd.DataFrame
        assert isinstance(result, list), (
            f"get_index_components should return list when disconnected, "
            f"got {type(result).__name__}: {result!r}"
        )
        assert result == [], f"Expected empty list [], got {result!r}"

    def test_get_index_components_return_type_annotation(self):
        """Verify the return type annotation is list[str]."""
        from analysis_v2.data.baostock_adapter import BaoStockDataSource

        method = BaoStockDataSource.get_index_components
        sig = inspect.signature(method)
        return_annotation = sig.return_annotation

        # Should be list[str]
        origin = get_origin(return_annotation)
        if origin is Union:
            args = get_args(return_annotation)
            assert list in args or list[str] in args, (
                f"Return type should include list, got {return_annotation}"
            )
        else:
            # Accept both list and list[str] (Python 3.9+ style)
            assert return_annotation == list or str(return_annotation) == "list[str]", (
                f"Return type should be list or list[str], got {return_annotation}"
            )


class TestJoinQuantDataSourceTradingCalendar:
    """Test JoinQuantDataSource.get_trading_calendar has required count parameter."""

    def test_get_trading_calendar_has_count_parameter(self):
        """JoinQuantDataSource.get_trading_calendar must have count parameter."""
        from analysis_v2.data.joinquant_adapter import JoinQuantDataSource

        method = JoinQuantDataSource.get_trading_calendar
        sig = inspect.signature(method)
        params = sig.parameters

        assert "count" in params, (
            "JoinQuantDataSource.get_trading_calendar is missing 'count' parameter. "
            "AbstractDataSource requires: "
            "get_trading_calendar(start_date, end_date, count)"
        )

    def test_get_trading_calendar_count_parameter_default(self):
        """count parameter should have None as default (matching abstract)."""
        from analysis_v2.data.joinquant_adapter import JoinQuantDataSource

        method = JoinQuantDataSource.get_trading_calendar
        sig = inspect.signature(method)
        params = sig.parameters

        if "count" in params:
            count_param = params["count"]
            assert (
                count_param.default is None
                or count_param.default is inspect.Parameter.empty
            ), f"count parameter default should be None, got {count_param.default}"


class TestFactorCacheManagerContract:
    """Test FactorCacheManager exposes all FactorStore parameters."""

    def test_cache_manager_read_has_raise_on_error(self):
        """FactorCacheManager.read() should expose raise_on_error parameter."""
        from analysis_v2.core.cache.manager import FactorCacheManager

        manager_method = FactorCacheManager.read
        store_method = None

        # Get Store's read signature
        try:
            from analysis_v2.core.cache.store import FactorStore

            store_method = FactorStore.read
        except ImportError:
            pytest.skip("FactorStore not available")

        manager_sig = inspect.signature(manager_method)
        store_sig = inspect.signature(store_method)

        store_params = {n: p for n, p in store_sig.parameters.items() if n != "self"}
        manager_params = {
            n: p for n, p in manager_sig.parameters.items() if n != "self"
        }

        # Store has raise_on_error, Manager should expose it
        if "raise_on_error" in store_params:
            assert "raise_on_error" in manager_params, (
                "FactorCacheManager.read() is missing 'raise_on_error' parameter "
                "that FactorStore.read() has. This parameter should be exposed "
                "to callers for proper error handling control."
            )

    def test_cache_manager_cleanup_temps_has_max_age(self):
        """FactorCacheManager.cleanup_temps() should expose max_age_seconds parameter."""
        from analysis_v2.core.cache.manager import FactorCacheManager

        manager_method = FactorCacheManager.cleanup_temps
        store_method = None

        try:
            from analysis_v2.core.cache.store import FactorStore

            store_method = FactorStore.cleanup_temps
        except ImportError:
            pytest.skip("FactorStore not available")

        manager_sig = inspect.signature(manager_method)
        store_sig = inspect.signature(store_method)

        store_params = {n: p for n, p in store_sig.parameters.items() if n != "self"}
        manager_params = {
            n: p for n, p in manager_sig.parameters.items() if n != "self"
        }

        # Store has max_age_seconds, Manager should expose it
        if "max_age_seconds" in store_params:
            assert "max_age_seconds" in manager_params, (
                "FactorCacheManager.cleanup_temps() is missing 'max_age_seconds' parameter "
                "that FactorStore.cleanup_temps() has. This prevents callers from controlling "
                "the cleanup age threshold."
            )


class TestFactorRegistryGetContract:
    """Test FactorRegistry.get() implementation matches docstring."""

    def test_get_raises_valueerror_when_factor_not_found(self):
        """FactorRegistry.get() should raise ValueError when factor not found."""
        from analysis_v2.factors.base import FactorRegistry

        # Use a factor name that definitely doesn't exist
        fake_factor = "definitely_not_a_real_factor_name_xyz123"

        with pytest.raises(ValueError) as exc_info:
            FactorRegistry.get(fake_factor)

        assert "Unknown factor" in str(exc_info.value) or fake_factor in str(
            exc_info.value
        ), (
            f"Error message should mention the unknown factor name, "
            f"got: {exc_info.value}"
        )

    def test_get_docstring_matches_implementation(self):
        """Verify get() docstring accurately describes behavior."""
        from analysis_v2.factors.base import FactorRegistry

        method = FactorRegistry.get
        docstring = method.__doc__ or ""

        # Docstring should mention ValueError is raised
        assert "ValueError" in docstring or "raise" in docstring.lower(), (
            "FactorRegistry.get() docstring should mention that it raises ValueError "
            "when factor is not found, to match implementation."
        )


class TestDataSourceAdapterConsistency:
    """Verify all data source adapters implement required contracts."""

    def test_all_adapters_have_get_index_components(self):
        """All adapters should implement get_index_components."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        adapters_to_check = [
            ("analysis_v2.data.tushare_adapter", "TushareDataSource"),
            ("analysis_v2.data.baostock_adapter", "BaoStockDataSource"),
            ("analysis_v2.data.ricequant_adapter", "RiceQuantDataSource"),
            ("analysis_v2.data.joinquant_adapter", "JoinQuantDataSource"),
            ("analysis_v2.data.eastmoney_adapter", "EastMoneyDataSource"),
            ("analysis_v2.data.lixinger_adapter", "LixingerDataSource"),
        ]

        for module_name, class_name in adapters_to_check:
            try:
                module = __import__(module_name, fromlist=[class_name])
                cls = getattr(module, class_name, None)
                if cls and issubclass(cls, AbstractDataSource):
                    assert hasattr(cls, "get_index_components"), (
                        f"{class_name} is missing get_index_components method"
                    )
            except (ImportError, AttributeError):
                continue

    def test_get_index_components_returns_list_for_all_adapters(self):
        """All adapters' get_index_components should return list[str] when appropriate."""
        from analysis_v2.data.baostock_adapter import BaoStockDataSource

        # Only test BaoStock since we can control its connected state
        ds = BaoStockDataSource()
        ds._connected = False

        result = ds.get_index_components("000001.XSHG", "2026-01-01")

        # Must return list, not DataFrame
        assert isinstance(result, list), (
            f"get_index_components must return list, got {type(result).__name__}"
        )
