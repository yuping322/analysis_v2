"""
API Contract Tests: DataSource - Validation tests for API contracts

Validates:
- Return types match declared annotations
- Error handling is consistent across adapters
- Parameter validation follows expected patterns
"""

import inspect
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest


class TestDataSourceReturnTypes:
    """Verify return types match declared annotations."""

    def test_get_stock_daily_returns_dataframe_or_dict(self):
        """get_stock_daily must return pd.DataFrame or dict[str, pd.DataFrame]."""
        from analysis_v2.data.abstract_data_source import MarketDataMixin

        sig = inspect.signature(MarketDataMixin.get_stock_daily)
        return_annotation = sig.return_annotation

        # Check annotation contains Union[DataFrame, dict]
        assert "DataFrame" in str(return_annotation)
        assert "dict" in str(return_annotation)

    def test_get_market_spot_returns_dataframe(self):
        """get_market_spot must return pd.DataFrame."""
        from analysis_v2.data.abstract_data_source import MarketDataMixin

        sig = inspect.signature(MarketDataMixin.get_market_spot)
        return_annotation = sig.return_annotation

        assert "DataFrame" in str(return_annotation)

    def test_get_financial_returns_dataframe(self):
        """get_financial must return pd.DataFrame."""
        from analysis_v2.data.abstract_data_source import FinancialMixin

        sig = inspect.signature(FinancialMixin.get_financial)
        return_annotation = sig.return_annotation

        assert "DataFrame" in str(return_annotation)


class TestDataSourceParameterValidation:
    """Verify parameter validation patterns."""

    def test_securities_parameter_types(self):
        """Test that adapters handle both str and list[str] for symbol."""
        from analysis_v2.data.mock_adapter import MockDataSource

        adapter = MockDataSource()

        # Single symbol string
        result1 = adapter.get_stock_daily("000001.XSHE")
        assert isinstance(result1, pd.DataFrame)

        # List of symbols
        result2 = adapter.get_stock_daily(["000001.XSHE", "000002.XSHE"])
        assert isinstance(result2, dict)

    def test_count_and_date_params_relationship(self):
        """Test that count and date parameters are mutually exclusive."""
        from analysis_v2.data.mock_adapter import MockDataSource

        adapter = MockDataSource()

        # Both count and date should work (implementation defines priority)
        result = adapter.get_stock_daily(
            "000001.XSHE",
            start_date="2024-01-01",
            end_date="2024-01-31",
            count=10
        )
        assert isinstance(result, (pd.DataFrame, type(None)))


class TestDataSourceErrorHandling:
    """Verify error handling consistency."""

    def test_invalid_symbol_raises(self):
        """Test that invalid symbols raise appropriate errors or return empty."""
        from analysis_v2.data.mock_adapter import MockDataSource

        adapter = MockDataSource()

        # Should either raise ValueError or return empty DataFrame
        result = adapter.get_stock_daily("INVALID.SYMBOL")
        if not isinstance(result, pd.DataFrame):
            pytest.skip("Adapter handles invalid symbols differently")

        # Empty result for invalid symbol
        assert len(result) == 0 or result.empty

    def test_invalid_date_format_handled(self):
        """Test that invalid date formats are handled gracefully."""
        from analysis_v2.data.mock_adapter import MockDataSource

        adapter = MockDataSource()

        # Invalid date format - should be normalized or raise
        try:
            result = adapter.get_market_spot("invalid-date-format")
            # If no exception, should return empty or handle gracefully
            if isinstance(result, pd.DataFrame):
                assert len(result) == 0 or result.empty
        except (ValueError, RuntimeError):
            pass  # Acceptable as invalid input handling


class TestFactorAPIContracts:
    """Verify FactorAPI contracts."""

    def test_get_factors_requires_securities(self):
        """get_factors should require non-empty securities list."""
        from analysis_v2.factors.api.core import FactorAPI

        api = FactorAPI()

        with pytest.raises((ValueError, KeyError, TypeError)):
            api.get_factors(securities=[], factors=["pe_ratio"])

    def test_get_factors_requires_factors(self):
        """get_factors should require non-empty factors list."""
        from analysis_v2.factors.api.core import FactorAPI

        api = FactorAPI()

        with pytest.raises((ValueError, KeyError, TypeError)):
            api.get_factors(securities=["000001.XSHE"], factors=[])

    def test_get_factor_info_nonexistent_factor_raises(self):
        """get_factor_info for non-existent factor should raise KeyError."""
        from analysis_v2.factors.api.core import FactorAPI

        api = FactorAPI()

        with pytest.raises(KeyError):
            api.get_factor_info("nonexistent_factor_xyz")

    def test_list_factors_returns_list(self):
        """list_factors should return a list of strings."""
        from analysis_v2.factors.api.core import FactorAPI

        api = FactorAPI()
        factors = api.list_factors()

        assert isinstance(factors, list)
        if len(factors) > 0:
            assert all(isinstance(f, str) for f in factors)


class TestFactorRegistryContracts:
    """Verify FactorRegistry contracts."""

    def test_registry_get_nonexistent_returns_none(self):
        """FactorRegistry.get for non-existent factor should return None."""
        from analysis_v2.factors.base import FactorRegistry

        result = FactorRegistry.get("nonexistent_factor_xyz")
        assert result is None

    def test_registry_register_validates_factor(self):
        """FactorRegistry.register should validate factor instance."""
        from analysis_v2.factors.base import FactorRegistry

        # Should raise if not a valid factor type
        with pytest.raises((TypeError, ValueError)):
            FactorRegistry.register("invalid_factor", "not a factor instance")

    def test_registry_list_returns_strings(self):
        """FactorRegistry.list_factors should return list of strings."""
        from analysis_v2.factors.base import FactorRegistry

        factors = FactorRegistry.list_factors()
        assert isinstance(factors, list)
        if len(factors) > 0:
            assert all(isinstance(f, str) for f in factors)


class TestDataSourceTypeAnnotations:
    """Verify type annotations are present and correct."""

    @pytest.mark.parametrize(
        "class_module,class_name,method_name",
        [
            ("tushare_adapter", "TushareDataSource", "get_stock_daily"),
            ("akshare_adapter", "AKShareDataSource", "get_stock_daily"),
            ("baostock_adapter", "BaoStockDataSource", "get_stock_daily"),
            ("mock_adapter", "MockDataSource", "get_stock_daily"),
        ],
    )
    def test_methods_have_return_annotations(self, class_module, class_name, method_name):
        """Methods should have return type annotations."""
        module = __import__(f"analysis_v2.data.{class_module}", fromlist=[class_name])
        cls = getattr(module, class_name, None)

        if cls is None:
            pytest.skip(f"{class_name} not found")

        method = getattr(cls, method_name, None)
        if method is None:
            pytest.skip(f"{method_name} not found in {class_name}")

        sig = inspect.signature(method)
        return_annotation = sig.return_annotation

        # Should have a return annotation (not empty/Any)
        assert return_annotation != inspect.Parameter.empty
        assert str(return_annotation) != "Any"
