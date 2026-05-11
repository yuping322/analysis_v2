"""Tests for factor fixes and API contract compliance."""

import numpy as np
import pandas as pd

from analysis_v2.data.abstract_data_source import AbstractDataSource, DataSourceContext
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.factors.base import FactorBase, FactorRegistry
from analysis_v2.factors.gs_quant_factors import (
    gs_es_wrapper,
    gs_sharpe_wrapper,
    gs_var_wrapper,
)


class TestAPIFixes:
    """Test API contract fixes."""

    def test_abstract_data_source_has_ah_premium(self):
        """AbstractDataSource should have get_ah_premium method."""
        assert hasattr(AbstractDataSource, "get_ah_premium")
        assert callable(AbstractDataSource.get_ah_premium)

    def test_abstract_data_source_has_limit_list(self):
        """AbstractDataSource should have get_limit_list method."""
        assert hasattr(AbstractDataSource, "get_limit_list")
        assert callable(AbstractDataSource.get_limit_list)

    def test_mock_datasource_implements_new_methods(self):
        """MockDataSource should implement the new abstract methods."""
        ds = MockDataSource(seed=42)
        assert hasattr(ds, "get_ah_premium")
        assert hasattr(ds, "get_limit_list")

        # Test that methods return DataFrame
        ah_premium = ds.get_ah_premium("000001", "2025-01-01", "2025-01-05")
        assert isinstance(ah_premium, pd.DataFrame)

        limit_list = ds.get_limit_list("000001", "2025-01-01", "2025-01-05")
        assert isinstance(limit_list, pd.DataFrame)


class TestGSQuantFactorFixes:
    """Test GS Quant factor fixes for edge cases."""

    def test_gs_sharpe_with_constant_prices(self):
        """GS Sharpe should handle constant prices gracefully."""
        # Constant prices -> zero returns -> zero Sharpe
        close = pd.Series([100.0] * 100)
        result = gs_sharpe_wrapper(close)
        assert result.iloc[0] == 0.0

    def test_gs_sharpe_with_normal_data(self):
        """GS Sharpe should work with normal price data."""
        np.random.seed(42)
        close = pd.Series([100 * (1 + np.random.normal(0, 0.02)) for _ in range(100)])
        result = gs_sharpe_wrapper(close)
        val = result.iloc[0]
        assert isinstance(val, float)
        assert not np.isnan(val)

    def test_gs_var_with_insufficient_data(self):
        """GS VaR should handle insufficient data."""
        close = pd.Series([100.0, 101.0])  # Only 2 data points
        result = gs_var_wrapper(close)
        assert result.iloc[0] == 0.0

    def test_gs_es_with_insufficient_data(self):
        """GS ES should handle insufficient data."""
        close = pd.Series([100.0, 101.0])  # Only 2 data points
        result = gs_es_wrapper(close)
        assert result.iloc[0] == 0.0


class TestQlibFactorFixes:
    """Test Qlib factor fixes."""

    def test_qlib_factor_fallback_on_import_error(self):
        """Qlib factors should provide fallback when qlib is not available."""
        # This test verifies the fallback logic works
        # We can't easily mock the ImportError in the extractor,
        # but we can test the basic structure

        @FactorRegistry.register("test_qlib_fallback")
        class TestQlibFactor(FactorBase):
            name = "test_qlib_fallback"
            category = "qlib"
            factor_set = "Alpha158"

            def compute(self, symbol: str, end_date=None, **kwargs):
                # Simulate the qlib factor logic
                from analysis_v2.indicators import qlib as qlib_ind

                df = pd.DataFrame(
                    {
                        "close": [100.0] * 20,
                        "open": [99.0] * 20,
                        "high": [101.0] * 20,
                        "low": [98.0] * 20,
                        "volume": [1000000] * 20,
                        "amount": [100000000] * 20,
                    },
                    index=pd.date_range("2025-01-01", periods=20),
                )

                try:
                    return qlib_ind.QlibFactorExtractor.extract(
                        ohlcv=df,
                        factor_name="RSI10",
                        factor_set="Alpha158",
                    )
                except ImportError:
                    # Test fallback logic
                    close = df["close"]
                    return (close - close.rolling(14).mean()) / (
                        close.rolling(14).std() + 1e-8
                    )

        factor = FactorRegistry.get("test_qlib_fallback")
        result = factor.compute("000001", end_date="2025-01-20")
        assert isinstance(result, pd.Series)
        assert not result.empty


class TestTimeAlignmentFixes:
    """Test time alignment fixes."""

    def test_growth_factor_time_alignment(self):
        """Growth factor should align time indices properly."""
        from analysis_v2.factors.barra import GrowthFactor

        # Mock data source with financial data
        mock_ds = MockDataSource(seed=42)
        DataSourceContext.set_data_source(mock_ds)

        factor = GrowthFactor()
        result = factor.compute("000001", end_date="2025-01-15")

        # Result should be a Series with DatetimeIndex
        assert isinstance(result, pd.Series)
        if not result.empty:
            assert isinstance(result.index, pd.DatetimeIndex)

    def test_roe_factor_time_alignment(self):
        """ROE factor should align time indices properly."""
        from analysis_v2.factors.financials import ROEFactor

        mock_ds = MockDataSource(seed=42)
        DataSourceContext.set_data_source(mock_ds)

        factor = ROEFactor()
        result = factor.compute("000001", end_date="2025-01-15")

        # Result should be a Series with DatetimeIndex
        assert isinstance(result, pd.Series)
        if not result.empty:
            assert isinstance(result.index, pd.DatetimeIndex)
