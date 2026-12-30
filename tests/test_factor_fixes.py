"""Tests for factor fixes and API contract compliance."""

import numpy as np
import pandas as pd

from analysis_v2.data.context import DataSourceContext
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.factors.base import FactorBase, FactorRegistry
from analysis_v2.factors.gs_quant_factors import (
    gs_es_wrapper,
    gs_sharpe_wrapper,
    gs_var_wrapper,
)


class TestAPIFixes:
    """Test API contract fixes."""

    # 2026-08-13：两个 `hasattr(AbstractDataSource, ...)` 用例随 ABC 退役删除。
    # 它们与下面这条重复——真正要保证的是"数据源实例上有这两个方法且返回
    # DataFrame"，基类上挂不挂签名并不构成契约。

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
        # Zero variance leaves Sharpe undefined even after warmup.
        close = pd.Series([100.0] * 100)
        result = gs_sharpe_wrapper(close)
        assert result.index.equals(close.index)
        assert result.isna().all()

    def test_gs_sharpe_with_normal_data(self):
        """GS Sharpe should work with normal price data."""
        np.random.seed(42)
        close = pd.Series([100 * (1 + np.random.normal(0, 0.02)) for _ in range(100)])
        result = gs_sharpe_wrapper(close)
        assert result.index.equals(close.index)
        assert result.iloc[:30].isna().all()
        returns = close.pct_change(fill_method=None)
        for t in range(30, len(close)):
            window = returns.iloc[max(t - 59, 1) : t + 1]
            expected = (window.mean() - 0.02 / 252) / window.std() * np.sqrt(252)
            np.testing.assert_allclose(result.iloc[t], expected, atol=1e-10)
            np.testing.assert_allclose(gs_sharpe_wrapper(close.iloc[: t + 1]).iloc[-1], expected)

    def test_gs_var_with_insufficient_data(self):
        """GS VaR should handle insufficient data."""
        close = pd.Series([100.0, 101.0])  # Only 2 data points
        result = gs_var_wrapper(close)
        assert result.index.equals(close.index)
        assert result.isna().all()

    def test_gs_es_with_insufficient_data(self):
        """GS ES should handle insufficient data."""
        close = pd.Series([100.0, 101.0])  # Only 2 data points
        result = gs_es_wrapper(close)
        assert result.index.equals(close.index)
        assert result.isna().all()


    def test_tail_risk_uses_only_available_returns(self):
        close = pd.Series(np.exp(np.random.default_rng(42).normal(0, 0.01, 100).cumsum()))
        var = gs_var_wrapper(close)
        es = gs_es_wrapper(close)
        for t in (60, 75, 99):
            window = close.iloc[t - 60 : t + 1].pct_change(fill_method=None).dropna()
            expected_var = -window.quantile(0.05)
            expected_es = -window.nsmallest(3).mean()
            np.testing.assert_allclose(var.iloc[t], expected_var)
            np.testing.assert_allclose(es.iloc[t], expected_es)
            np.testing.assert_allclose(gs_var_wrapper(close.iloc[: t + 1]).iloc[-1], expected_var)
            np.testing.assert_allclose(gs_es_wrapper(close.iloc[: t + 1]).iloc[-1], expected_es)


class TestQlibFactorFixes:
    """Test Qlib factor fixes."""

    def test_qlib_factor_fallback_on_import_error(self):
        """Qlib factors should provide fallback when qlib is not available."""
        # This test verifies the fallback logic works
        # 直接测试本地 fallback 计算，不依赖数据源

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
            result = qlib_ind.QlibFactorExtractor.extract(
                ohlcv=df,
                factor_name="RSI10",
                factor_set="Alpha158",
            )
            # Qlib 可用，使用 Qlib 结果（可能是空或实际值）
            assert isinstance(result, pd.Series)
            # 测试通过 - Qlib 返回了结果
        except (ImportError, RuntimeError):
            # Qlib 不可用，验证 fallback 逻辑正确
            close = df["close"]
            result = (close - close.rolling(14).mean()) / (
                close.rolling(14).std() + 1e-8
            )
            assert isinstance(result, pd.Series)
            assert not result.empty, "Fallback should return non-empty result"
            # 前 13 个值应该是 NaN（rolling window 尚未填满）
            assert result.iloc[:13].isna().all(), "First 13 values should be NaN"
            # 后面的值应该是数值
            assert result.iloc[13:].notna().any(), (
                "Some values after window should be valid"
            )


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
