"""
Edge Case Tests - sentiment.py 刁钻角度测试

测试角度选择:
    1. 类型污染 - 传入字符串而非数字列、混入 boolean 类型
    2. 除零场景 - 成交量为 0、市值为 0、分母为 0 的情况
    3. 数据缺失 - 部分列缺失（比如只有 OHLC 没有 volume）

运行方式:
    python -m pytest tests/test_edge_case_sentiment_20260502.py -v
"""
import sys
from unittest.mock import MagicMock, patch

# Mock heavy dependencies
heavy_modules = [
    'akshare', 'talib', 'talib.abstract', 'talib.stream',
    'numba', 'duckdb', 'requests', 'scipy', 'scipy.stats',
]
for mod in heavy_modules:
    if mod not in sys.modules:
        sys.modules[mod] = MagicMock()

import numpy as np
import pandas as pd
import pytest


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 1: 类型污染
#
# 测试因子在数据类型异常情况下的稳定性
# ═══════════════════════════════════════════════════════════════════════════════

class TestTypePollution:
    """Test factors with polluted data types (strings, booleans, mixed types)."""

    @staticmethod
    def _mock_ds_with_string_columns():
        """Create mock data source with string values in numeric columns."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [str(100.0 + i) for i in range(30)],  # String values
            'high': [str(102.0 + i) for i in range(30)],
            'low': [str(98.0 + i) for i in range(30)],
            'close': [str(101.0 + i) for i in range(30)],
            'volume': [str(100000.0 + i * 1000) for i in range(30)],
            'turnover_rate': [str(0.02 + i * 0.001) for i in range(30)],
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_mixed_boolean_types():
        """Create mock data source with boolean values mixed in numeric columns."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0 + i if i % 5 != 0 else True for i in range(30)],  # Mix float and bool
            'high': [102.0 + i if i % 5 != 1 else False for i in range(30)],
            'low': [98.0 + i for i in range(30)],
            'close': [101.0 + i for i in range(30)],
            'volume': [100000.0 + i * 1000 for i in range(30)],
        }, index=dates)
        return mock_ds

    def test_ar_factor_with_string_columns(self):
        """Test ARFactor with string values in OHLC columns."""
        from analysis_v2.factors.sentiment import ARFactor

        mock_ds = self._mock_ds_with_string_columns()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ARFactor()

            # Should not crash with TypeError
            try:
                result = factor.compute("SYM_STRINGS")
                assert isinstance(result, pd.Series)
            except (TypeError, ValueError) as e:
                pytest.fail(f"ARFactor crashed with string columns: {e}")

    def test_vr_factor_with_boolean_mixed(self):
        """Test VRFactor with boolean values mixed in."""
        from analysis_v2.factors.sentiment import VRFactor

        mock_ds = self._mock_ds_with_mixed_boolean_types()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = VRFactor()

            try:
                result = factor.compute("SYM_BOOL_MIX")
                assert isinstance(result, pd.Series)
            except (TypeError, ValueError) as e:
                pytest.fail(f"VRFactor crashed with boolean mixed: {e}")

    def test_turnover_factors_with_missing_turnover_column(self):
        """Test turnover factors when turnover_rate column is missing (type absence)."""
        from analysis_v2.factors.sentiment import (
            AverageTurnover20dFactor,
            AverageTurnover60dFactor,
            TurnoverVolatilityFactor
        )

        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0 + i for i in range(30)],
            'high': [102.0 + i for i in range(30)],
            'low': [98.0 + i for i in range(30)],
            'close': [101.0 + i for i in range(30)],
            'volume': [100000.0 + i * 1000 for i in range(30)],
            # No turnover_rate column here!
        }, index=dates)

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            # Test 20d turnover
            factor_20d = AverageTurnover20dFactor()
            result_20d = factor_20d.compute("SYM_NO_TURNOVER")
            assert isinstance(result_20d, pd.Series)
            assert result_20d.empty

            # Test 60d turnover
            factor_60d = AverageTurnover60dFactor()
            result_60d = factor_60d.compute("SYM_NO_TURNOVER")
            assert isinstance(result_60d, pd.Series)
            assert result_60d.empty

            # Test turnover volatility
            factor_vol = TurnoverVolatilityFactor()
            result_vol = factor_vol.compute("SYM_NO_TURNOVER")
            assert isinstance(result_vol, pd.Series)
            assert result_vol.empty


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 2: 除零场景
#
# 测试因子在分母为 0 情况下的稳定性
# ═══════════════════════════════════════════════════════════════════════════════

class TestDivisionByZero:
    """Test factors with scenarios that could cause division by zero."""

    @staticmethod
    def _mock_ds_with_zero_denominator_ar():
        """Create mock data source that causes AR denominator to be zero."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=50, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0] * 50,
            'high': [100.0] * 50,  # High == Open → ho = 0
            'low': [100.0] * 50,   # Open == Low → ol = 0
            'close': [100.0] * 50,
            'volume': [100000.0] * 50,
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_zero_denominator_vr():
        """Create mock data source that causes VR denominator to be zero."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=50, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0] * 50,
            'high': [102.0] * 50,
            'low': [98.0] * 50,
            'close': [100.0] * 50,  # Close never changes → no up/down days
            'volume': [100000.0] * 50,
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_zero_high_low_spread():
        """Create mock data source with high == low (for WVAD)."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0 + i for i in range(30)],
            'high': [100.0 + i] * 30,  # High == Low
            'low': [100.0 + i] * 30,
            'close': [101.0 + i for i in range(30)],
            'volume': [100000.0 + i * 1000 for i in range(30)],
        }, index=dates)
        return mock_ds

    def test_ar_factor_zero_denominator(self):
        """Test ARFactor when denominator could be zero."""
        from analysis_v2.factors.sentiment import ARFactor

        mock_ds = self._mock_ds_with_zero_denominator_ar()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = ARFactor()

            # Should not crash with ZeroDivisionError or inf
            try:
                result = factor.compute("SYM_ZERO_DENOM_AR")
                assert isinstance(result, pd.Series)
                # Check if result contains finite values (not inf)
                if not result.empty:
                    assert all(np.isfinite(result) | pd.isna(result))
            except ZeroDivisionError as e:
                pytest.fail(f"ARFactor crashed with zero division: {e}")

    def test_vr_factor_zero_denominator(self):
        """Test VRFactor when denominator could be zero."""
        from analysis_v2.factors.sentiment import VRFactor

        mock_ds = self._mock_ds_with_zero_denominator_vr()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = VRFactor()

            try:
                result = factor.compute("SYM_ZERO_DENOM_VR")
                assert isinstance(result, pd.Series)
            except ZeroDivisionError as e:
                pytest.fail(f"VRFactor crashed with zero division: {e}")

    def test_wvad_factor_zero_high_low_spread(self):
        """Test WVADFactor when high == low (denominator zero)."""
        from analysis_v2.factors.sentiment import WVADFactor, MAWVADFactor

        mock_ds = self._mock_ds_with_zero_high_low_spread()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            # Test WVAD
            factor_wvad = WVADFactor()
            result_wvad = factor_wvad.compute("SYM_ZERO_HL_SPREAD")
            assert isinstance(result_wvad, pd.Series)

            # Test MAWVAD
            factor_mawvad = MAWVADFactor()
            result_mawvad = factor_mawvad.compute("SYM_ZERO_HL_SPREAD")
            assert isinstance(result_mawvad, pd.Series)


# ═══════════════════════════════════════════════════════════════════════════════
# TEST 3: 数据缺失
#
# 测试因子在部分列缺失情况下的稳定性
# ═══════════════════════════════════════════════════════════════════════════════

class TestDataMissing:
    """Test factors with missing columns or partial data."""

    @staticmethod
    def _mock_ds_only_ohlc():
        """Create mock data source with only OHLC, no volume."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        mock_ds.get_stock_daily.return_value = pd.DataFrame({
            'open': [100.0 + i for i in range(30)],
            'high': [102.0 + i for i in range(30)],
            'low': [98.0 + i for i in range(30)],
            'close': [101.0 + i for i in range(30)],
            # No volume column!
        }, index=dates)
        return mock_ds

    @staticmethod
    def _mock_ds_with_many_nans():
        """Create mock data source with lots of NaN values."""
        mock_ds = MagicMock()
        dates = pd.date_range("2024-01-01", periods=50, freq="D")
        data = {
            'open': [100.0 + i if i % 3 != 0 else np.nan for i in range(50)],
            'high': [102.0 + i if i % 3 != 1 else np.nan for i in range(50)],
            'low': [98.0 + i if i % 3 != 2 else np.nan for i in range(50)],
            'close': [101.0 + i for i in range(50)],
            'volume': [100000.0 + i * 1000 if i % 4 != 0 else np.nan for i in range(50)],
        }
        mock_ds.get_stock_daily.return_value = pd.DataFrame(data, index=dates)
        return mock_ds

    def test_vr_factor_missing_volume(self):
        """Test VRFactor when volume column is missing."""
        from analysis_v2.factors.sentiment import VRFactor

        mock_ds = self._mock_ds_only_ohlc()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor = VRFactor()

            try:
                result = factor.compute("SYM_NO_VOLUME")
                assert isinstance(result, pd.Series)
            except KeyError as e:
                pytest.fail(f"VRFactor crashed missing volume column: {e}")

    def test_wvad_factor_missing_volume(self):
        """Test WVADFactor when volume column is missing."""
        from analysis_v2.factors.sentiment import WVADFactor, MAWVADFactor

        mock_ds = self._mock_ds_only_ohlc()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factor_wvad = WVADFactor()
            result_wvad = factor_wvad.compute("SYM_NO_VOLUME_WVAD")
            assert isinstance(result_wvad, pd.Series)

    def test_all_sentiment_factors_with_many_nans(self):
        """Test all sentiment factors with lots of NaN values in data."""
        from analysis_v2.factors.sentiment import (
            ARFactor, ARBRFactor, BRFactor,
            VRFactor, WVADFactor, MAWVADFactor,
            PSYFactor, VDIFFFactor, VDEAFactor, VMACDFactor
        )

        mock_ds = self._mock_ds_with_many_nans()

        with patch('analysis_v2.factors.base.DataSourceContext') as mock_ctx:
            mock_ctx.get_data_source.return_value = mock_ds

            factors = [
                ("AR", ARFactor),
                ("ARBR", ARBRFactor),
                ("BR", BRFactor),
                ("VR", VRFactor),
                ("WVAD", WVADFactor),
                ("MAWVAD", MAWVADFactor),
                ("PSY", PSYFactor),
                ("VDIFF", VDIFFFactor),
                ("VDEA", VDEAFactor),
                ("VMACD", VMACDFactor),
            ]

            for name, factor_cls in factors:
                try:
                    factor = factor_cls()
                    result = factor.compute(f"SYM_MANY_NANS_{name}")
                    assert isinstance(result, pd.Series), f"{name} returned non-Series"
                except Exception as e:
                    pytest.fail(f"{name} crashed with many NaNs: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
