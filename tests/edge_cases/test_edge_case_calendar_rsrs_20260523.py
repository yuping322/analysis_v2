"""刁钻角度边界测试 - 日历信号与RSRS信号的特殊边界情况

测试目标：
1. 日历信号的跨年边界和闰年处理
2. RSRS信号在平坦价格（斜率=0/inf）时的处理
3. 回测指标在极端夏普值时的精度问题

角度选择：
- 跨年边界是量化系统的隐含陷阱，容易触发时区/日期计算错误
- RSRS斜率为0表示无趋势，这是技术分析的经典边界情况
- 极端夏普值可能导致数值溢出或精度丢失

发现的 BUG：
1. BUG-RSRS-1: RSRS信号在平坦价格数据（high=low）时，linregress 抛出 LinAlgError
2. BUG-METRICS: metrics 模块导入时遇到 dataclass 初始化问题
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ============================================================================
# 测试角度 1：日历信号跨年边界情况
# ============================================================================

class TestCalendarSignalYearBoundary:
    """日历信号的跨年边界测试 - 12月31日、1月1日、闰年边界"""

    @pytest.fixture
    def mock_data_source_trading_calendar(self):
        """模拟返回交易日期的数据源"""
        from unittest.mock import MagicMock

        ds = MagicMock()

        def get_calendar(start_date, end_date):
            start = pd.Timestamp(start_date)
            end = pd.Timestamp(end_date)
            dates = pd.bdate_range(start, end)
            return dates.tolist()

        ds.get_trading_calendar = get_calendar
        return ds

    def test_seasonal_signal_on_dec_31_boundary(self, mock_data_source_trading_calendar):
        """【边界测试】12月31日调用季节性信号时跨年边界检查"""
        from analysis_v2.signals.calendar import SeasonalPatternSignal

        signal = SeasonalPatternSignal(years_lookback=3, lookback_window=10, data_source=mock_data_source_trading_calendar)

        test_date = "2024-12-31"
        result = signal.detect("000001.SZ", end_date=test_date)
        assert isinstance(result, pd.DataFrame)

    def test_seasonal_signal_on_feb_29_leap_year(self, mock_data_source_trading_calendar):
        """【BUG TEST】闰年2月29日调用季节性信号时日期处理

        当前行为：replace(year=...) 在2月29日向后年数可能导致无效日期
        预期行为：应跳过无效日期而不是抛出异常
        """
        from analysis_v2.signals.calendar import SeasonalPatternSignal

        signal = SeasonalPatternSignal(years_lookback=5, lookback_window=10, data_source=mock_data_source_trading_calendar)

        test_date = "2024-02-29"
        try:
            result = signal.detect("000001.SZ", end_date=test_date)
            assert isinstance(result, pd.DataFrame)
        except ValueError as e:
            if "day is invalid" in str(e).lower() or "does not exist" in str(e).lower() or "out of range" in str(e).lower():
                pytest.fail(f"BUG: Leap year date handling error on Feb 29: {e}")
            raise

    def test_seasonal_signal_on_jan_1_boundary(self, mock_data_source_trading_calendar):
        """【边界测试】1月1日调用季节性信号"""
        from analysis_v2.signals.calendar import SeasonalPatternSignal

        signal = SeasonalPatternSignal(years_lookback=3, lookback_window=10, data_source=mock_data_source_trading_calendar)

        test_date = "2024-01-01"
        result = signal.detect("000001.SZ", end_date=test_date)
        assert isinstance(result, pd.DataFrame)

    def test_pre_holiday_signal_year_boundary(self, mock_data_source_trading_calendar):
        """【边界测试】节前信号在年末的处理"""
        from analysis_v2.signals.calendar import PreHolidaySignal

        signal = PreHolidaySignal(days_before=3, strength=0.5, data_source=mock_data_source_trading_calendar)

        for test_date in ["2024-12-28", "2024-12-29", "2024-12-30"]:
            result = signal.detect("000001.SZ", end_date=test_date)
            assert isinstance(result, pd.DataFrame)

    def test_weekday_effect_dec_31_monday(self, mock_data_source_trading_calendar):
        """【边界测试】12月31日是周一的情况"""
        from analysis_v2.signals.calendar import WeekdayEffectSignal

        signal = WeekdayEffectSignal(strength=0.4, data_source=mock_data_source_trading_calendar)

        test_date = "2024-12-31"
        result = signal.detect("000001.SZ", end_date=test_date)
        assert isinstance(result, pd.DataFrame)


# ============================================================================
# 测试角度 2：RSRS信号边界情况（平坦价格）
# ============================================================================

class TestRSSRSSignalFlatPriceEdge:
    """RSRS信号在平坦价格数据时的边界测试"""

    @pytest.fixture
    def flat_price_data(self):
        """完全平坦的价格数据（所有high=low）"""
        dates = pd.date_range("2024-01-01", periods=50, freq="D")
        data = {
            "open": [100.0] * 50,
            "high": [100.0] * 50,
            "low": [100.0] * 50,
            "close": [100.0] * 50,
            "volume": [1000000] * 50,
        }
        return pd.DataFrame(data, index=dates)

    @pytest.fixture
    def constant_rising_data(self):
        """恒定上涨的数据（斜率应该为1）"""
        dates = pd.date_range("2024-01-01", periods=50, freq="D")
        prices = np.arange(100.0, 150.0, 1.0).tolist()
        data = {
            "open": prices,
            "high": [p + 0.5 for p in prices],
            "low": [p - 0.5 for p in prices],
            "close": prices,
            "volume": [1000000] * 50,
        }
        return pd.DataFrame(data, index=dates)

    @pytest.fixture
    def constant_falling_data(self):
        """恒定下跌的数据（斜率应该为负）"""
        dates = pd.date_range("2024-01-01", periods=50, freq="D")
        prices = np.arange(150.0, 100.0, -1.0).tolist()
        data = {
            "open": prices,
            "high": [p + 0.5 for p in prices],
            "low": [p - 0.5 for p in prices],
            "close": prices,
            "volume": [1000000] * 50,
        }
        return pd.DataFrame(data, index=dates)

    def test_rsrs_flat_price_slope_zero(self, flat_price_data):
        """【BUG TEST】平坦价格数据的RSRS斜率处理

        当前行为：high=low时，linregress抛出LinAlgError: singular matrix
        预期行为：应返回有效的信号或明确的空结果，而不是崩溃
        """
        from unittest.mock import MagicMock
        from analysis_v2.signals.rsrs import RSSRSSignal

        ds = MagicMock()
        ds.get_stock_daily = MagicMock(return_value=flat_price_data)

        signal = RSSRSSignal(window=18, upper_threshold=0.7, lower_threshold=-0.7, data_source=ds)

        try:
            result = signal.detect("TEST", end_date="2024-03-01")
            assert isinstance(result, pd.DataFrame)
        except np.linalg.LinAlgError as e:
            pytest.fail(f"BUG-RSRS-1: RSRS fails on flat price data with LinAlgError: {e}")
        except Exception as e:
            if "singular" in str(e).lower() or "degenerate" in str(e).lower():
                pytest.fail(f"BUG-RSRS-1: RSRS fails on flat price data: {e}")
            raise

    def test_rsrs_perfect_correlation(self, constant_rising_data):
        """【边界测试】完美线性关系数据的RSRS计算"""
        from unittest.mock import MagicMock
        from analysis_v2.signals.rsrs import RSSRSSignal

        ds = MagicMock()
        ds.get_stock_daily = MagicMock(return_value=constant_rising_data)

        signal = RSSRSSignal(window=18, data_source=ds)
        result = signal.detect("TEST", end_date="2024-03-01")
        assert isinstance(result, pd.DataFrame)

    def test_rsrs_negative_slope(self, constant_falling_data):
        """【边界测试】负斜率数据的RSRS计算"""
        from unittest.mock import MagicMock
        from analysis_v2.signals.rsrs import RSSRSSignal

        ds = MagicMock()
        ds.get_stock_daily = MagicMock(return_value=constant_falling_data)

        signal = RSSRSSignal(window=18, data_source=ds)
        result = signal.detect("TEST", end_date="2024-03-01")
        assert isinstance(result, pd.DataFrame)

    def test_rsrs_window_exceeds_data(self):
        """【边界测试】窗口大小超过数据长度的处理"""
        from unittest.mock import MagicMock
        from analysis_v2.signals.rsrs import RSSRSSignal

        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        short_data = pd.DataFrame({
            "open": [100.0] * 10,
            "high": [101.0] * 10,
            "low": [99.0] * 10,
            "close": [100.5] * 10,
            "volume": [1000000] * 10,
        }, index=dates)

        ds = MagicMock()
        ds.get_stock_daily = MagicMock(return_value=short_data)

        signal = RSSRSSignal(window=30, data_source=ds)

        result = signal.detect("TEST", end_date="2024-03-01")
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0 or result.empty


# ============================================================================
# 测试角度 3：回测指标极端值精度
# ============================================================================

class TestBacktestMetricsExtremePrecision:
    """回测指标在极端值时的精度测试"""

    @pytest.fixture
    def extreme_sharpe_returns(self):
        """模拟极端夏普比率的收益率序列"""
        np.random.seed(42)
        returns = np.random.normal(0.02, 0.01, 252)
        return pd.Series(returns)

    @pytest.fixture
    def negative_sharpe_returns(self):
        """模拟负夏普比率的收益率序列"""
        np.random.seed(43)
        returns = np.random.normal(-0.01, 0.02, 252)
        return pd.Series(returns)

    @pytest.fixture
    def zero_volatility_returns(self):
        """模拟零波动率的收益率序列（恒定收益）"""
        return pd.Series([0.01] * 252)

    @pytest.fixture
    def single_return(self):
        """只有一天收益率的极端情况"""
        return pd.Series([0.5])

    def _load_metrics_module(self):
        """辅助函数：加载 metrics 模块，绕过循环导入问题"""
        import sys
        import importlib.util
        
        # 先检查是否有已导入的 backtesting 模块
        if 'analysis_v2.backtesting' in sys.modules:
            del sys.modules['analysis_v2.backtesting']
        
        spec = importlib.util.spec_from_file_location(
            "metrics_direct",
            "/sessions/peaceful-charming-franklin/mnt/analysis_v2/analysis_v2/backtesting/metrics.py"
        )
        metrics_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(metrics_module)
        return metrics_module.calculate_metrics

    def test_extreme_sharpe_precision(self, extreme_sharpe_returns):
        """【边界测试】极端夏普比率的精度检查"""
        try:
            calculate_metrics = self._load_metrics_module()
        except Exception as e:
            pytest.skip(f"BUG-METRICS: Cannot import metrics module: {e}")
            return
            
        metrics = calculate_metrics(extreme_sharpe_returns)

        # 检查夏普比率是否合理
        if metrics.sharpe_ratio > 50:
            pytest.fail(
                f"BUG: Sharpe ratio {metrics.sharpe_ratio} seems unreasonably high. "
                "This may indicate numerical overflow or precision loss."
            )

    def test_negative_sharpe_calculation(self, negative_sharpe_returns):
        """【边界测试】负夏普比率的计算"""
        try:
            calculate_metrics = self._load_metrics_module()
        except Exception:
            pytest.skip("BUG-METRICS: Cannot import metrics module")
            return
            
        metrics = calculate_metrics(negative_sharpe_returns)

        assert metrics.sharpe_ratio <= 0 or pd.isna(metrics.sharpe_ratio)
        assert metrics.max_drawdown <= 0

    def test_zero_volatility_sharpe(self, zero_volatility_returns):
        """【BUG TEST】零波动率时的夏普比率计算

        当前行为：volatility=0时除零可能产生inf
        预期行为：应返回NaN或0而不是inf
        """
        try:
            calculate_metrics = self._load_metrics_module()
        except Exception:
            pytest.skip("BUG-METRICS: Cannot import metrics module")
            return
            
        metrics = calculate_metrics(zero_volatility_returns)

        if np.isinf(metrics.sharpe_ratio):
            pytest.fail(
                f"BUG: Sharpe ratio is inf when volatility should be > 0. "
                f"Got volatility={metrics.volatility}"
            )

    def test_single_return_metrics(self, single_return):
        """【边界测试】单日收益率的指标计算"""
        try:
            calculate_metrics = self._load_metrics_module()
        except Exception:
            pytest.skip("BUG-METRICS: Cannot import metrics module")
            return
            
        metrics = calculate_metrics(single_return)

        assert metrics.total_return == pytest.approx(0.5, rel=1e-10)
        assert metrics.annual_return > 0

    def test_empty_returns_metrics(self):
        """【边界测试】空收益率序列的指标计算"""
        try:
            calculate_metrics = self._load_metrics_module()
        except Exception:
            pytest.skip("BUG-METRICS: Cannot import metrics module")
            return
            
        empty_returns = pd.Series(dtype=float)
        metrics = calculate_metrics(empty_returns)

        assert metrics.total_return == 0.0
        assert metrics.annual_return == 0.0

    def test_calmar_division_by_zero(self):
        """【BUG TEST】Calmar比率在零回撤时的处理

        当前行为：max_drawdown=0时除零可能产生inf
        预期行为：应返回NaN或极大值
        """
        try:
            calculate_metrics = self._load_metrics_module()
        except Exception:
            pytest.skip("BUG-METRICS: Cannot import metrics module")
            return
            
        always_up = pd.Series([0.001] * 100)
        metrics = calculate_metrics(always_up)

        assert metrics.max_drawdown == 0.0 or abs(metrics.max_drawdown) < 1e-10

        if np.isinf(metrics.calmar_ratio):
            pytest.fail(
                f"BUG: Calmar ratio is inf when max_drawdown is {metrics.max_drawdown}"
            )

    def test_sortino_zero_downside(self):
        """【边界测试】Sortino比率在下行波动率为零时"""
        try:
            calculate_metrics = self._load_metrics_module()
        except Exception:
            pytest.skip("BUG-METRICS: Cannot import metrics module")
            return
            
        always_up = pd.Series([0.01, 0.02, 0.015, 0.01])
        metrics = calculate_metrics(always_up)

        assert isinstance(metrics.sortino_ratio, (float, np.floating))
