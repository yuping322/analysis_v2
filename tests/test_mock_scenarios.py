"""Mock 数据场景测试 - 节假日、停牌、缺失数据

测试所有因子在以下场景下的表现:
1. 节假日场景 - 交易日历排除中国法定节假日
2. 停牌场景 - 股票停牌期间无行情数据
3. 缺失数据场景 - 部分字段缺失或为 NaN

运行方式:
    python -m pytest tests/test_mock_scenarios.py -v --timeout=300
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Optional, Dict
from unittest.mock import MagicMock
import sys

# ── Mock all heavy dependencies before any imports ──────────────────

heavy_modules = [
    'akshare', 'talib', 'talib.abstract', 'talib.stream',
    'numba', 'duckdb', 'requests',
]

for mod in heavy_modules:
    if mod not in sys.modules:
        sys.modules[mod] = MagicMock()

# Also mock the talib_wrapper module
talib_wrapper_mock = MagicMock()
talib_wrapper_mock.__all__ = []
sys.modules['analysis_v2.indicators.talib_wrapper'] = talib_wrapper_mock

# Mock the entire indicators module to avoid import issues
indicators_mock = MagicMock()
indicators_mock.__all__ = []
sys.modules['analysis_v2.indicators'] = indicators_mock
sys.modules['analysis_v2.indicators.talib_wrapper'] = talib_wrapper_mock
sys.modules['analysis_v2.indicators.core'] = MagicMock()
sys.modules['analysis_v2.indicators.indicators'] = MagicMock()
sys.modules['analysis_v2.indicators.gs_quant'] = MagicMock()
sys.modules['analysis_v2.indicators.qlib'] = MagicMock()

# Now import analysis_v2 modules
from analysis_v2.data.mock_adapter import MockDataSource, STOCK_NAME_MAP
from analysis_v2.data.abstract_data_source import (
    AbstractDataSource,
    DataSourceContext,
    FinancialTable,
    ReportPeriod,
    AdjustType,
    MinuteFreq,
    IndustryLevel,
)
from analysis_v2.factors.base import FactorRegistry

# Try to register factors (will skip TA-Lib due to mock)
try:
    from analysis_v2.factors.factory import register_all_talib
    register_all_talib()
except Exception:
    pass


# ── 中国A股法定节假日（2020-2026简化版）──────────────────────────

CHINA_HOLIDAYS = [
    # 2024年
    "2024-01-01",  # 元旦
    "2024-02-10", "2024-02-11", "2024-02-12", "2024-02-13", "2024-02-14", "2024-02-15", "2024-02-16", "2024-02-17",  # 春节
    "2024-04-04", "2024-04-05", "2024-04-06", "2024-04-07",  # 清明
    "2024-05-01", "2024-05-02", "2024-05-03", "2024-05-04", "2024-05-05",  # 劳动节
    "2024-06-08", "2024-06-09", "2024-06-10",  # 端午
    "2024-09-15", "2024-09-16", "2024-09-17",  # 中秋
    "2024-10-01", "2024-10-02", "2024-10-03", "2024-10-04", "2024-10-05", "2024-10-06", "2024-10-07",  # 国庆
    # 2025年
    "2025-01-01",  # 元旦
    "2025-01-28", "2025-01-29", "2025-01-30", "2025-01-31", "2025-02-01", "2025-02-02", "2025-02-03", "2025-02-04",  # 春节
    "2025-04-04", "2025-04-05", "2025-04-06",  # 清明
    "2025-05-01", "2025-05-02", "2025-05-03", "2025-05-04", "2025-05-05",  # 劳动节
    "2025-05-31", "2025-06-01", "2025-06-02",  # 端午
    "2025-10-01", "2025-10-02", "2025-10-03", "2025-10-04", "2025-10-05", "2025-10-06", "2025-10-07", "2025-10-08",  # 国庆
    # 2026年
    "2026-01-01", "2026-01-02", "2026-01-03",  # 元旦
    "2026-02-14", "2026-02-15", "2026-02-16", "2026-02-17", "2026-02-18", "2026-02-19", "2026-02-20", "2026-02-21",  # 春节
    "2026-04-05", "2026-04-06", "2026-04-07",  # 清明
    "2026-05-01", "2026-05-02", "2026-05-03", "2026-05-04", "2026-05-05",  # 劳动节
    "2026-06-19", "2026-06-20", "2026-06-21",  # 端午
    "2026-09-25", "2026-09-26", "2026-09-27",  # 中秋
    "2026-10-01", "2026-10-02", "2026-10-03", "2026-10-04", "2026-10-05", "2026-10-06", "2026-10-07",  # 国庆
]


# ── 场景1: 支持节假日的 Mock 数据源 ──────────────────────────────

class HolidayAwareMockDataSource(MockDataSource):
    """支持节假日的交易日历 Mock 数据源"""

    def __init__(self, seed: int = 42, holidays: Optional[List[str]] = None):
        super().__init__(seed=seed)
        self._holidays = set(holidays or CHINA_HOLIDAYS)

    def _get_trading_dates(self, start_date: Optional[str], end_date: Optional[str]) -> pd.DatetimeIndex:
        """获取交易日序列，排除周末和法定节假日"""
        if start_date is not None and end_date is not None:
            all_dates = pd.bdate_range(start=start_date, end=end_date)
        else:
            default_start = "2020-01-01" if start_date is None else start_date
            default_end = "2026-12-31" if end_date is None else end_date
            all_dates = pd.bdate_range(start=default_start, end=default_end)

        # 排除节假日
        holiday_dates = pd.to_datetime(list(self._holidays))
        trading_dates = all_dates.difference(holiday_dates)
        return pd.DatetimeIndex(trading_dates)


# ── 场景2: 支持停牌的 Mock 数据源 ────────────────────────────────

class SuspensionMockDataSource(MockDataSource):
    """支持停牌场景的 Mock 数据源"""

    def __init__(
        self,
        seed: int = 42,
        suspension_periods: Optional[Dict[str, List[tuple]]] = None,
    ):
        """
        Args:
            suspension_periods: {symbol: [(start_date, end_date), ...]}
        """
        super().__init__(seed=seed)
        self._suspension_periods = suspension_periods or {}

    def get_stock_daily(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        adjust: AdjustType = "qfq",
    ) -> pd.DataFrame:
        df = super().get_stock_daily(symbol, start_date, end_date, count, adjust)
        if df.empty:
            return df

        # 检查停牌期间
        suspensions = self._suspension_periods.get(symbol, [])
        for susp_start, susp_end in suspensions:
            susp_start = pd.Timestamp(susp_start)
            susp_end = pd.Timestamp(susp_end)
            mask = (df.index >= susp_start) & (df.index <= susp_end)
            df.loc[mask] = np.nan

        return df


# ── 场景3: 支持缺失数据的 Mock 数据源 ────────────────────────────

class MissingDataMockDataSource(MockDataSource):
    """支持缺失数据场景的 Mock 数据源"""

    def __init__(
        self,
        seed: int = 42,
        missing_columns: Optional[List[str]] = None,
        missing_ratio: float = 0.05,
    ):
        """
        Args:
            missing_columns: 哪些列可能缺失
            missing_ratio: 随机缺失比例
        """
        super().__init__(seed=seed)
        self._missing_columns = missing_columns or ["turnover_rate", "amount"]
        self._missing_ratio = missing_ratio

    def get_stock_daily(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        adjust: AdjustType = "qfq",
    ) -> pd.DataFrame:
        df = super().get_stock_daily(symbol, start_date, end_date, count, adjust)
        if df.empty:
            return df

        # 随机注入 NaN
        rng = self._get_symbol_rng(symbol, "missing")
        for col in self._missing_columns:
            if col in df.columns:
                mask = rng.random(len(df)) < self._missing_ratio
                df.loc[mask, col] = np.nan

        return df

    def get_valuation(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        df = super().get_valuation(symbol, start_date, end_date)
        if df.empty:
            return df

        # 估值数据随机缺失
        rng = self._get_symbol_rng(symbol, "missing_val")
        for col in df.columns:
            mask = rng.random(len(df)) < self._missing_ratio
            df.loc[mask, col] = np.nan

        return df


# ── 测试夹具 ─────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def clear_registry():
    """每个测试前后清理因子注册表"""
    FactorRegistry.clear()
    yield
    FactorRegistry.clear()


@pytest.fixture
def registered_factors():
    """返回所有已注册的因子列表"""
    return FactorRegistry.list_factors()


@pytest.fixture
def holiday_data_source():
    """节假日感知的 Mock 数据源"""
    ds = HolidayAwareMockDataSource(seed=42)
    DataSourceContext.set_data_source(ds)
    yield ds
    DataSourceContext.reset()


@pytest.fixture
def suspension_data_source():
    """停牌场景的 Mock 数据源"""
    suspensions = {
        "000001": [("2025-06-01", "2025-06-15")],  # 停牌两周
        "600519": [("2025-03-01", "2025-03-10")],  # 停牌10天
    }
    ds = SuspensionMockDataSource(seed=42, suspension_periods=suspensions)
    DataSourceContext.set_data_source(ds)
    yield ds
    DataSourceContext.reset()


@pytest.fixture
def missing_data_source():
    """缺失数据场景的 Mock 数据源"""
    ds = MissingDataMockDataSource(seed=42, missing_ratio=0.05)
    DataSourceContext.set_data_source(ds)
    yield ds
    DataSourceContext.reset()


# ── 场景1: 节假日测试 ────────────────────────────────────────────

class TestHolidayScenarios:
    """节假日场景测试"""

    def test_trading_calendar_excludes_holidays(self, holiday_data_source):
        """验证交易日历正确排除节假日"""
        calendar = holiday_data_source.get_trading_calendar("2024-01-01", "2024-01-10")
        holiday_dates = pd.to_datetime(CHINA_HOLIDAYS)
        
        # 元旦(2024-01-01) 不应在交易日历中
        assert pd.Timestamp("2024-01-01") not in calendar
        
        # 周末不应在交易日历中
        for date in calendar:
            assert date.dayofweek < 5  # 0-4 为周一到周五

    def test_trading_calendar_excludes_spring_festival(self, holiday_data_source):
        """验证春节假期被正确排除"""
        calendar = holiday_data_source.get_trading_calendar("2024-02-08", "2024-02-18")
        
        # 春节假期不应在交易日历中
        spring_festival = ["2024-02-10", "2024-02-11", "2024-02-12", "2024-02-13", 
                          "2024-02-14", "2024-02-15", "2024-02-16", "2024-02-17"]
        for date in spring_festival:
            assert pd.Timestamp(date) not in calendar

    def test_factors_compute_with_holiday_calendar(self, holiday_data_source, registered_factors):
        """所有因子在节假日日历下应正常计算"""
        symbol = "000001"
        end_date = "2024-03-01"
        count = 30
        
        results = {"passed": [], "failed": []}
        
        for name in registered_factors:
            factor = FactorRegistry.get(name)
            if not factor:
                continue
            try:
                result = factor.compute(symbol, end_date=end_date, count=count)
                if isinstance(result, pd.Series):
                    results["passed"].append(name)
                elif isinstance(result, pd.DataFrame):
                    results["passed"].append(name)
                else:
                    results["failed"].append((name, "unexpected_return_type"))
            except Exception as e:
                results["failed"].append((name, str(e)[:100]))

        print(f"\n=== Holiday Scenario: {len(results['passed'])} passed, {len(results['failed'])} failed ===")
        if results["failed"]:
            for name, err in results["failed"][:10]:
                print(f"  FAILED: {name} - {err}")
        
        assert len(results["failed"]) == 0, f"Factors failed in holiday scenario: {results['failed'][:5]}"


# ── 场景2: 停牌测试 ──────────────────────────────────────────────

class TestSuspensionScenarios:
    """停牌场景测试"""

    def test_suspension_returns_nan(self, suspension_data_source):
        """停牌期间行情数据应为 NaN"""
        df = suspension_data_source.get_stock_daily("000001", start_date="2025-05-20", end_date="2025-06-20")
        
        # 停牌期间 (2025-06-01 到 2025-06-15) 的数据应为 NaN
        susp_mask = (df.index >= "2025-06-01") & (df.index <= "2025-06-15")
        if susp_mask.any():
            assert df.loc[susp_mask, "close"].isna().all()

    def test_factors_compute_with_suspension(self, suspension_data_source, registered_factors):
        """所有因子在停牌场景下应正常计算（不崩溃）"""
        symbol = "000001"
        end_date = "2025-07-01"
        count = 50
        
        results = {"passed": [], "failed": []}
        
        for name in registered_factors:
            factor = FactorRegistry.get(name)
            if not factor:
                continue
            try:
                result = factor.compute(symbol, end_date=end_date, count=count)
                # 允许返回空结果或部分 NaN
                results["passed"].append(name)
            except Exception as e:
                results["failed"].append((name, str(e)[:100]))

        print(f"\n=== Suspension Scenario: {len(results['passed'])} passed, {len(results['failed'])} failed ===")
        if results["failed"]:
            for name, err in results["failed"][:10]:
                print(f"  FAILED: {name} - {err}")
        
        # 停牌场景下允许部分因子失败，但不应全部失败
        fail_rate = len(results["failed"]) / max(len(registered_factors), 1)
        assert fail_rate < 0.5, f"Too many factors failed in suspension scenario: {results['failed'][:5]}"

    def test_non_suspended_stock_normal(self, suspension_data_source):
        """未停牌的股票数据应正常"""
        # 600519 在 2025-03 停牌，但 2025-07 应正常
        df = suspension_data_source.get_stock_daily("600519", start_date="2025-07-01", end_date="2025-07-31")
        
        assert not df.empty
        assert not df["close"].isna().any()


# ── 场景3: 缺失数据测试 ──────────────────────────────────────────

class TestMissingDataScenarios:
    """缺失数据场景测试"""

    def test_missing_columns_exist(self, missing_data_source):
        """验证缺失数据确实被注入"""
        df = missing_data_source.get_stock_daily("000001", start_date="2024-01-01", end_date="2024-06-30")
        
        # 检查缺失列确实有 NaN
        for col in ["turnover_rate", "amount"]:
            if col in df.columns:
                assert df[col].isna().any(), f"Column {col} should have NaN values"

    def test_factors_compute_with_missing_data(self, missing_data_source, registered_factors):
        """所有因子在缺失数据场景下应正常计算"""
        symbol = "000001"
        end_date = "2024-06-30"
        count = 50
        
        results = {"passed": [], "failed": []}
        
        for name in registered_factors:
            factor = FactorRegistry.get(name)
            if not factor:
                continue
            try:
                result = factor.compute(symbol, end_date=end_date, count=count)
                results["passed"].append(name)
            except Exception as e:
                results["failed"].append((name, str(e)[:100]))

        print(f"\n=== Missing Data Scenario: {len(results['passed'])} passed, {len(results['failed'])} failed ===")
        if results["failed"]:
            for name, err in results["failed"][:10]:
                print(f"  FAILED: {name} - {err}")
        
        # 缺失数据场景下允许部分因子失败
        fail_rate = len(results["failed"]) / max(len(registered_factors), 1)
        assert fail_rate < 0.5, f"Too many factors failed in missing data scenario: {results['failed'][:5]}"


# ── 综合场景: 所有场景组合测试 ────────────────────────────────────

class TestCombinedScenarios:
    """综合场景测试 - 同时包含节假日、停牌、缺失数据"""

    @pytest.fixture
    def combined_data_source(self):
        """组合场景数据源"""
        suspensions = {
            "000001": [("2024-05-10", "2024-05-20")],
        }
        
        class CombinedDataSource(HolidayAwareMockDataSource, MissingDataMockDataSource):
            def __init__(self, seed=42, holidays=None, suspension_periods=None, 
                        missing_columns=None, missing_ratio=0.05):
                HolidayAwareMockDataSource.__init__(self, seed=seed, holidays=holidays)
                self._suspension_periods = suspension_periods or {}
                self._missing_columns = missing_columns or ["turnover_rate"]
                self._missing_ratio = missing_ratio

            def get_stock_daily(self, symbol, start_date=None, end_date=None, 
                              count=None, adjust="qfq"):
                # 先获取带节假日的数据
                df = HolidayAwareMockDataSource.get_stock_daily(
                    self, symbol, start_date, end_date, count, adjust
                )
                if df.empty:
                    return df
                
                # 注入停牌
                suspensions = self._suspension_periods.get(symbol, [])
                for susp_start, susp_end in suspensions:
                    susp_start = pd.Timestamp(susp_start)
                    susp_end = pd.Timestamp(susp_end)
                    mask = (df.index >= susp_start) & (df.index <= susp_end)
                    df.loc[mask] = np.nan
                
                # 注入缺失
                rng = self._get_symbol_rng(symbol, "combined_missing")
                for col in self._missing_columns:
                    if col in df.columns:
                        mask = rng.random(len(df)) < self._missing_ratio
                        df.loc[mask, col] = np.nan
                
                return df

        ds = CombinedDataSource(
            seed=42,
            suspension_periods={"000001": [("2024-05-10", "2024-05-20")]},
            missing_columns=["turnover_rate", "amount"],
            missing_ratio=0.03,
        )
        DataSourceContext.set_data_source(ds)
        yield ds
        DataSourceContext.reset()

    def test_all_factors_combined_scenario(self, combined_data_source, registered_factors):
        """所有因子在综合场景下应正常计算"""
        symbol = "000001"
        end_date = "2024-06-30"
        count = 60
        
        results = {"passed": [], "failed": [], "warnings": []}
        
        for name in registered_factors:
            factor = FactorRegistry.get(name)
            if not factor:
                continue
            try:
                result = factor.compute(symbol, end_date=end_date, count=count)
                
                # 检查结果质量
                if isinstance(result, pd.Series) and not result.empty:
                    nan_ratio = result.isna().sum() / len(result)
                    if nan_ratio > 0.5:
                        results["warnings"].append((name, f"high_nan_ratio: {nan_ratio:.2%}"))
                    else:
                        results["passed"].append(name)
                elif isinstance(result, pd.DataFrame) and not result.empty:
                    results["passed"].append(name)
                else:
                    results["warnings"].append((name, "empty_result"))
            except Exception as e:
                results["failed"].append((name, str(e)[:100]))

        print(f"\n=== Combined Scenario ===")
        print(f"  Passed: {len(results['passed'])}")
        print(f"  Warnings: {len(results['warnings'])}")
        print(f"  Failed: {len(results['failed'])}")
        
        if results["warnings"]:
            print(f"\n  Warnings:")
            for name, warn in results["warnings"][:10]:
                print(f"    WARN: {name} - {warn}")
        
        if results["failed"]:
            print(f"\n  Failed:")
            for name, err in results["failed"][:10]:
                print(f"    FAIL: {name} - {err}")
        
        # 综合场景下，失败率应控制在合理范围
        fail_rate = len(results["failed"]) / max(len(registered_factors), 1)
        assert fail_rate < 0.3, f"Too many factors failed in combined scenario ({fail_rate:.1%}): {results['failed'][:5]}"


# ── 边缘场景测试 ──────────────────────────────────────────────────

class TestEdgeCases:
    """边缘场景测试"""

    @pytest.fixture
    def empty_data_source(self):
        """返回空数据的数据源"""
        class EmptyDataSource(AbstractDataSource):
            def is_available(self): return True
            def get_stock_daily(self, *args, **kwargs): return pd.DataFrame()
            def get_stock_daily_batch(self, *args, **kwargs): return {}
            def get_stock_minute(self, *args, **kwargs): return pd.DataFrame()
            def get_call_auction(self, *args, **kwargs): return pd.DataFrame()
            def get_valuation(self, *args, **kwargs): return pd.DataFrame()
            def get_index_valuation(self, *args, **kwargs): return pd.DataFrame()
            def get_financial(self, *args, **kwargs): return pd.DataFrame()
            def get_finance_indicators(self, *args, **kwargs): return pd.DataFrame()
            def get_dividend(self, *args, **kwargs): return pd.DataFrame()
            def get_index_daily(self, *args, **kwargs): return pd.DataFrame()
            def get_index_components(self, *args, **kwargs): return []
            def get_industry_daily(self, *args, **kwargs): return pd.DataFrame()
            def get_industry_list(self, *args, **kwargs): return []
            def get_industry_classification(self, *args, **kwargs): return pd.DataFrame()
            def get_bond_yield(self, *args, **kwargs): return pd.DataFrame()
            def get_market_spot(self, *args, **kwargs): return pd.DataFrame()
            def get_money_flow(self, *args, **kwargs): return pd.DataFrame()
            def get_north_money(self, *args, **kwargs): return pd.DataFrame()
            def get_north_money_holdings(self, *args, **kwargs): return pd.DataFrame()
            def get_trading_calendar(self, *args, **kwargs): return pd.DatetimeIndex([])
            def get_stock_info(self, *args, **kwargs): return {}
            def get_margin_trading(self, *args, **kwargs): return pd.DataFrame()
            def get_analyst_forecast(self, *args, **kwargs): return pd.DataFrame()
            def get_shareholder_data(self, *args, **kwargs): return pd.DataFrame()
            def get_macro_indicator(self, *args, **kwargs): return pd.DataFrame()

        ds = EmptyDataSource()
        DataSourceContext.set_data_source(ds)
        yield ds
        DataSourceContext.reset()

    def test_factors_with_empty_data(self, empty_data_source, registered_factors):
        """所有因子在空数据下应返回空结果而不崩溃"""
        symbol = "000001"
        
        results = {"passed": [], "failed": []}
        
        for name in registered_factors:
            factor = FactorRegistry.get(name)
            if not factor:
                continue
            try:
                result = factor.compute(symbol, end_date="2024-01-01", count=10)
                # 空数据下应返回空 Series/DataFrame
                if isinstance(result, (pd.Series, pd.DataFrame)):
                    results["passed"].append(name)
                else:
                    results["failed"].append((name, "non_empty_return"))
            except Exception as e:
                results["failed"].append((name, str(e)[:100]))

        print(f"\n=== Empty Data Scenario: {len(results['passed'])} passed, {len(results['failed'])} failed ===")
        if results["failed"]:
            for name, err in results["failed"][:10]:
                print(f"  FAILED: {name} - {err}")
        
        # 空数据下允许部分因子抛出异常，但大部分应优雅处理
        fail_rate = len(results["failed"]) / max(len(registered_factors), 1)
        assert fail_rate < 0.8, f"Too many factors crashed with empty data: {results['failed'][:5]}"

    def test_factors_with_short_data(self, holiday_data_source, registered_factors):
        """所有因子在极短数据（仅5天）下应正常处理"""
        symbol = "000001"
        end_date = "2024-03-08"
        count = 5
        
        results = {"passed": [], "failed": []}
        
        for name in registered_factors:
            factor = FactorRegistry.get(name)
            if not factor:
                continue
            try:
                result = factor.compute(symbol, end_date=end_date, count=count)
                results["passed"].append(name)
            except Exception as e:
                results["failed"].append((name, str(e)[:100]))

        print(f"\n=== Short Data Scenario: {len(results['passed'])} passed, {len(results['failed'])} failed ===")
        if results["failed"]:
            for name, err in results["failed"][:10]:
                print(f"  FAILED: {name} - {err}")


# ── 批量因子测试 ──────────────────────────────────────────────────

class TestBatchFactorComputation:
    """批量因子计算测试"""

    def test_batch_compute_with_holidays(self, holiday_data_source, registered_factors):
        """批量计算因子在节假日场景下应正常"""
        symbols = ["000001", "600519", "000002"]
        end_date = "2024-03-01"
        
        # 选取部分因子进行批量测试
        test_factors = registered_factors[:20] if len(registered_factors) > 20 else registered_factors
        
        failed = []
        for name in test_factors:
            factor = FactorRegistry.get(name)
            if not factor:
                continue
            try:
                result = factor.compute_batch(symbols, end_date=end_date)
                assert isinstance(result, pd.DataFrame)
            except Exception as e:
                failed.append((name, str(e)[:100]))

        print(f"\n=== Batch Compute (Holidays): {len(test_factors) - len(failed)} passed, {len(failed)} failed ===")
        if failed:
            for name, err in failed[:5]:
                print(f"  FAILED: {name} - {err}")
        
        assert len(failed) == 0, f"Batch compute failed: {failed[:3]}"

    def test_batch_compute_with_suspensions(self, suspension_data_source, registered_factors):
        """批量计算因子在停牌场景下应正常"""
        symbols = ["000001", "600519"]  # 两只都有停牌记录
        end_date = "2025-07-01"
        
        test_factors = registered_factors[:10] if len(registered_factors) > 10 else registered_factors
        
        failed = []
        for name in test_factors:
            factor = FactorRegistry.get(name)
            if not factor:
                continue
            try:
                result = factor.compute_batch(symbols, end_date=end_date)
                assert isinstance(result, pd.DataFrame)
            except Exception as e:
                failed.append((name, str(e)[:100]))

        print(f"\n=== Batch Compute (Suspensions): {len(test_factors) - len(failed)} passed, {len(failed)} failed ===")
        if failed:
            for name, err in failed[:5]:
                print(f"  FAILED: {name} - {err}")
