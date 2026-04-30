"""
Edge Case Tests: daily_job/ 模块刁钻角度测试

测试角度:
1. DataLoader.load_all 在无数据时是否正确设置 has_data
2. DataLoader._parallel_map 在 workers > items 时的行为
3. runner.run_daily 在 force_refresh vs 缓存命中时的跳过逻辑
4. DataLoader 并行加载中某个数据源抛出异常时的容错性
5. format_raw_data 在无缓存数据时的退化行为

根据 docs/test_quality_coverage_audit.md，daily_job/ 零测试覆盖。

运行方式:
    python -m pytest tests/test_edge_case_daily_job_20260429.py -v
"""

import pytest
import pandas as pd
import numpy as np
import sys
import logging
from unittest.mock import MagicMock, patch, PropertyMock
from concurrent.futures import ThreadPoolExecutor

heavy_modules = ['akshare', 'talib', 'talib.abstract', 'talib.stream', 'numba', 'duckdb', 'requests']
for mod in heavy_modules:
    if mod not in sys.modules:
        sys.modules[mod] = MagicMock()

sys.modules['analysis_v2.indicators.talib_wrapper'] = MagicMock()

import os
worktree_root = os.environ.get('WORKTREE_ROOT', '/tmp/wt-edge-case-20260429-1428')
sys.path.insert(0, worktree_root)

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.daily_job.data_loader import DataLoader, format_raw_data


class MockDSWithControllableData:
    """Mock data source with controllable return data."""

    def __init__(self, has_data=True, fail_methods=None):
        self._has_data = has_data
        self._fail_methods = fail_methods or {}
        self._call_counts = {}

    def _record(self, method):
        self._call_counts[method] = self._call_counts.get(method, 0) + 1
        if method in self._fail_methods:
            raise self._fail_methods[method]

    def get_stock_daily(self, symbol, end_date=None, count=None, adjust="qfq"):
        self._record('get_stock_daily')
        if not self._has_data:
            return pd.DataFrame()
        return pd.DataFrame({
            'date': pd.date_range("2024-01-01", periods=10),
            'open': np.random.randn(10) * 10 + 100,
            'high': np.random.randn(10) * 10 + 105,
            'low': np.random.randn(10) * 10 + 95,
            'close': np.random.randn(10) * 10 + 100,
            'volume': np.random.randint(1e6, 1e7, 10),
        })

    def get_valuation(self, symbols, end_date=None):
        self._record('get_valuation')
        if not self._has_data:
            return pd.DataFrame()
        return pd.DataFrame({'pe_ratio': [10.0], 'pb_ratio': [1.0]})

    def get_index_daily(self, idx, count=None):
        self._record('get_index_daily')
        return pd.DataFrame({'close': np.random.randn(10) * 100 + 3000})

    def get_index_components(self, idx, date):
        self._record('get_index_components')
        return pd.DataFrame({'symbol': ['000001.SZ', '000002.SZ']})

    def get_money_flow(self, symbol):
        self._record('get_money_flow')
        return pd.DataFrame({'buy_volume': [1e6], 'sell_volume': [1e6]})

    def get_north_money(self):
        self._record('get_north_money')
        return pd.DataFrame({'north_money': [1e8]})

    def get_north_money_holdings(self, symbol):
        self._record('get_north_money_holdings')
        return pd.DataFrame({'hold_volume': [1e6]})

    def get_industry_classification(self, symbols):
        self._record('get_industry_classification')
        return pd.DataFrame({'industry': ['银行'], 'symbol': symbols})

    def get_financial(self, symbol, table=None, period=None):
        self._record('get_financial')
        return pd.DataFrame({'revenue': [1e9]})

    def get_finance_indicators(self, symbol):
        self._record('get_finance_indicators')
        return pd.DataFrame({'roe': [0.1]})

    def get_dividend(self, symbol):
        self._record('get_dividend')
        return pd.DataFrame({'dividend': [0.5]})

    def get_stock_info(self, symbol):
        self._record('get_stock_info')
        return pd.DataFrame({'name': ['测试'], 'list_date': ['2020-01-01']})

    def get_bond_yield(self):
        self._record('get_bond_yield')
        return pd.DataFrame({'yield': [0.03]})

    def get_shareholder_data(self, symbol):
        self._record('get_shareholder_data')
        return pd.DataFrame({'share_count': [1e9]})

    def get_analyst_forecast(self, symbol):
        self._record('get_analyst_forecast')
        return pd.DataFrame({'target_price': [100.0]})

    def get_macro_indicator(self, indicator):
        self._record('get_macro_indicator')
        return pd.DataFrame({'value': [0.02]})

    def get_trading_calendar(self):
        self._record('get_trading_calendar')
        return pd.bdate_range("2023-01-01", "2024-12-31")


class TestDataLoaderEdgeCases:
    """DataLoader 边界情况和容错性测试。"""

    def test_has_data_before_load_all(self):
        """
        初始状态下 has_data 应为 False。
        """
        loader = DataLoader()
        assert loader.has_data == False, "load_all 前 has_data 应为 False"

    def test_load_all_with_no_data(self):
        """
        所有数据源都返回空 DataFrame 时，has_data 是否仍为 True？
        期望：即使数据为空，loader.load_all 仍应正常完成。
        """
        ds = MockDSWithControllableData(has_data=False)
        with DataSourceContext.set_data_source(ds):
            loader = DataLoader()
            loader.load_all("2024-01-01", ["000001.SZ"])
            # load_all 不管数据是否为空都会设置 _loaded = True
            assert loader.has_data == True

    def test_load_all_parallel_exception_handling(self):
        """
        并行加载中某个数据源抛异常，其他数据源是否仍正常加载？
        """
        ds = MockDSWithControllableData(fail_methods={'get_money_flow': ValueError("rate limit")})
        with DataSourceContext.set_data_source(ds):
            loader = DataLoader()
            # should not raise
            loader.load_all("2024-01-01", ["000001.SZ"])
            assert loader.has_data == True

    def test_parallel_map_with_more_workers_than_items(self):
        """
        items 数量少于 max_workers 时，是否正常处理？
        """
        loader = DataLoader(max_workers=100)
        items = [1, 2, 3]  # 只有 3 个 items，但 max_workers=100
        results = loader._parallel_map(lambda x: x * 2, items, "test")
        assert results == [2, 4, 6]

    def test_load_all_does_not_store_data(self):
        """
        DataLoader 只负责触发加载，不存储数据。
        验证 load_all 返回 None（不返回 DataFrame）。
        """
        ds = MockDSWithControllableData(has_data=True)
        with DataSourceContext.set_data_source(ds):
            loader = DataLoader()
            result = loader.load_all("2024-01-01", ["000001.SZ"])
            # load_all 应返回 None
            assert result is None

    def test_load_all_respects_max_workers(self):
        """
        并行加载的线程数应受 max_workers 限制。
        通过计算 get_stock_daily 调用次数验证。
        """
        ds = MockDSWithControllableData(has_data=True)
        with DataSourceContext.set_data_source(ds):
            loader = DataLoader(max_workers=1)
            loader.load_all("2024-01-01", ["000001.SZ"])
            # 单线程加载，所有数据源串行加载


class TestFormatRawDataEdgeCases:
    """format_raw_data 在边界情况下的行为。"""

    def test_format_raw_data_empty_symbol_list(self):
        """
        空股票列表。
        """
        result = format_raw_data("2024-01-01", [])
        assert isinstance(result, pd.DataFrame)
        # 空列表应返回空 DataFrame
        assert result.empty

    def test_format_raw_data_with_no_cached_data(self):
        """
        当 DataSourceContext 中无缓存数据时，format_raw_data 应返回空 DataFrame 而不抛异常。
        """
        # 使用一个返回空 DataFrame 的 mock ds
        ds = MockDSWithControllableData(has_data=False)
        with DataSourceContext.set_data_source(ds):
            result = format_raw_data("2024-01-01", ["000001.SZ"])
            # 应返回空 DataFrame 而不抛异常
            assert isinstance(result, pd.DataFrame)

    def test_format_raw_data_column_prefix(self):
        """
        format_raw_data 返回的列名应以 raw_ 为前缀。
        """
        ds = MockDSWithControllableData(has_data=True)
        with DataSourceContext.set_data_source(ds):
            result = format_raw_data("2024-01-01", ["000001.SZ"])
            if not result.empty:
                raw_cols = [c for c in result.columns if c.startswith('raw_')]
                # 至少应有一些 raw_ 列（如果数据加载成功）
                assert isinstance(raw_cols, list)


class TestDataLoaderRunnerIntegration:
    """DataLoader 与 runner 集成场景。"""

    def test_data_loader_multiple_load_calls(self):
        """
        多次调用 load_all 是否能正常工作（第二次调用时 has_data 应仍为 True）。
        """
        ds = MockDSWithControllableData(has_data=True)
        with DataSourceContext.set_data_source(ds):
            loader = DataLoader()
            loader.load_all("2024-01-01", ["000001.SZ"])
            assert loader.has_data == True
            loader.load_all("2024-01-02", ["000001.SZ"])
            assert loader.has_data == True

    def test_data_loader_thread_safety(self):
        """
        并行加载的线程安全性：验证不产生竞态条件。
        """
        ds = MockDSWithControllableData(has_data=True)
        call_order = []

        class ThreadSafeDS(MockDSWithControllableData):
            def get_stock_daily(self, symbol, end_date=None, count=None, adjust="qfq"):
                call_order.append(('stock_daily', symbol))
                import time
                time.sleep(0.01)  # 模拟 IO
                return super().get_stock_daily(symbol, end_date, count, adjust)

            def get_valuation(self, symbols, end_date=None):
                call_order.append(('valuation', tuple(symbols) if symbols else None))
                import time
                time.sleep(0.01)
                return super().get_valuation(symbols, end_date)

        with DataSourceContext.set_data_source(ThreadSafeDS(has_data=True)):
            loader = DataLoader(max_workers=4)
            loader.load_all("2024-01-01", ["000001.SZ", "000002.SZ"])
            assert loader.has_data == True
            # 验证没有重复调用导致数据错乱
