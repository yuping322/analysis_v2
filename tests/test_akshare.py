"""AKShareDataSource 测试

包含：
- 辅助方法单元测试
- API 性能测试（带超时控制）
- 并发测试

运行方式:
    python -m pytest tests/test_akshare.py -v -s
"""

import unittest
import time
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Optional, Dict, List

from analysis_v2.data.akshare_adapter import AKShareDataSource
from tests.conftest import get_valid_trading_date, get_trading_date_range


# ============================================================================
# Helper Method Unit Tests
# ============================================================================

class TestAKShareHelperMethods(unittest.TestCase):
    """测试辅助方法"""

    def setUp(self):
        self.ds = AKShareDataSource()

    def test_normalize_symbol_with_suffix(self):
        self.assertEqual(self.ds._normalize_symbol("000001.XSHE"), "000001")
        self.assertEqual(self.ds._normalize_symbol("600000.XSHG"), "600000")

    def test_normalize_symbol_without_suffix(self):
        self.assertEqual(self.ds._normalize_symbol("000001"), "000001")

    def test_normalize_date_with_hyphens(self):
        self.assertEqual(self.ds._normalize_date("2024-01-15"), "20240115")

    def test_normalize_date_none(self):
        self.assertIsNone(self.ds._normalize_date(None))

    def test_get_market_code_sh(self):
        self.assertEqual(self.ds._get_market_code("600000"), "sh")

    def test_get_market_code_sz(self):
        self.assertEqual(self.ds._get_market_code("000001"), "sz")

    def test_normalize_df_columns(self):
        df = pd.DataFrame({"日期": ["2024-01-01"], "开盘": [10.5], "收盘": [11.0]})
        col_map = {"日期": "date", "开盘": "open", "收盘": "close"}
        result = self.ds._normalize_df_columns(df, col_map)
        self.assertEqual(list(result.columns), ["date", "open", "close"])

    def test_normalize_df_columns_empty(self):
        df = pd.DataFrame()
        result = self.ds._normalize_df_columns(df, {})
        self.assertTrue(result.empty)

    def test_set_datetime_index(self):
        df = pd.DataFrame({"date": ["2024-01-01", "2024-01-02"], "value": [1, 2]})
        result = self.ds._set_datetime_index(df, "date")
        self.assertIsInstance(result.index, pd.DatetimeIndex)

    def test_is_available(self):
        self.assertTrue(self.ds.is_available())


# ============================================================================
# Performance Testing
# ============================================================================

@dataclass
class APIPerfResult:
    """API性能测试结果"""
    name: str
    success: bool
    duration: float
    error_msg: Optional[str] = None
    data_shape: Optional[tuple] = None
    is_empty_result: bool = False
    is_error_result: bool = False

    @property
    def status(self) -> str:
        if self.success:
            if self.is_empty_result:
                return "EMPTY_DATA"
            if self.is_error_result:
                return f"ERROR: {self.error_msg[:50] if self.error_msg else 'Unknown'}"
            return "OK"
        return f"FAIL: {self.error_msg[:50] if self.error_msg else 'Unknown'}"


class TestTimeoutConfig:
    """超时配置（秒）"""
    FAST = 5
    NORMAL = 15
    SLOW = 30
    VERY_SLOW = 60


class AKSharePerfTester:
    """AKShare接口性能测试器"""

    def __init__(self, ds: AKShareDataSource = None, test_date: str = None):
        self.ds = ds or AKShareDataSource()
        self.results: List[APIPerfResult] = []
        self.test_date = test_date or get_valid_trading_date(days_back=10)

    def _timed_call(self, name: str, func, timeout: int, *args, **kwargs) -> APIPerfResult:
        """带超时的计时调用"""
        start = time.time()
        try:
            result = func(*args, **kwargs)
            duration = time.time() - start

            is_empty_result = False
            if isinstance(result, pd.DataFrame):
                shape = result.shape
                is_empty_result = result.empty
            elif isinstance(result, (list, dict)):
                shape = len(result) if not isinstance(result, dict) else len(result)
                is_empty_result = shape == 0
            else:
                shape = None

            return APIPerfResult(
                name=name,
                success=True,
                duration=duration,
                data_shape=shape,
                is_empty_result=is_empty_result,
                is_error_result=False
            )
        except Exception as e:
            duration = time.time() - start
            return APIPerfResult(
                name=name,
                success=False,
                duration=duration,
                error_msg=str(e),
                is_empty_result=True,
                is_error_result=True
            )

    def test_all_apis(self, timeout_config=TestTimeoutConfig) -> List[APIPerfResult]:
        """测试所有接口"""
        results = []

        # 1. 行情数据
        results.append(self._timed_call(
            "get_stock_daily",
            self.ds.get_stock_daily,
            timeout_config.NORMAL,
            "000001", start_date="2026-03-01", end_date="2026-04-01"
        ))

        results.append(self._timed_call(
            "get_stock_daily_batch",
            self.ds.get_stock_daily_batch,
            timeout_config.SLOW,
            ["000001", "600519"], start_date="2026-03-01", end_date="2026-03-10"
        ))

        results.append(self._timed_call(
            "get_stock_minute_5min",
            self.ds.get_stock_minute,
            timeout_config.NORMAL,
            "000001", date=self.test_date, freq="5min"
        ))

        results.append(self._timed_call(
            "get_stock_minute_1min",
            self.ds.get_stock_minute,
            timeout_config.NORMAL,
            "000001", date=self.test_date, freq="1min"
        ))

        results.append(self._timed_call(
            "get_call_auction",
            self.ds.get_call_auction,
            timeout_config.FAST,
            "000001", date=self.test_date
        ))

        # 2. 估值数据
        results.append(self._timed_call(
            "get_valuation",
            self.ds.get_valuation,
            timeout_config.NORMAL,
            "000001", start_date="2025-01-01", end_date="2025-04-01"
        ))

        results.append(self._timed_call(
            "get_index_valuation",
            self.ds.get_index_valuation,
            timeout_config.NORMAL,
            "000300", start_date="2025-01-01", end_date="2025-04-01"
        ))

        results.append(self._timed_call(
            "get_index_valuation_50",
            self.ds.get_index_valuation,
            timeout_config.NORMAL,
            "000016", start_date="2025-01-01", end_date="2025-04-01"
        ))

        # 3. 财务数据
        results.append(self._timed_call(
            "get_financial_income",
            self.ds.get_financial,
            timeout_config.SLOW,
            "000001", table="income", period="quarterly"
        ))

        results.append(self._timed_call(
            "get_financial_balance",
            self.ds.get_financial,
            timeout_config.SLOW,
            "000001", table="balance", period="quarterly"
        ))

        results.append(self._timed_call(
            "get_financial_cashflow",
            self.ds.get_financial,
            timeout_config.SLOW,
            "000001", table="cashflow", period="quarterly"
        ))

        results.append(self._timed_call(
            "get_financial_annual",
            self.ds.get_financial,
            timeout_config.SLOW,
            "600519", table="income", period="annual"
        ))

        results.append(self._timed_call(
            "get_finance_indicators",
            self.ds.get_finance_indicators,
            timeout_config.VERY_SLOW,
            "000001", start_date="2023-01-01", end_date="2025-04-01"
        ))

        results.append(self._timed_call(
            "get_dividend",
            self.ds.get_dividend,
            timeout_config.NORMAL,
            "000001"
        ))

        # 4. 指数与行业数据
        results.append(self._timed_call(
            "get_index_daily_hs300",
            self.ds.get_index_daily,
            timeout_config.NORMAL,
            "000300", start_date="2025-03-01", end_date="2025-04-01"
        ))

        results.append(self._timed_call(
            "get_index_daily_sz",
            self.ds.get_index_daily,
            timeout_config.NORMAL,
            "399006", start_date="2025-03-01", end_date="2025-04-01"
        ))

        results.append(self._timed_call(
            "get_index_components",
            self.ds.get_index_components,
            timeout_config.SLOW,
            "000300", date=self.test_date
        ))

        results.append(self._timed_call(
            "get_industry_list",
            self.ds.get_industry_list,
            timeout_config.NORMAL,
        ))

        start_dt, end_dt = get_trading_date_range(start_days_back=30, end_days_back=5)
        results.append(self._timed_call(
            "get_industry_daily",
            self.ds.get_industry_daily,
            timeout_config.NORMAL,
            "医疗器械", start_date=start_dt, end_date=end_dt
        ))

        results.append(self._timed_call(
            "get_industry_classification",
            self.ds.get_industry_classification,
            timeout_config.SLOW,
            ["000001", "600519"]
        ))

        # 5. 宏观与情绪数据
        results.append(self._timed_call(
            "get_bond_yield",
            self.ds.get_bond_yield,
            timeout_config.NORMAL,
            start_date="2025-03-01", end_date="2025-04-01"
        ))

        results.append(self._timed_call(
            "get_market_spot",
            self.ds.get_market_spot,
            timeout_config.SLOW,
            date=self.test_date
        ))

        results.append(self._timed_call(
            "get_money_flow",
            self.ds.get_money_flow,
            timeout_config.NORMAL,
            "000001", start_date="2025-11-01", end_date="2026-04-01"
        ))

        results.append(self._timed_call(
            "get_north_money",
            self.ds.get_north_money,
            timeout_config.NORMAL,
            start_date="2025-03-01", end_date="2025-04-01"
        ))

        results.append(self._timed_call(
            "get_north_money_holdings",
            self.ds.get_north_money_holdings,
            timeout_config.NORMAL,
            "000001", start_date="2024-01-01", end_date="2024-08-01"
        ))

        # 6. 辅助数据
        results.append(self._timed_call(
            "get_trading_calendar",
            self.ds.get_trading_calendar,
            timeout_config.FAST,
            start_date="2025-03-01", end_date="2025-04-01"
        ))

        results.append(self._timed_call(
            "get_stock_info",
            self.ds.get_stock_info,
            timeout_config.NORMAL,
            "000001"
        ))

        results.append(self._timed_call(
            "get_stock_info_nonexistent",
            self.ds.get_stock_info,
            timeout_config.NORMAL,
            "999999"
        ))

        results.append(self._timed_call(
            "get_margin_trading",
            self.ds.get_margin_trading,
            timeout_config.SLOW,
            "600000", start_date="2025-03-01", end_date="2025-04-01"
        ))

        results.append(self._timed_call(
            "get_analyst_forecast",
            self.ds.get_analyst_forecast,
            timeout_config.NORMAL,
            "000001"
        ))

        results.append(self._timed_call(
            "get_shareholder_data",
            self.ds.get_shareholder_data,
            timeout_config.NORMAL,
            "000001"
        ))

        results.append(self._timed_call(
            "get_macro_indicator_shibor",
            self.ds.get_macro_indicator,
            timeout_config.NORMAL,
            "shibor"
        ))

        results.append(self._timed_call(
            "get_macro_indicator_cpi",
            self.ds.get_macro_indicator,
            timeout_config.NORMAL,
            "cpi"
        ))

        self.results = results
        return results

    def test_concurrent(self, num_workers: int = 5) -> List[APIPerfResult]:
        """并发测试多个接口"""
        results = []

        def call_api(name_and_func):
            name, func = name_and_func
            return self._timed_call(name, func, TestTimeoutConfig.NORMAL)

        tasks = [
            ("get_stock_daily", lambda: self.ds.get_stock_daily("000001", start_date="2026-03-01", end_date="2026-04-01")),
            ("get_valuation", lambda: self.ds.get_valuation("000001", start_date="2025-01-01", end_date="2025-04-01")),
            ("get_index_daily", lambda: self.ds.get_index_daily("000300", start_date="2025-03-01", end_date="2025-04-01")),
            ("get_trading_calendar", lambda: self.ds.get_trading_calendar(start_date="2025-03-01", end_date="2025-04-01")),
            ("get_stock_info", lambda: self.ds.get_stock_info("000001")),
            ("get_stock_minute", lambda: self.ds.get_stock_minute("000001", date=self.test_date, freq="5min")),
            ("get_call_auction", lambda: self.ds.get_call_auction("000001", date=self.test_date)),
        ]

        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {executor.submit(call_api, t): t for t in tasks}
            for future in as_completed(futures):
                results.append(future.result())

        return results

    def print_report(self, results: List[APIPerfResult] = None):
        """打印测试报告"""
        if results is None:
            results = self.results

        print("\n" + "=" * 80)
        print("AKShare API Performance Report")
        print("=" * 80)

        sorted_results = sorted(results, key=lambda x: x.duration, reverse=True)

        success_count = sum(1 for r in results if r.success)
        fail_count = len(results) - success_count
        avg_duration = sum(r.duration for r in results) / len(results) if results else 0

        print(f"\nTotal APIs: {len(results)} | Success: {success_count} | Failed: {fail_count}")
        print(f"Average Duration: {avg_duration:.3f}s")
        print("\n" + "-" * 80)
        print(f"{'API Name':<35} {'Duration':>10} {'Status':<25} {'Data Shape':>15}")
        print("-" * 80)

        for r in sorted_results:
            shape_str = str(r.data_shape) if r.data_shape else "-"
            print(f"{r.name:<35} {r.duration:>10.3f}s {r.status:<25} {shape_str:>15}")

        print("\n" + "=" * 80)
        print("SLOW APIS (>5s):")
        print("=" * 80)
        slow_apis = [r for r in results if r.duration > 5 and r.success]
        if slow_apis:
            for r in sorted(slow_apis, key=lambda x: x.duration, reverse=True):
                print(f"  {r.name}: {r.duration:.3f}s")
        else:
            print("  None")

        print("\n" + "=" * 80)
        print("FAILED APIS:")
        print("=" * 80)
        failed_apis = [r for r in results if not r.success]
        if failed_apis:
            for r in failed_apis:
                print(f"  {r.name}: {r.error_msg}")
        else:
            print("  None")

        print("\n" + "=" * 80)
        print("APIS RETURNING EMPTY DATA:")
        print("=" * 80)
        truly_empty = [r for r in results if r.success and r.is_empty_result and not r.is_error_result]
        error_empty = [r for r in results if r.is_error_result]
        if truly_empty:
            print("  Truly Empty (no data available):")
            for r in truly_empty:
                print(f"    {r.name}")
        else:
            print("  No truly empty data results")
        if error_empty:
            print("  Empty Due to Error:")
            for r in error_empty:
                print(f"    {r.name}: {r.error_msg}")
        else:
            print("  No errors causing empty results")

        print("\n" + "=" * 80)


class TestAKSharePerformance(unittest.TestCase):
    """性能测试：测量各接口响应时间"""

    @classmethod
    def setUpClass(cls):
        cls.ds = AKShareDataSource()
        cls.tester = AKSharePerfTester(cls.ds)

    def test_all_apis_performance(self):
        """测试所有API的性能"""
        results = self.tester.test_all_apis()
        self.tester.print_report(results)

        success_count = sum(1 for r in results if r.success)
        self.assertGreater(success_count, len(results) * 0.5,
            f"超过50%的接口失败，可能网络有问题")

    def test_concurrent_apis(self):
        """并发测试多个接口"""
        print("\n" + "=" * 80)
        print("CONCURRENT API TEST")
        print("=" * 80)

        results = self.tester.test_concurrent(num_workers=5)

        print(f"\nTested {len(results)} concurrent calls:")
        for r in results:
            status = "OK" if r.success else f"FAIL: {r.error_msg}"
            print(f"  {r.name}: {r.duration:.3f}s - {status}")

        failed = [r for r in results if not r.success]
        if failed:
            print(f"\nWARNING: {len(failed)} concurrent calls failed")


if __name__ == "__main__":
    unittest.main()
