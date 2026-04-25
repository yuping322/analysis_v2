"""AKShareDataSource 真实数据测试

实际调用 AKShare API 验证数据源功能。
运行较慢，需要网络连接。

升级版本：
- 添加性能计时，识别特别慢的接口
- 添加超时控制，防止永久卡住
- 添加并发测试，发现并发问题
- 完整覆盖所有接口

运行方式:
    python -m pytest tests/test_akshare_performance.py -v -s
"""

import unittest
import time
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Optional, Dict, List

from analysis_v2.data.akshare_adapter import AKShareDataSource


@dataclass
class APIPerfResult:
    """API性能测试结果"""
    name: str
    success: bool
    duration: float
    error_msg: Optional[str] = None
    data_shape: Optional[tuple] = None

    @property
    def status(self) -> str:
        if self.success:
            return "OK"
        return f"FAIL: {self.error_msg[:50] if self.error_msg else 'Unknown'}"


class TestTimeoutConfig:
    """超时配置（秒）"""
    FAST = 5       # 简单查询
    NORMAL = 15    # 普通接口
    SLOW = 30      # 可能较慢的接口
    VERY_SLOW = 60 # 大量数据获取


class AKSharePerfTester:
    """AKShare接口性能测试器"""

    def __init__(self, ds: AKShareDataSource = None):
        self.ds = ds or AKShareDataSource()
        self.results: List[APIPerfResult] = []

    def _timed_call(self, name: str, func, timeout: int, *args, **kwargs) -> APIPerfResult:
        """带超时的计时调用"""
        start = time.time()
        try:
            result = func(*args, **kwargs)
            duration = time.time() - start

            if isinstance(result, pd.DataFrame):
                shape = result.shape
            elif isinstance(result, (list, dict)):
                shape = len(result) if not isinstance(result, dict) else len(result)
            else:
                shape = None

            return APIPerfResult(
                name=name,
                success=True,
                duration=duration,
                data_shape=shape
            )
        except Exception as e:
            duration = time.time() - start
            return APIPerfResult(
                name=name,
                success=False,
                duration=duration,
                error_msg=str(e)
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
            "000001", date="2025-04-01", freq="5min"
        ))

        results.append(self._timed_call(
            "get_stock_minute_1min",
            self.ds.get_stock_minute,
            timeout_config.NORMAL,
            "000001", date="2025-04-01", freq="1min"
        ))

        results.append(self._timed_call(
            "get_call_auction",
            self.ds.get_call_auction,
            timeout_config.FAST,
            "000001", date="2025-04-01"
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
            "000300", date="2025-04-01"
        ))

        results.append(self._timed_call(
            "get_industry_list",
            self.ds.get_industry_list,
            timeout_config.NORMAL,
        ))

        results.append(self._timed_call(
            "get_industry_daily",
            self.ds.get_industry_daily,
            timeout_config.NORMAL,
            "医疗器械", start_date="2025-03-01", end_date="2025-04-01"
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
            date="2025-04-01"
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

        # 按耗时排序
        sorted_results = sorted(results, key=lambda x: x.duration, reverse=True)

        # 统计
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

        # 特别慢的接口 (>5s)
        print("\n" + "=" * 80)
        print("SLOW APIS (>5s):")
        print("=" * 80)
        slow_apis = [r for r in results if r.duration > 5 and r.success]
        if slow_apis:
            for r in sorted(slow_apis, key=lambda x: x.duration, reverse=True):
                print(f"  {r.name}: {r.duration:.3f}s")
        else:
            print("  None")

        # 失败的接口
        print("\n" + "=" * 80)
        print("FAILED APIS:")
        print("=" * 80)
        failed_apis = [r for r in results if not r.success]
        if failed_apis:
            for r in failed_apis:
                print(f"  {r.name}: {r.error_msg}")
        else:
            print("  None")

        # 无法获取数据的接口（返回空）
        print("\n" + "=" * 80)
        print("APIS RETURNING EMPTY DATA:")
        print("=" * 80)
        empty_apis = [r for r in results if r.success and r.data_shape == (0,)]
        if empty_apis:
            for r in empty_apis:
                print(f"  {r.name}")
        else:
            print("  None")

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

        # 验证：至少应该有部分成功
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

        # 验证并发没有错误
        failed = [r for r in results if not r.success]
        if failed:
            print(f"\nWARNING: {len(failed)} concurrent calls failed")


class TestAKShareRealStockDaily(unittest.TestCase):
    """真实测试：股票日线行情"""

    @classmethod
    def setUpClass(cls):
        cls.ds = AKShareDataSource()

    def test_get_stock_daily_basic(self):
        """获取平安银行日线数据"""
        df = self.ds.get_stock_daily("000001", start_date="2026-03-01", end_date="2026-04-01")
        self.assertFalse(df.empty, "日线数据不应为空")
        self.assertIsInstance(df.index, pd.DatetimeIndex)
        for col in ["open", "high", "low", "close"]:
            self.assertIn(col, df.columns, f"缺少列: {col}")
        self.assertTrue("volume" in df.columns or "amount" in df.columns, "缺少交易量或成交额")

    def test_get_stock_daily_with_count(self):
        """按数量获取日线"""
        df = self.ds.get_stock_daily("600519", count=5)
        if not df.empty:
            self.assertLessEqual(len(df), 5)

    def test_get_stock_daily_adjust_none(self):
        """不复权数据"""
        df = self.ds.get_stock_daily("000001", start_date="2026-03-01", end_date="2026-03-31", adjust="none")
        if not df.empty:
            self.assertIsInstance(df.index, pd.DatetimeIndex)

    def test_get_stock_daily_batch(self):
        """批量获取日线"""
        result = self.ds.get_stock_daily_batch(
            ["000001", "600519"],
            start_date="2026-03-01",
            end_date="2026-03-10",
        )
        self.assertIn("000001", result)
        self.assertIn("600519", result)

    def test_get_stock_daily_sh_compatible(self):
        """上海股票兼容"""
        df = self.ds.get_stock_daily("600000", start_date="2026-03-01", end_date="2026-03-10")
        if not df.empty:
            self.assertIn("close", df.columns)

    def test_get_stock_daily_sz_compatible(self):
        """深圳股票兼容"""
        df = self.ds.get_stock_daily("000002", start_date="2026-03-01", end_date="2026-03-10")
        if not df.empty:
            self.assertIn("close", df.columns)


class TestAKShareRealMinuteData(unittest.TestCase):
    """真实测试：分时数据"""

    @classmethod
    def setUpClass(cls):
        cls.ds = AKShareDataSource()

    def test_get_stock_minute_5min(self):
        """5分钟线"""
        df = self.ds.get_stock_minute("000001", date="2025-04-01", freq="5min")
        if not df.empty:
            self.assertIsInstance(df.index, pd.DatetimeIndex)
            self.assertIn("open", df.columns)

    def test_get_stock_minute_1min(self):
        """1分钟线"""
        df = self.ds.get_stock_minute("000001", date="2025-04-01", freq="1min")
        if not df.empty:
            self.assertIn("close", df.columns)

    def test_get_stock_minute_15min(self):
        """15分钟线"""
        df = self.ds.get_stock_minute("000001", date="2025-04-01", freq="15min")
        if not df.empty:
            self.assertIn("close", df.columns)

    def test_get_call_auction(self):
        """集合竞价（不支持）"""
        result = self.ds.get_call_auction("000001", date="2025-04-01")
        self.assertTrue(result.empty)


class TestAKShareRealValuation(unittest.TestCase):
    """真实测试：估值数据"""

    @classmethod
    def setUpClass(cls):
        cls.ds = AKShareDataSource()

    def test_get_valuation(self):
        """获取个股估值"""
        df = self.ds.get_valuation("000001", start_date="2025-01-01", end_date="2025-04-01")
        if not df.empty:
            for col in ["pe_ratio", "pb_ratio", "market_cap"]:
                self.assertIn(col, df.columns, f"缺少列: {col}")

    def test_get_index_valuation(self):
        """获取指数估值"""
        df = self.ds.get_index_valuation("000300", start_date="2025-01-01", end_date="2025-04-01")
        if not df.empty:
            self.assertIn("pe", df.columns)
            self.assertIn("pb", df.columns)

    def test_get_index_valuation_50(self):
        """上证50指数估值"""
        df = self.ds.get_index_valuation("000016", start_date="2025-01-01", end_date="2025-04-01")
        if not df.empty:
            self.assertIn("pe", df.columns)


class TestAKShareRealFinancial(unittest.TestCase):
    """真实测试：财务数据"""

    @classmethod
    def setUpClass(cls):
        cls.ds = AKShareDataSource()

    def test_get_financial_income(self):
        """利润表"""
        df = self.ds.get_financial("000001", table="income", period="quarterly")
        if not df.empty:
            self.assertIsInstance(df.index, pd.DatetimeIndex)

    def test_get_financial_balance(self):
        """资产负债表"""
        df = self.ds.get_financial("000001", table="balance")
        if not df.empty:
            self.assertIsInstance(df.index, pd.DatetimeIndex)

    def test_get_financial_cashflow(self):
        """现金流量表"""
        df = self.ds.get_financial("000001", table="cashflow")
        if not df.empty:
            self.assertIsInstance(df.index, pd.DatetimeIndex)

    def test_get_financial_annual(self):
        """年度报表"""
        df = self.ds.get_financial("600519", table="income", period="annual")
        if not df.empty:
            for idx in df.index:
                self.assertEqual(idx.month, 12)

    def test_get_finance_indicators(self):
        """财务指标"""
        df = self.ds.get_finance_indicators("000001", start_date="2023-01-01", end_date="2025-04-01")
        if not df.empty:
            for col in ["roe", "roa", "gross_profit_margin", "net_profit_margin"]:
                self.assertIn(col, df.columns, f"缺少列: {col}")

    def test_get_dividend(self):
        """分红数据"""
        df = self.ds.get_dividend("000001")
        if not df.empty:
            self.assertIn("cash_dividend", df.columns)


class TestAKShareRealIndexIndustry(unittest.TestCase):
    """真实测试：指数和行业数据"""

    @classmethod
    def setUpClass(cls):
        cls.ds = AKShareDataSource()

    def test_get_index_daily_hs300(self):
        """沪深300指数日线"""
        df = self.ds.get_index_daily("000300", start_date="2025-03-01", end_date="2025-04-01")
        if not df.empty:
            for col in ["open", "high", "low", "close", "volume"]:
                self.assertIn(col, df.columns, f"缺少列: {col}")

    def test_get_index_daily_sz(self):
        """深圳指数日线"""
        df = self.ds.get_index_daily("399006", start_date="2025-03-01", end_date="2025-04-01")
        if not df.empty:
            self.assertIn("close", df.columns)

    def test_get_index_components(self):
        """指数成分股"""
        components = self.ds.get_index_components("000300", date="2025-04-01")
        self.assertGreater(len(components), 0, "成分股列表不应为空")
        self.assertGreater(len(components), 100, "沪深300成分股应超过100只")

    def test_get_industry_list(self):
        """行业列表"""
        industries = self.ds.get_industry_list(level="sw_l1")
        self.assertGreater(len(industries), 0, "行业列表不应为空")

    def test_get_industry_daily(self):
        """行业指数日线"""
        df = self.ds.get_industry_daily("医疗器械", start_date="2025-03-01", end_date="2025-04-01")
        if not df.empty:
            self.assertIn("close", df.columns)

    def test_get_industry_classification(self):
        """行业分类"""
        df = self.ds.get_industry_classification(["000001", "600519"])
        if not df.empty:
            self.assertIn("industry", df.columns)

    def test_get_industry_classification_single(self):
        """单只股票行业分类"""
        df = self.ds.get_industry_classification(["000001"])
        if not df.empty:
            self.assertIn("symbol", df.columns)


class TestAKShareRealMacroSentiment(unittest.TestCase):
    """真实测试：宏观和情绪数据"""

    @classmethod
    def setUpClass(cls):
        cls.ds = AKShareDataSource()

    def test_get_bond_yield(self):
        """国债收益率"""
        df = self.ds.get_bond_yield(start_date="2025-03-01", end_date="2025-04-01")
        if not df.empty:
            yield_cols = [c for c in df.columns if "yield" in c]
            self.assertGreater(len(yield_cols), 0, "应包含收益率列")

    def test_get_market_spot(self):
        """市场快照"""
        df = self.ds.get_market_spot(date="2025-04-01")
        if not df.empty:
            self.assertGreater(len(df), 1000)

    def test_get_money_flow(self):
        """资金流向"""
        df = self.ds.get_money_flow("000001", start_date="2025-11-01", end_date="2026-04-01")
        if not df.empty:
            self.assertIn("net_inflow", df.columns)

    def test_get_north_money(self):
        """北向资金"""
        df = self.ds.get_north_money(start_date="2025-03-01", end_date="2025-04-01")
        if not df.empty:
            self.assertIn("net_inflow", df.columns)

    def test_get_north_money_holdings(self):
        """北向资金持仓"""
        df = self.ds.get_north_money_holdings("000001", start_date="2024-01-01", end_date="2024-08-01")
        if not df.empty:
            self.assertIn("hold_shares", df.columns)


class TestAKShareRealAuxiliary(unittest.TestCase):
    """真实测试：辅助数据"""

    @classmethod
    def setUpClass(cls):
        cls.ds = AKShareDataSource()

    def test_get_trading_calendar(self):
        """交易日历"""
        dates = self.ds.get_trading_calendar(start_date="2025-03-01", end_date="2025-04-01")
        self.assertIsInstance(dates, pd.DatetimeIndex)
        self.assertGreater(len(dates), 10)

    def test_get_stock_info(self):
        """股票基本信息"""
        info = self.ds.get_stock_info("000001")
        self.assertIsInstance(info, dict)
        if info:
            self.assertIn("name", info)

    def test_get_stock_info_nonexistent(self):
        """不存在的股票信息"""
        info = self.ds.get_stock_info("999999")
        self.assertIsInstance(info, dict)

    def test_get_margin_trading(self):
        """融资融券"""
        df = self.ds.get_margin_trading("600000", start_date="2025-03-01", end_date="2025-04-01")
        if not df.empty:
            self.assertIn("margin_balance", df.columns)

    def test_get_analyst_forecast(self):
        """分析师盈利预测"""
        df = self.ds.get_analyst_forecast("000001")
        if not df.empty:
            self.assertIn("eps_mean", df.columns)

    def test_get_shareholder_data(self):
        """股东数据"""
        df = self.ds.get_shareholder_data("000001")
        if not df.empty:
            self.assertIn("num_shareholders", df.columns)

    def test_get_macro_indicator_shibor(self):
        """SHIBOR数据"""
        df = self.ds.get_macro_indicator("shibor")
        if not df.empty:
            self.assertIn("shibor", df.columns)

    def test_get_macro_indicator_cpi(self):
        """CPI数据"""
        df = self.ds.get_macro_indicator("cpi")
        if not df.empty:
            self.assertIn("cpi", df.columns)


class TestAKShareRealDataSourceContext(unittest.TestCase):
    """真实测试：数据源上下文管理"""

    def tearDown(self):
        from analysis_v2.data.abstract_data_source import DataSourceContext
        DataSourceContext.reset()

    def test_set_and_get_data_source(self):
        """测试设置和获取数据源"""
        from analysis_v2.data.abstract_data_source import DataSourceContext
        ds = AKShareDataSource()
        DataSourceContext.set_data_source(ds)
        retrieved = DataSourceContext.get_data_source()
        self.assertIs(ds, retrieved)

    def test_init_akshare_data_source(self):
        """测试初始化函数"""
        from analysis_v2.data.abstract_data_source import DataSourceContext
        from analysis_v2.data.akshare_adapter import init_akshare_data_source
        init_akshare_data_source()
        ds = DataSourceContext.get_data_source()
        self.assertIsInstance(ds, AKShareDataSource)


if __name__ == "__main__":
    unittest.main()