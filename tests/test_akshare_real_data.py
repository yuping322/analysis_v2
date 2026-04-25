"""AKShareDataSource 真实数据测试

实际调用 AKShare API 验证数据源功能。
运行较慢，需要网络连接。

运行方式:
    python -m pytest tests/test_akshare_real_data.py -v
"""

import unittest
import time
import pandas as pd
from analysis_v2.data.akshare_adapter import AKShareDataSource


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
