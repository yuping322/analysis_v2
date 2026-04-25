"""因子真实数据测试

用真实数据测试因子，保证能跑通。
运行较慢，需要网络连接。

运行方式:
    python -m pytest tests/test_factors_real.py -v
"""

import unittest
import time
import pandas as pd
from analysis_v2.data.akshare_adapter import AKShareDataSource
from analysis_v2.core.interface import DataSourceContext
from analysis_v2.factors import FactorAPI
from analysis_v2.factors.base import FactorRegistry


class TestFactorsRealData(unittest.TestCase):
    """用真实数据测试因子"""

    @classmethod
    def setUpClass(cls):
        cls.ds = AKShareDataSource()
        DataSourceContext.set_data_source(cls.ds)
        cls.api = FactorAPI()
        cls.symbol = "000001"
        cls.end_date = "2026-04-01"
        cls.count = 20

    @classmethod
    def tearDownClass(cls):
        DataSourceContext.reset()

    def test_list_all_factors(self):
        """列出所有注册的因子"""
        factors = FactorRegistry.list_factors()
        categories = FactorRegistry.list_categories()
        print(f"\n共注册 {len(factors)} 个因子，分为 {len(categories)} 类:")
        print(f"类别: {categories}")
        self.assertGreater(len(factors), 0)

    def test_basic_price_factors(self):
        """测试基本价格因子"""
        factors = ["close", "open", "high", "low", "volume"]
        for name in factors:
            factor = FactorRegistry.get(name)
            if factor:
                try:
                    result = factor.compute(self.symbol, end_date=self.end_date, count=self.count)
                    print(f"  ✓ {name}: {len(result)} values")
                    self.assertFalse(result.empty)
                except Exception as e:
                    print(f"  ✗ {name}: {str(e)[:60]}")
                    raise

    def test_technical_factors_ma(self):
        """测试MA因子"""
        for name in ["ma_5", "ma_10", "ma_20"]:
            factor = FactorRegistry.get(name)
            if factor:
                result = factor.compute(self.symbol, end_date=self.end_date, count=self.count)
                print(f"  ✓ {name}: {len(result)} values")
                self.assertFalse(result.empty)

    def test_technical_factors_ema(self):
        """测试EMA因子"""
        for name in ["ema_12", "ema_26"]:
            factor = FactorRegistry.get(name)
            if factor:
                result = factor.compute(self.symbol, end_date=self.end_date, count=self.count)
                print(f"  ✓ {name}: {len(result)} values")
                self.assertFalse(result.empty)

    def test_technical_rsi(self):
        """测试RSI因子"""
        for name in ["rsi_6", "rsi_14"]:
            factor = FactorRegistry.get(name)
            if factor:
                result = factor.compute(self.symbol, end_date=self.end_date, count=self.count)
                print(f"  ✓ {name}: {len(result)} values")
                self.assertFalse(result.empty)

    def test_factor_api_basic(self):
        """FactorAPI基本测试"""
        result = self.api.get_factors(
            securities=[self.symbol],
            factors=["ma_5", "rsi_14"],
            end_date=self.end_date,
            count=10,
        )
        print(f"\nFactorAPI: {type(result).__name__}")
        df = result.to_wide()
        print(f"结果: {df.shape}")
        print(df.head())
        self.assertFalse(df.empty)


if __name__ == "__main__":
    unittest.main()
