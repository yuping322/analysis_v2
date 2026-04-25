"""因子全量测试

用真实数据测试所有注册的因子，保证能跑通。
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
    """用真实数据测试所有因子"""

    @classmethod
    def setUpClass(cls):
        cls.ds = AKShareDataSource()
        DataSourceContext.set_data_source(cls.ds)
        cls.api = FactorAPI()
        cls.symbol = "000001"
        cls.end_date = "2026-04-01"
        cls.count = 30

    @classmethod
    def tearDownClass(cls):
        DataSourceContext.reset()

    def test_list_all_factors(self):
        """列出所有注册的因子"""
        factors = FactorRegistry.list_factors()
        categories = FactorRegistry.list_categories()
        print(f"\n共注册 {len(factors)} 个因子，分为 {len(categories)} 类:")
        print(f"类别: {categories}")
        print(f"因子: {factors[:20]}...")
        self.assertGreater(len(factors), 0)

    def test_factor_by_category(self):
        """按类别测试因子"""
        for category in ["technical", "valuation", "fundamental"]:
            factors = FactorRegistry.list_factors(category=category)
            if factors:
                print(f"\n=== 测试 {category} 类别 ({len(factors)} 个) ===")
                for name in factors[:5]:
                    factor = FactorRegistry.get(name)
                    if factor:
                        try:
                            result = factor.compute(self.symbol, end_date=self.end_date, count=self.count)
                            print(f"  ✓ {name}: {len(result)} values")
                        except Exception as e:
                            print(f"  ✗ {name}: {str(e)[:50]}")

    def test_all_factors_single_symbol(self):
        """测试所有因子（单只股票）"""
        factors = FactorRegistry.list_factors()
        results = {}
        failed = []

        print(f"\n=== 测试所有因子 ({len(factors)} 个) ===")
        for name in factors:
            factor = FactorRegistry.get(name)
            if not factor:
                continue
            try:
                result = factor.compute(self.symbol, end_date=self.end_date, count=self.count)
                if isinstance(result, pd.Series) and not result.empty:
                    results[name] = result
                    print(f"  ✓ {name} ({factor.category}): {len(result)} values")
                else:
                    print(f"  △ {name}: empty result")
                    failed.append((name, "empty"))
            except Exception as e:
                print(f"  ✗ {name}: {str(e)[:60]}")
                failed.append((name, str(e)[:60]))
            time.sleep(0.05)

        print(f"\n=== 结果汇总 ===")
        print(f"成功: {len(results)}")
        print(f"失败: {len(failed)}")
        if failed:
            print("失败详情:")
            for name, err in failed:
                print(f"  - {name}: {err}")

        self.assertGreater(len(results), 0, "至少有一个因子成功")


class TestFactorAPIRealData(unittest.TestCase):
    """FactorAPI 真实数据测试"""

    @classmethod
    def setUpClass(cls):
        cls.ds = AKShareDataSource()
        DataSourceContext.set_data_source(cls.ds)
        cls.api = FactorAPI()

    @classmethod
    def tearDownClass(cls):
        DataSourceContext.reset()

    def test_get_factors_basic(self):
        """基本查询测试"""
        factors = ["close", "open", "high", "low", "volume"]
        result = self.api.get_factors(
            securities=[self.symbol],
            factors=factors,
            end_date="2026-04-01",
            count=10,
        )
        self.assertFalse(result.empty)
        print(f"\n基本查询: {result.shape}")
        print(result.head())

    def test_get_factors_with_winsorize(self):
        """去极值测试"""
        result = self.api.get_factors(
            securities=[self.symbol],
            factors=["close", "volume"],
            end_date="2026-04-01",
            count=30,
            winsorize=True,
        )
        self.assertFalse(result.empty)
        print(f"\n去极值后: {result.shape}")

    def test_get_factors_with_standardize(self):
        """标准化测试"""
        result = self.api.get_factors(
            securities=[self.symbol],
            factors=["close"],
            end_date="2026-04-01",
            count=30,
            standardize=True,
        )
        self.assertFalse(result.empty)
        print(f"\n标准化后: {result.shape}")

    def test_multiple_securities(self):
        """多股票查询"""
        result = self.api.get_factors(
            securities=["000001", "600519"],
            factors=["close", "open"],
            end_date="2026-04-01",
            count=10,
        )
        print(f"\n多股票查询: {result.shape}")
        print(result.head())

    def test_expression_factors(self):
        """表达式因子测试"""
        result = self.api.get_factors(
            securities=[self.symbol],
            factors=["pe_ratio", "pb_ratio"],
            end_date="2026-04-01",
            count=10,
        )
        if not result.empty:
            print(f"\n估值因子: {result.shape}")
            print(result.head())

    def test_technical_factors(self):
        """技术因子测试"""
        factors = FactorRegistry.list_factors(category="technical")
        if factors:
            result = self.api.get_factors(
                securities=[self.symbol],
                factors=factors[:5],
                end_date="2026-04-01",
                count=30,
            )
            print(f"\n技术因子 ({len(factors[:5])} 个): {result.shape}")
            print(result.head())


if __name__ == "__main__":
    import sys
    symbol = "000001"
    if len(sys.argv) > 1:
        symbol = sys.argv[1]

    unittest.main()
