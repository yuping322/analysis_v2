"""因子真实数据测试 - Group 1

测试 alpha101 和 alpha191 因子（采样测试）。
注意：这些因子计算较慢，仅采样少量测试。

运行方式:
    python -m pytest tests/test_factors_real_group1.py -v --timeout=180
"""

import unittest
import time
import pandas as pd
from analysis_v2.data.akshare_adapter import AKShareDataSource
from analysis_v2.core.interface import DataSourceContext
from analysis_v2.factors.base import FactorRegistry


class TestFactorsGroup1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = AKShareDataSource()
        DataSourceContext.set_data_source(cls.ds)
        cls.symbol = "000001"
        cls.end_date = "2026-04-01"
        cls.count = 20

    @classmethod
    def tearDownClass(cls):
        DataSourceContext.reset()

    def test_alpha101_sample(self):
        """alpha101 采样测试（每20个测1个）"""
        factors = FactorRegistry.list_factors(category="alpha101")
        sample = factors[::20]
        results = {}
        failed = []
        for name in sample:
            factor = FactorRegistry.get(name)
            if not factor:
                continue
            try:
                result = factor.compute(self.symbol, end_date=self.end_date, count=self.count)
                if isinstance(result, pd.Series) and not result.empty:
                    results[name] = len(result)
                else:
                    failed.append((name, "empty"))
            except Exception as e:
                failed.append((name, str(e)[:60]))
            time.sleep(0.1)
        
        print(f"\n=== alpha101 (sampled {len(sample)}/{len(factors)}): {len(results)} passed, {len(failed)} failed ===")
        self.assertGreater(len(results), 0)

    def test_alpha191_sample(self):
        """alpha191 采样测试（每20个测1个）"""
        factors = FactorRegistry.list_factors(category="alpha191")
        sample = factors[::20]
        results = {}
        failed = []
        for name in sample:
            factor = FactorRegistry.get(name)
            if not factor:
                continue
            try:
                result = factor.compute(self.symbol, end_date=self.end_date, count=self.count)
                if isinstance(result, pd.Series) and not result.empty:
                    results[name] = len(result)
                else:
                    failed.append((name, "empty"))
            except Exception as e:
                failed.append((name, str(e)[:60]))
            time.sleep(0.1)
        
        print(f"\n=== alpha191 (sampled {len(sample)}/{len(factors)}): {len(results)} passed, {len(failed)} failed ===")
        self.assertGreater(len(results), 0)


if __name__ == "__main__":
    unittest.main()
