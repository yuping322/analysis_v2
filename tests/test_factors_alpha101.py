"""Alpha101 因子真实数据测试

测试 WorldQuant Alpha101 因子（采样测试，每20个测1个）。

运行方式:
    python -m pytest tests/test_factors_alpha101.py -v --timeout=600
"""

import unittest
import time
import pandas as pd
from analysis_v2.data.akshare_adapter import AKShareDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factors.base import FactorRegistry


class TestAlpha101Factors(unittest.TestCase):
    """Alpha101 因子测试"""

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

    def test_alpha101_factors(self):
        """Alpha101 因子采样测试"""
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


if __name__ == "__main__":
    unittest.main()
