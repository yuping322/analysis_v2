"""基本面因子真实数据测试

测试 financial, quality, growth 类别的因子。

运行方式:
    python -m pytest tests/test_factors_fundamental.py -v --timeout=600
"""

import unittest
import time
import pandas as pd
from analysis_v2.data.akshare_adapter import AKShareDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factors.base import FactorRegistry


class TestFundamentalFactors(unittest.TestCase):
    """基本面因子测试"""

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

    def _test_category(self, category, sample_rate=None):
        """测试某个类别的因子"""
        factors = FactorRegistry.list_factors(category=category)
        if sample_rate and len(factors) > 10:
            factors = factors[::sample_rate]
        results = {}
        failed = []
        for name in factors:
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

        print(f"\n=== {category}: {len(results)} passed, {len(failed)} failed ===")
        if failed:
            print(f"Failed: {[f[0] for f in failed[:10]]}")
        self.assertGreater(len(results), 0)

    def test_financial_factors(self):
        """财务类因子"""
        self._test_category("financial", sample_rate=10)

    def test_quality_factors(self):
        """质量类因子"""
        self._test_category("quality", sample_rate=10)

    def test_growth_factors(self):
        """成长类因子"""
        self._test_category("growth")


if __name__ == "__main__":
    unittest.main()
