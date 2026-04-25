"""技术类因子真实数据测试

测试 technical, momentum, volume, volatility 类别的因子。

运行方式:
    python -m pytest tests/test_factors_technical.py -v --timeout=600
"""

import unittest
import time
import pandas as pd
from analysis_v2.data.akshare_adapter import AKShareDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factors.base import FactorRegistry


class TestTechnicalFactors(unittest.TestCase):
    """技术类因子测试"""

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

    def test_ma_factors(self):
        """移动平均线因子"""
        self._test_category("technical", sample_rate=10)

    def test_momentum_factors(self):
        """动量类因子"""
        self._test_category("momentum")

    def test_volume_factors(self):
        """成交量类因子"""
        self._test_category("volume", sample_rate=5)

    def test_volatility_factors(self):
        """波动率类因子"""
        self._test_category("volatility")


if __name__ == "__main__":
    unittest.main()
