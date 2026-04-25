import unittest
import time
import pandas as pd
from analysis_v2.data.akshare_adapter import AKShareDataSource
from analysis_v2.core.interface import DataSourceContext
from analysis_v2.factors.base import FactorRegistry


class TestFactorsGroup3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = AKShareDataSource()
        DataSourceContext.set_data_source(cls.ds)
        cls.symbol = "000001"
        cls.end_date = "2026-04-01"
        cls.count = 30

    @classmethod
    def tearDownClass(cls):
        DataSourceContext.reset()

    def _test_category(self, category):
        factors = FactorRegistry.list_factors(category=category)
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
            time.sleep(0.05)
        
        print(f"\n=== {category}: {len(results)} passed, {len(failed)} failed ===")
        if failed:
            print(f"Failed: {[f[0] for f in failed[:10]]}")
        self.assertGreater(len(results), 0)

    def test_technical_factors(self):
        self._test_category("technical")

    def test_momentum_factors(self):
        self._test_category("momentum")

    def test_volume_factors(self):
        self._test_category("volume")

    def test_volatility_factors(self):
        self._test_category("volatility")


if __name__ == "__main__":
    unittest.main()
