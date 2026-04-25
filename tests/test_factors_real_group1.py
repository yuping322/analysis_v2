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
        cls.count = 30

    @classmethod
    def tearDownClass(cls):
        DataSourceContext.reset()

    def test_alpha101_factors(self):
        factors = FactorRegistry.list_factors(category="alpha101")
        # 采样测试：每20个测试1个（共约5个）
        sample = factors[::20]
        results = {}
        failed = []
        for name in sample:
            factor = FactorRegistry.get(name)
            if not factor:
                continue
            try:
                result = factor.compute(self.symbol, end_date=self.end_date, count=20)
                if isinstance(result, pd.Series) and not result.empty:
                    results[name] = len(result)
                else:
                    failed.append((name, "empty"))
            except Exception as e:
                failed.append((name, str(e)[:60]))
            time.sleep(0.1)
        
        print(f"\n=== alpha101 (sampled {len(sample)}/{len(factors)}): {len(results)} passed, {len(failed)} failed ===")
        self.assertGreater(len(results), 0)

    def test_alpha191_part1(self):
        factors = FactorRegistry.list_factors(category="alpha191")[:34]
        # 采样测试：每10个测试1个（共约3-4个）
        sample = factors[::10]
        results = {}
        failed = []
        for name in sample:
            factor = FactorRegistry.get(name)
            if not factor:
                continue
            try:
                result = factor.compute(self.symbol, end_date=self.end_date, count=20)
                if isinstance(result, pd.Series) and not result.empty:
                    results[name] = len(result)
                else:
                    failed.append((name, "empty"))
            except Exception as e:
                failed.append((name, str(e)[:60]))
            time.sleep(0.1)
        
        print(f"\n=== alpha191 part1 (sampled {len(sample)}/{len(factors)}): {len(results)} passed, {len(failed)} failed ===")
        self.assertGreater(len(results), 0)

    def test_alpha191_part1(self):
        factors = FactorRegistry.list_factors(category="alpha191")[:34]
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
        
        print(f"\n=== alpha191 part1: {len(results)} passed, {len(failed)} failed ===")
        if failed:
            for name, err in failed[:10]:
                print(f"  FAIL {name}: {err}")
        self.assertGreater(len(results), 0)


if __name__ == "__main__":
    unittest.main()
