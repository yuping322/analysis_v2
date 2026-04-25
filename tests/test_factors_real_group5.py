import unittest
import time
import pandas as pd
from analysis_v2.data.akshare_adapter import AKShareDataSource
from analysis_v2.core.interface import DataSourceContext
from analysis_v2.factors.base import FactorRegistry


class TestFactorsGroup5(unittest.TestCase):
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

    def _test_category(self, category, sample_rate=None):
        factors = FactorRegistry.list_factors(category=category)
        if sample_rate and len(factors) > 10:
            factors = factors[::sample_rate]
            print(f"\n  采样: {len(factors)}/{FactorRegistry.list_factors(category=category)} 个因子")
        results = {}
        failed = []
        for name in factors:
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

        print(f"\n=== {category}: {len(results)} passed, {len(failed)} failed ===")
        if failed:
            print(f"Failed: {[f[0] for f in failed[:10]]}")
        self.assertGreater(len(results), 0)

    def test_sentiment_factors(self):
        self._test_category("sentiment")

    def test_risk_factors(self):
        self._test_category("risk_factors")

    def test_valuation_factors(self):
        self._test_category("valuation")

    def test_money_flow_factors(self):
        self._test_category("money_flow")

    def test_candlestick_factors(self):
        self._test_category("candlestick")

    def test_price_position_factors(self):
        self._test_category("price_position")

    def test_return_derived_factors(self):
        self._test_category("return_derived")

    def test_trend_efficiency_factors(self):
        self._test_category("trend_efficiency")

    def test_northbound_factors(self):
        self._test_category("northbound")

    def test_multi_factor_factors(self):
        self._test_category("multi_factor")

    def test_custom_factors(self):
        self._test_category("custom")


if __name__ == "__main__":
    unittest.main()
