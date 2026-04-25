"""其他因子真实数据测试

测试 barra, sentiment, risk, valuation, candlestick, money_flow 等类别的因子。

运行方式:
    python -m pytest tests/test_factors_other.py -v --timeout=600
"""

import unittest
import time
import pandas as pd
from analysis_v2.data.akshare_adapter import AKShareDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factors.base import FactorRegistry


class TestOtherFactors(unittest.TestCase):
    """其他类别因子测试"""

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

    def test_barra_factors(self):
        """Barra 风格因子"""
        self._test_category("barra")

    def test_sentiment_factors(self):
        """情绪类因子"""
        self._test_category("sentiment", sample_rate=3)

    def test_risk_factors(self):
        """风险类因子"""
        self._test_category("risk_factors", sample_rate=3)

    def test_valuation_factors(self):
        """估值类因子"""
        self._test_category("valuation")

    def test_candlestick_factors(self):
        """K线形态因子"""
        self._test_category("candlestick")

    def test_money_flow_factors(self):
        """资金流向因子"""
        self._test_category("money_flow")

    def test_price_position_factors(self):
        """价格位置因子"""
        self._test_category("price_position")

    def test_return_derived_factors(self):
        """收益率衍生因子"""
        self._test_category("return_derived")

    def test_trend_efficiency_factors(self):
        """趋势效率因子"""
        self._test_category("trend_efficiency")

    def test_northbound_factors(self):
        """北向资金因子"""
        self._test_category("northbound")

    def test_multi_factor_factors(self):
        """多因子组合"""
        self._test_category("multi_factor")

    def test_custom_factors(self):
        """自定义因子"""
        self._test_category("custom")


if __name__ == "__main__":
    unittest.main()
