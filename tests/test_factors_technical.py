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
        # 重新注册所有因子（可能被其他测试清除）
        from analysis_v2.factors.base import FactorRegistry
        if not FactorRegistry.list_categories():
            # 重新导入所有因子模块触发注册
            import importlib
            import sys
            factor_mods = [
                'analysis_v2.factors.technical',
                'analysis_v2.factors.momentum',
                'analysis_v2.factors.volume',
                'analysis_v2.factors.volatility_extended',
                'analysis_v2.factors.technical_talib',
                'analysis_v2.factors.style_value',
                'analysis_v2.factors.style_growth',
                'analysis_v2.factors.style_quality',
                'analysis_v2.factors.financials',
                'analysis_v2.factors.risk',
                'analysis_v2.factors.barra',
                'analysis_v2.factors.custom',
                'analysis_v2.factors.northbound',
                'analysis_v2.factors.sentiment',
                'analysis_v2.factors.candlestick',
                'analysis_v2.factors.money_flow',
                'analysis_v2.factors.price_position',
                'analysis_v2.factors.volume_extended',
                'analysis_v2.factors.trend_efficiency',
                'analysis_v2.factors.return_derived',
                'analysis_v2.factors.gs_quant_factors',
                'analysis_v2.factors.qlib_alpha',
                'analysis_v2.factors.qlib_factors',
                'analysis_v2.factors.analyst',
                'analysis_v2.factors.events',
                'analysis_v2.factors.macro',
                'analysis_v2.factors.intraday',
                'analysis_v2.factors.intraday_volatility',
                'analysis_v2.factors.intraday_distribution',
                'analysis_v2.factors.intraday_autocorr',
                'analysis_v2.factors.intraday_pattern',
                'analysis_v2.factors.intraday_price_volume',
            ]
            for mod_name in factor_mods:
                if mod_name in sys.modules:
                    importlib.reload(sys.modules[mod_name])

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
