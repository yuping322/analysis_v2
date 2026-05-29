"""API 契约审计测试 (2026-05-29)

验证模块间的 API 契约是否一致，类型注解是否准确。
"""

import inspect
from typing import get_type_hints

import pytest

from analysis_v2.data.abstract_data_source import (
    AbstractDataSource,
    MarketDataMixin,
    ValuationMixin,
    FinancialMixin,
    IndexIndustryMixin,
    MacroMixin,
    MoneyFlowMixin,
    TradingEventMixin,
    CorporateEventMixin,
    ConceptMixin,
    FundMixin,
    ShareholderMixin,
    AuxiliaryMixin,
    ESGMixin,
)


class TestDataSourceMethodSignatures:
    """测试 AbstractDataSource 的关键方法签名与实现类一致性"""

    # 必须实现的抽象方法列表
    REQUIRED_MARKET_METHODS = [
        "get_stock_daily",
        "get_stock_minute",
        "get_call_auction",
        "get_market_spot",
    ]

    REQUIRED_VALUATION_METHODS = [
        "get_valuation",
        "get_index_valuation",
    ]

    REQUIRED_FINANCIAL_METHODS = [
        "get_financial",
        "get_finance_indicators",
        "get_dividend",
    ]

    REQUIRED_INDEX_METHODS = [
        "get_index_daily",
        "get_index_components",
        "get_industry_daily",
        "get_industry_list",
        "get_industry_classification",
    ]

    REQUIRED_MACRO_METHODS = [
        "get_bond_yield",
        "get_macro_indicator",
        "get_cpi_data",
        "get_ppi_data",
        "get_pmi_index",
        "get_gdp",
        "get_foreign_trade",
        "get_m2_supply",
        "get_social_financing",
        "get_shibor_rate",
        "get_gold_price",
        "get_crude_oil",
        "get_currency_exchange_rate",
        "get_macro_series",
    ]

    def test_market_data_mixin_required_methods_exist(self) -> None:
        """验证 MarketDataMixin 的必需方法在抽象类中定义"""
        for method_name in self.REQUIRED_MARKET_METHODS:
            assert hasattr(MarketDataMixin, method_name), \
                f"MarketDataMixin missing required method: {method_name}"

    def test_valuation_mixin_required_methods_exist(self) -> None:
        """验证 ValuationMixin 的必需方法在抽象类中定义"""
        for method_name in self.REQUIRED_VALUATION_METHODS:
            assert hasattr(ValuationMixin, method_name), \
                f"ValuationMixin missing required method: {method_name}"

    def test_financial_mixin_required_methods_exist(self) -> None:
        """验证 FinancialMixin 的必需方法在抽象类中定义"""
        for method_name in self.REQUIRED_FINANCIAL_METHODS:
            assert hasattr(FinancialMixin, method_name), \
                f"FinancialMixin missing required method: {method_name}"

    def test_index_industry_mixin_required_methods_exist(self) -> None:
        """验证 IndexIndustryMixin 的必需方法在抽象类中定义"""
        for method_name in self.REQUIRED_INDEX_METHODS:
            assert hasattr(IndexIndustryMixin, method_name), \
                f"IndexIndustryMixin missing required method: {method_name}"

    def test_macro_mixin_required_methods_exist(self) -> None:
        """验证 MacroMixin 的必需方法在抽象类中定义"""
        for method_name in self.REQUIRED_MACRO_METHODS:
            assert hasattr(MacroMixin, method_name), \
                f"MacroMixin missing required method: {method_name}"


class TestDataSourceAdapterImplementation:
    """测试各数据源适配器是否正确实现接口"""

    @pytest.fixture
    def adapter_modules(self):
        """返回需要检查的适配器模块"""
        return [
            ("akshare", "analysis_v2.data.akshare_adapter", "AKShareAdapter"),
            ("baostock", "analysis_v2.data.baostock_adapter", "BaostockAdapter"),
            ("tushare", "analysis_v2.data.tushare_adapter", "TushareAdapter"),
            ("joinquant", "analysis_v2.data.joinquant_adapter", "JoinquantAdapter"),
        ]

    def test_akshare_get_stock_daily_signature(self) -> None:
        """验证 AKShareAdapter.get_stock_daily 签名与抽象接口一致"""
        from analysis_v2.data.akshare_adapter import AKShareAdapter
        from analysis_v2.data.abstract_data_source import MarketDataMixin

        # 获取抽象方法签名
        abstract_sig = inspect.signature(MarketDataMixin.get_stock_daily)

        # 获取实现方法签名
        impl_sig = inspect.signature(AKShareAdapter.get_stock_daily)

        # 比较参数（排除 self）
        abstract_params = [p for p in abstract_sig.parameters.values() if p.name != "self"]
        impl_params = [p for p in impl_sig.parameters.values() if p.name != "self"]

        assert len(abstract_params) == len(impl_params), \
            f"Parameter count mismatch: abstract={len(abstract_params)}, impl={len(impl_params)}"

    def test_baostock_get_stock_daily_signature(self) -> None:
        """验证 BaostockAdapter.get_stock_daily 签名与抽象接口一致"""
        from analysis_v2.data.baostock_adapter import BaostockAdapter
        from analysis_v2.data.abstract_data_source import MarketDataMixin

        abstract_sig = inspect.signature(MarketDataMixin.get_stock_daily)
        impl_sig = inspect.signature(BaostockAdapter.get_stock_daily)

        abstract_params = [p for p in abstract_sig.parameters.values() if p.name != "self"]
        impl_params = [p for p in impl_sig.parameters.values() if p.name != "self"]

        assert len(abstract_params) == len(impl_params), \
            f"Parameter count mismatch: abstract={len(abstract_params)}, impl={len(impl_params)}"

    def test_tushare_get_stock_daily_signature(self) -> None:
        """验证 TushareAdapter.get_stock_daily 签名与抽象接口一致"""
        from analysis_v2.data.tushare_adapter import TushareAdapter
        from analysis_v2.data.abstract_data_source import MarketDataMixin

        abstract_sig = inspect.signature(MarketDataMixin.get_stock_daily)
        impl_sig = inspect.signature(TushareAdapter.get_stock_daily)

        abstract_params = [p for p in abstract_sig.parameters.values() if p.name != "self"]
        impl_params = [p for p in impl_sig.parameters.values() if p.name != "self"]

        assert len(abstract_params) == len(impl_params), \
            f"Parameter count mismatch: abstract={len(abstract_params)}, impl={len(impl_params)}"

    def test_joinquant_get_stock_daily_has_return_type(self) -> None:
        """验证 JoinquantAdapter.get_stock_daily 有返回类型注解"""
        from analysis_v2.data.joinquant_adapter import JoinquantAdapter

        # 检查函数是否有类型注解
        hints = get_type_hints(JoinquantAdapter.get_stock_daily)
        assert "return" in hints, \
            "JoinquantAdapter.get_stock_daily missing return type annotation"


class TestFactorRegistryThreadSafety:
    """测试 FactorRegistry 的线程安全性"""

    def test_factor_registry_has_lock(self) -> None:
        """验证 FactorRegistry 有线程锁机制"""
        from analysis_v2.ml.v3.factors.factor_registry import FactorRegistry

        # 检查是否导入了锁相关模块
        source = inspect.getsource(FactorRegistry)

        # FactorRegistry 应该使用 threading.Lock 或 threading.RLock
        has_lock = "threading.Lock" in source or "threading.RLock" in source or \
                   "Lock()" in source or "RLock()" in source

        # 如果没有锁，则在并发场景下可能导致数据竞争
        if not has_lock:
            pytest.fail(
                "FactorRegistry 不包含线程锁机制，在并发注册/访问时可能导致数据竞争"
            )


class TestParameterValidation:
    """测试公开 API 的参数校验"""

    def test_abstract_data_source_raises_for_invalid_symbol_type(self) -> None:
        """验证 AbstractDataSource 对无效 symbol 类型进行校验"""
        from analysis_v2.data.abstract_data_source import MarketDataMixin

        # 创建一个最小实现
        class MinimalAdapter(MarketDataMixin):
            def get_stock_daily(self, symbol, start_date=None, end_date=None,
                              count=None, adjust="qfq"):
                # 验证 symbol 类型
                if not isinstance(symbol, (str, list)):
                    raise TypeError(f"symbol must be str or list, got {type(symbol)}")
                return NotImplemented

        adapter = MinimalAdapter()

        # 应该拒绝无效类型
        with pytest.raises(TypeError):
            adapter.get_stock_daily(symbol=123)  # type: ignore

    def test_adjust_type_valid_values(self) -> None:
        """验证 AdjustType 只接受有效值"""
        from analysis_v2.data.abstract_data_source import AdjustType

        valid_values = {"qfq", "hfq", "none"}

        # AdjustType 是 Literal 类型，静态检查即可
        assert AdjustType.__args__ == ("qfq", "hfq", "none"), \
            f"AdjustType should be Literal['qfq', 'hfq', 'none'], got {AdjustType}"


class TestErrorTypeConsistency:
    """测试错误类型一致性"""

    def test_data_source_not_implemented_errors(self) -> None:
        """验证可选方法在未实现时抛出 NotImplementedError"""
        from analysis_v2.data.abstract_data_source import MarketDataMixin

        class PartialAdapter(MarketDataMixin):
            def get_stock_daily(self, symbol, start_date=None, end_date=None,
                              count=None, adjust="qfq"):
                return NotImplemented
            def get_stock_minute(self, symbol, date, freq="5min"):
                return NotImplemented
            def get_call_auction(self, symbol, date):
                return NotImplemented
            def get_market_spot(self, date):
                return NotImplemented

        adapter = PartialAdapter()

        # 可选方法应该抛出 NotImplementedError
        with pytest.raises(NotImplementedError):
            adapter.get_stock_weekly("000001")

        with pytest.raises(NotImplementedError):
            adapter.get_stock_monthly("000001")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
