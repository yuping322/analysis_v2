"""API Contract Validation Tests - 2026-05-30 Evening

测试数据源契约、因子注册契约、缓存接口契约的一致性。
验证上次审计发现的问题是否已修复。
"""

from __future__ import annotations

import inspect
import threading
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest


class TestDataSourceContractValidation:
    """数据源契约验证：AbstractDataSource 与实现类的接口一致性"""

    def test_get_stock_daily_signature_alignment(self):
        """验证 get_stock_daily 方法签名与 AbstractDataSource 一致"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        sig = inspect.signature(AbstractDataSource.get_stock_daily)
        params = list(sig.parameters.keys())

        assert "symbol" in params
        assert "start_date" in params
        assert "end_date" in params
        assert "count" in params
        assert "adjust" in params

    def test_abstract_methods_exist(self):
        """验证所有抽象方法在基类中存在"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        abstract_methods = [
            "get_stock_daily",
            "get_stock_minute",
            "get_call_auction",
            "get_market_spot",
            "get_valuation",
            "get_index_valuation",
            "get_financial",
            "get_finance_indicators",
            "get_dividend",
            "get_index_daily",
            "get_index_components",
            "get_industry_daily",
            "get_industry_list",
            "get_industry_classification",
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
            "get_money_flow",
            "get_north_money",
            "get_north_money_holdings",
            "get_dragon_tiger_list",
            "get_dragon_tiger_summary",
            "get_limit_up_pool",
            "get_limit_down_pool",
            "get_limit_stats",
            "get_limit_list",
            "get_block_deal",
            "get_block_deal_summary",
            "get_equity_pledge",
            "get_restricted_release",
            "get_goodwill_data",
            "get_repurchase_data",
            "get_performance_forecast",
            "get_performance_express",
            "get_institutional_research",
            "get_concept_list",
            "get_concept_constituents",
            "get_stock_industry",
            "get_name_history",
            "get_st_stocks",
            "get_etf_list",
            "get_etf_hist",
            "get_fund_nav",
            "get_convert_bond_list",
            "get_convert_bond_hist",
            "get_fund_portfolio",
            "get_lof_list",
            "get_top_shareholders",
            "get_top10_float_shareholders",
            "get_institution_holdings",
            "get_shareholder_changes",
            "get_trading_calendar",
            "get_stock_info",
            "get_ah_premium",
            "get_margin_trading",
        ]

        for method_name in abstract_methods:
            assert hasattr(AbstractDataSource, method_name), f"Missing method: {method_name}"

    def test_data_source_adapter_implementations(self):
        """验证主要数据源适配器正确继承 AbstractDataSource"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        from analysis_v2.data.mock_adapter import MockDataSource
        from analysis_v2.data.storage import StorageDataSource

        # 检查是否是 AbstractDataSource 的子类
        assert issubclass(StorageDataSource, AbstractDataSource), "StorageDataSource should inherit from AbstractDataSource"
        assert issubclass(MockDataSource, AbstractDataSource), "MockDataSource should inherit from AbstractDataSource"

    def test_akshare_adapter_has_required_methods(self):
        """验证 AKShare 适配器实现了必需方法"""
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        required_methods = [
            "get_stock_daily",
            "get_market_spot",
            "get_index_daily",
            "get_industry_daily",
        ]

        for method_name in required_methods:
            assert hasattr(AKShareDataSource, method_name), f"AKShareDataSource missing: {method_name}"

    def test_eastmoney_adapter_has_required_methods(self):
        """验证 EastMoney 适配器实现了必需方法"""
        from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource

        required_methods = [
            "get_stock_daily",
            "get_dragon_tiger_list",
            "get_limit_up_pool",
            "get_money_flow",
        ]

        for method_name in required_methods:
            assert hasattr(EastMoneyDataSource, method_name), f"EastMoneyDataSource missing: {method_name}"


class TestFactorRegistryContractValidation:
    """因子注册契约验证：FactorRegistry 的线程安全性和注册模式"""

    def test_register_decorator_mode(self):
        """测试装饰器模式注册"""
        from analysis_v2.factors.base import FactorBase, FactorRegistry

        @FactorRegistry.register("test_decorator_factor_v2")
        class TestFactor(FactorBase):
            name = "test_decorator_factor_v2"
            category = "test"
            description = "Test factor for contract validation"

            def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
                return pd.Series([1.0, 2.0], index=["2024-01-01", "2024-01-02"])

        factor = FactorRegistry.get("test_decorator_factor_v2")
        assert factor is not None
        assert factor.name == "test_decorator_factor_v2"

        FactorRegistry.unregister("test_decorator_factor_v2")

    def test_register_alias_thread_safety(self):
        """测试别名注册的线程安全性"""
        from analysis_v2.factors.base import FactorRegistry

        errors = []

        def register_aliases(prefix: str):
            try:
                for i in range(10):
                    name = f"test_alias_{prefix}_{i}"
                    FactorRegistry.register(
                        name,
                        aliases=[f"{name}_ALIAS", f"{name}_alias"]
                    )
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=register_aliases, args=(f"t{i}",))
            for i in range(3)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Thread safety issues: {errors}"

        for prefix in range(3):
            for i in range(10):
                name = f"test_alias_{prefix}_{i}"
                try:
                    FactorRegistry.unregister(name)
                except Exception:
                    pass

    def test_factor_return_type_consistency(self):
        """测试因子返回值类型一致性"""
        from analysis_v2.factors.base import FactorBase

        sig = inspect.signature(FactorBase.compute)
        return_annotation = sig.return_annotation

        assert return_annotation in (
            pd.Series,
            pd.DataFrame,
            "pd.Series | pd.DataFrame",
            "Series | DataFrame",
            Any,
        )

    def test_factor_registry_thread_safe_locking(self):
        """测试 FactorRegistry 使用线程锁"""
        from analysis_v2.factors.base import FactorRegistry

        # 检查是否有锁机制
        assert hasattr(FactorRegistry, "_lock") or hasattr(FactorRegistry, "_FactorRegistry__lock"), \
            "FactorRegistry should have a lock for thread safety"

    def test_factor_compute_batch_return_type(self):
        """测试 compute_batch 返回类型注解"""
        from analysis_v2.factors.base import FactorBase

        sig = inspect.signature(FactorBase.compute_batch)
        return_annotation = sig.return_annotation

        # 返回类型应该是 pd.DataFrame
        assert return_annotation == pd.DataFrame, \
            f"compute_batch should return pd.DataFrame, got {return_annotation}"


class TestCacheInterfaceContractValidation:
    """缓存接口契约验证"""

    def test_session_cache_methods_exist(self):
        """验证 SessionDataSource 实现了缓存相关方法"""
        from analysis_v2.data.session_cache import SessionDataSource

        required_methods = [
            "get_stock_daily",
            "get_valuation",
            "_precheck_batch_reload",
            "clear",
        ]

        for method_name in required_methods:
            assert hasattr(SessionDataSource, method_name), f"SessionDataSource missing: {method_name}"

    def test_storage_data_source_methods_exist(self):
        """验证 StorageDataSource 实现了必需方法"""
        from analysis_v2.data.storage import StorageDataSource

        required_methods = [
            "get_stock_daily",
            "get_valuation",
            "is_available",
        ]

        for method_name in required_methods:
            assert hasattr(StorageDataSource, method_name), f"StorageDataSource missing: {method_name}"

    def test_factor_cache_manager_methods_exist(self):
        """验证 FactorCacheManager 实现了必需方法"""
        from analysis_v2.core.cache.manager import FactorCacheManager

        required_methods = [
            "put",
            "get",
            "read",
            "put_temp",
            "merge",
            "exists",
            "is_ready",
        ]

        for method_name in required_methods:
            assert hasattr(FactorCacheManager, method_name), f"FactorCacheManager missing: {method_name}"

    def test_cache_manager_get_deprecated_warning(self):
        """测试 FactorCacheManager.get() 是否标记为废弃"""
        import warnings

        from analysis_v2.core.cache.manager import FactorCacheManager

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            # 检查源码中是否有 deprecation 警告
            import inspect
            source = inspect.getsource(FactorCacheManager.get)
            assert "deprecated" in source.lower(), "FactorCacheManager.get should be marked as deprecated"


class TestParameterValidation:
    """参数校验验证"""

    def test_adjust_type_validation(self):
        """验证 AdjustType 参数类型"""
        from analysis_v2.data.abstract_data_source import AdjustType

        valid_values = {"qfq", "hfq", "none"}
        for val in valid_values:
            assert val in AdjustType.__args__, f"AdjustType should include '{val}'"

    def test_minute_freq_validation(self):
        """验证 MinuteFreq 参数类型"""
        from analysis_v2.data.abstract_data_source import MinuteFreq

        valid_values = {"1min", "5min", "15min", "30min", "60min"}
        for val in valid_values:
            assert val in MinuteFreq.__args__, f"MinuteFreq should include '{val}'"

    def test_financial_table_validation(self):
        """验证 FinancialTable 参数类型"""
        from analysis_v2.data.abstract_data_source import FinancialTable

        valid_values = {"income", "balance", "cashflow"}
        for val in valid_values:
            assert val in FinancialTable.__args__, f"FinancialTable should include '{val}'"

    def test_industry_level_validation(self):
        """验证 IndustryLevel 参数类型"""
        from analysis_v2.data.abstract_data_source import IndustryLevel

        valid_values = {"sw_l1", "sw_l2", "sw_l3"}
        for val in valid_values:
            assert val in IndustryLevel.__args__, f"IndustryLevel should include '{val}'"


class TestErrorTypeConsistency:
    """错误类型一致性验证"""

    def test_factor_compute_error_exists(self):
        """验证 FactorComputeError 异常类存在"""
        from analysis_v2.factors.base import FactorComputeError

        assert issubclass(FactorComputeError, Exception)

    def test_validation_error_exists(self):
        """验证 ValidationError 异常类存在"""
        from analysis_v2.backtesting.validation import ValidationError

        assert issubclass(ValidationError, Exception)

    def test_schema_validation_error_exists(self):
        """验证 SchemaValidationError 异常类存在"""
        from analysis_v2.core.store.validator import SchemaValidationError

        assert issubclass(SchemaValidationError, Exception)

    def test_lock_timeout_error_exists(self):
        """验证 LockTimeoutError 异常类存在"""
        from analysis_v2.core.lock import LockTimeoutError

        assert issubclass(LockTimeoutError, Exception)

    def test_error_types_are_distinct(self):
        """验证各类错误类型不混淆"""
        from analysis_v2.backtesting.validation import ValidationError
        from analysis_v2.factors.base import FactorComputeError

        assert FactorComputeError is not ValidationError

    def test_api_error_handling_consistency(self):
        """验证 API 错误处理一致性"""
        import logging

        from analysis_v2.data._error import log_api_error
        with patch.object(logging, 'error') as mock_error:
            try:
                raise ValueError("test error")
            except ValueError as e:
                log_api_error("test_action", e)
            mock_error.assert_called_once()
            call_args = mock_error.call_args[0]
            assert "test_action" in call_args

    def test_data_source_error_class_needed(self):
        """验证 data/ 层是否需要 DataSourceError 基类（上次审计建议）"""
        # 检查 data/_error.py 是否定义了 DataSourceError
        from analysis_v2.data import _error
        has_datasource_error = hasattr(_error, 'DataSourceError')
        # 如果不存在，这是一个 P2 建议项
        if not has_datasource_error:
            pytest.skip("DataSourceError not yet implemented (P2 recommendation from last audit)")


class TestExpressionEngineContract:
    """表达式引擎契约验证"""

    def test_evaluate_expression_returns_series(self):
        """测试 evaluate_expression 返回类型"""
        import inspect

        from analysis_v2.factors.expression.evaluator import evaluate_expression

        sig = inspect.signature(evaluate_expression)
        return_annotation = sig.return_annotation

        # 表达式求值应该返回 pd.Series
        assert "Series" in str(return_annotation) or return_annotation == pd.Series

    def test_build_context_creates_valid_context(self):
        """测试 build_context 创建有效上下文"""
        import pandas as pd

        from analysis_v2.factors.expression.evaluator import build_context

        df = pd.DataFrame({"close": [100, 101, 102]})
        ctx = build_context(df)

        assert ctx is not None
        assert "close" in ctx or "df" in ctx


class TestSignalContractValidation:
    """信号层契约验证"""

    def test_signal_base_class_exists(self):
        """验证信号基类存在"""
        from analysis_v2.signals.base import SignalBase

        assert hasattr(SignalBase, "detect")
        assert hasattr(SignalBase, "compute")

    def test_cross_signal_methods_exist(self):
        """验证交叉信号方法存在"""
        from analysis_v2.signals.base import CrossSignal

        required_methods = ["detect", "get_signals"]
        for method_name in required_methods:
            assert hasattr(CrossSignal, method_name), f"CrossSignal missing: {method_name}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
