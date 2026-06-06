"""API Contract Validation Tests - 2026-05-30

测试数据源契约、因子注册契约、缓存接口契约的一致性。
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


class TestFactorRegistryContractValidation:
    """因子注册契约验证：FactorRegistry 的线程安全性和注册模式"""

    def test_register_decorator_mode(self):
        """测试装饰器模式注册"""
        from analysis_v2.factors.base import FactorBase, FactorRegistry

        @FactorRegistry.register("test_decorator_factor")
        class TestFactor(FactorBase):
            name = "test_decorator_factor"
            category = "test"
            description = "Test factor for contract validation"

            def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
                return pd.Series([1.0, 2.0], index=["2024-01-01", "2024-01-02"])

        factor = FactorRegistry.get("test_decorator_factor")
        assert factor is not None
        assert factor.name == "test_decorator_factor"

        FactorRegistry.unregister("test_decorator_factor")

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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
