"""API Contract Validation Tests - 2026-05-31

随机选取 3 个审计方向进行深度验证：
1. 数据源契约：AbstractDataSource 的关键方法签名一致性
2. 因子返回类型一致性：FactorBase.compute 返回类型注解
3. 缓存接口契约：FactorCacheManager 方法签名一致性

由于 git worktree 环境问题，本测试直接基于用户的分析_v2 工作目录。
"""

from __future__ import annotations

import inspect
import threading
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

        # 验证核心参数存在
        assert "symbol" in params
        assert "start_date" in params
        assert "end_date" in params
        assert "count" in params
        assert "adjust" in params

        # 验证可选参数的默认值
        param_info = {p.name: p for p in sig.parameters.values()}
        assert param_info["adjust"].default == "qfq"

    def test_storage_data_source_signature_alignment(self):
        """验证 StorageDataSource.get_stock_daily 签名与抽象接口一致"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        from analysis_v2.data.storage import StorageDataSource

        storage_sig = inspect.signature(StorageDataSource.get_stock_daily)
        abstract_sig = inspect.signature(AbstractDataSource.get_stock_daily)

        storage_params = set(storage_sig.parameters.keys())
        abstract_params = set(abstract_sig.parameters.keys())

        # 核心参数必须一致
        core_params = {"symbol", "start_date", "end_date", "count", "adjust"}
        assert core_params.issubset(storage_params), \
            f"StorageDataSource missing core params: {core_params - storage_params}"

    def test_session_data_source_methods_exist(self):
        """验证 SessionDataSource 实现了必需方法"""
        from analysis_v2.data.session_cache import SessionDataSource

        required_methods = [
            "get_stock_daily",
            "get_valuation",
            "_precheck_batch_reload",
            "clear",
        ]

        for method_name in required_methods:
            assert hasattr(SessionDataSource, method_name), \
                f"SessionDataSource missing required method: {method_name}"

    def test_get_trading_calendar_return_type(self):
        """验证 get_trading_calendar 返回类型为 DatetimeIndex"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        sig = inspect.signature(AbstractDataSource.get_trading_calendar)
        return_annotation = sig.return_annotation

        # 返回类型应为 DatetimeIndex
        assert "DatetimeIndex" in str(return_annotation), \
            f"Expected DatetimeIndex return type, got: {return_annotation}"


class TestFactorReturnTypeConsistency:
    """因子返回类型一致性验证"""

    def test_factor_base_compute_return_annotation(self):
        """验证 FactorBase.compute 返回类型注解一致"""
        from analysis_v2.factors.base import FactorBase

        sig = inspect.signature(FactorBase.compute)
        return_annotation = str(sig.return_annotation)

        # 返回类型应包含 Series 和 DataFrame
        assert "Series" in return_annotation or "DataFrame" in return_annotation, \
            f"FactorBase.compute should return Series | DataFrame, got: {return_annotation}"

    def test_expression_factor_return_type(self):
        """验证 ExpressionFactor.compute 返回类型与基类一致"""
        from analysis_v2.factors.base import ExpressionFactor, FactorBase

        base_sig = inspect.signature(FactorBase.compute)
        expr_sig = inspect.signature(ExpressionFactor.compute)

        # ExpressionFactor 的返回类型应与基类一致
        base_return = str(base_sig.return_annotation)
        expr_return = str(expr_sig.return_annotation)

        assert base_return == expr_return, \
            f"ExpressionFactor return type mismatch: base={base_return}, expr={expr_return}"

    def test_factor_compute_batch_return_type(self):
        """验证 compute_batch 返回类型为 DataFrame"""
        from analysis_v2.factors.base import FactorBase

        sig = inspect.signature(FactorBase.compute_batch)
        return_annotation = str(sig.return_annotation)

        assert "DataFrame" in return_annotation, \
            f"compute_batch should return DataFrame, got: {return_annotation}"

    def test_cross_sectional_factor_return_type(self):
        """验证 CrossSectionalFactor 返回类型"""
        from analysis_v2.factors.base import CrossSectionalFactor

        sig = inspect.signature(CrossSectionalFactor.compute_batch)
        return_annotation = str(sig.return_annotation)

        # 返回类型应与基类一致
        assert "DataFrame" in return_annotation, \
            f"CrossSectionalFactor.compute_batch should return DataFrame, got: {return_annotation}"


class TestCacheInterfaceContractValidation:
    """缓存接口契约验证"""

    def test_factor_cache_manager_interface(self):
        """验证 FactorCacheManager 接口完整性"""
        from analysis_v2.core.cache import FactorCacheManager

        required_methods = [
            "put",
            "put_temp",
            "merge",
            "get",
            "get_range",
            "exists",
            "is_complete",
            "is_ready",
            "read",
            "read_range",
            "write_temp",
            "write",
            "invalidate",
            "list_dates",
            "list_categories",
            "cleanup_temps",
        ]

        for method_name in required_methods:
            assert hasattr(FactorCacheManager, method_name), \
                f"FactorCacheManager missing required method: {method_name}"

    def test_factor_store_interface(self):
        """验证 FactorStore 接口完整性"""
        from analysis_v2.core.cache import FactorStore

        required_methods = [
            "write",
            "write_temp",
            "read",
            "delete",
            "exists",
        ]

        for method_name in required_methods:
            assert hasattr(FactorStore, method_name), \
                f"FactorStore missing required method: {method_name}"

    def test_data_cache_interface(self):
        """验证 DataCache 接口完整性"""
        from analysis_v2.core.cache import DataCache

        required_methods = [
            "get",
            "set",
            "invalidate",
            "stats",
            "clear",
        ]

        for method_name in required_methods:
            assert hasattr(DataCache, method_name), \
                f"DataCache missing required method: {method_name}"


class TestFactorRegistryContractValidation:
    """因子注册契约验证"""

    def test_register_decorator_mode(self):
        """测试装饰器模式注册"""
        from analysis_v2.factors.base import FactorBase, FactorRegistry

        @FactorRegistry.register("test_audit_decorator_factor")
        class TestAuditFactor(FactorBase):
            name = "test_audit_decorator_factor"
            category = "audit"
            description = "Test factor for API contract audit"

            def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
                return pd.Series([1.0, 2.0], index=["2024-01-01", "2024-01-02"])

        factor = FactorRegistry.get("test_audit_decorator_factor")
        assert factor is not None
        assert factor.name == "test_audit_decorator_factor"

        FactorRegistry.unregister("test_audit_decorator_factor")

    def test_register_alias_thread_safety(self):
        """测试别名注册的线程安全性"""
        from analysis_v2.factors.base import FactorRegistry

        errors = []

        def register_aliases(prefix: str):
            try:
                for i in range(10):
                    name = f"test_audit_alias_{prefix}_{i}"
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

        assert len(errors) == 0, f"Thread safety issues detected: {errors}"

        # 清理测试注册的因子
        for prefix in range(3):
            for i in range(10):
                name = f"test_audit_alias_{prefix}_{i}"
                try:
                    FactorRegistry.unregister(name)
                except Exception:
                    pass

    def test_factor_registry_get_thread_safety(self):
        """测试 FactorRegistry.get 的线程安全性"""
        from analysis_v2.factors.base import FactorBase, FactorRegistry

        # 先注册一个测试因子
        @FactorRegistry.register("test_concurrent_get_factor")
        class TestConcurrentGetFactor(FactorBase):
            name = "test_concurrent_get_factor"
            category = "audit"
            description = "Test concurrent get"

            def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
                return pd.Series([1.0])

        errors = []
        results = []

        def get_factor():
            try:
                f = FactorRegistry.get("test_concurrent_get_factor")
                results.append(f.name)
            except Exception as e:
                errors.append(str(e))

        threads = [threading.Thread(target=get_factor) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Concurrent get failed: {errors}"
        assert len(results) == 10
        assert all(r == "test_concurrent_get_factor" for r in results)

        FactorRegistry.unregister("test_concurrent_get_factor")


class TestParameterValidation:
    """参数校验验证"""

    def test_adjust_type_validation(self):
        """验证 AdjustType 参数类型"""
        from analysis_v2.data.abstract_data_source import AdjustType

        valid_values = {"qfq", "hfq", "none"}
        for val in valid_values:
            assert val in AdjustType.__args__, \
                f"AdjustType should include '{val}'"

    def test_minute_freq_validation(self):
        """验证 MinuteFreq 参数类型"""
        from analysis_v2.data.abstract_data_source import MinuteFreq

        valid_values = {"1min", "5min", "15min", "30min", "60min"}
        for val in valid_values:
            assert val in MinuteFreq.__args__, \
                f"MinuteFreq should include '{val}'"

    def test_financial_table_validation(self):
        """验证 FinancialTable 参数类型"""
        from analysis_v2.data.abstract_data_source import FinancialTable

        valid_values = {"income", "balance", "cashflow"}
        for val in valid_values:
            assert val in FinancialTable.__args__, \
                f"FinancialTable should include '{val}'"

    def test_industry_level_validation(self):
        """验证 IndustryLevel 参数类型"""
        from analysis_v2.data.abstract_data_source import IndustryLevel

        valid_values = {"sw_l1", "sw_l2", "sw_l3"}
        for val in valid_values:
            assert val in IndustryLevel.__args__, \
                f"IndustryLevel should include '{val}'"


class TestErrorTypeConsistency:
    """错误类型一致性验证"""

    def test_factor_compute_error_exists(self):
        """验证 FactorComputeError 异常类存在"""
        from analysis_v2.factors.base import FactorComputeError

        assert issubclass(FactorComputeError, Exception)

    def test_lock_timeout_error_exists(self):
        """验证 LockTimeoutError 异常类存在"""
        from analysis_v2.core.lock import LockTimeoutError

        assert issubclass(LockTimeoutError, Exception)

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


class TestBacktestConfigConsistency:
    """回测配置一致性验证"""

    def test_backtest_config_data_fields(self):
        """验证 BacktestConfigData 字段类型一致性"""
        from analysis_v2.core.types import BacktestConfigData

        config = BacktestConfigData(
            initial_capital=1000000,
            commission=0.0003,
            slippage=0.0,
            n_quantiles=5,
            direction="long",
            size=0.1,
            risk_free_rate=0.03,
        )

        assert config.initial_capital == 1000000
        assert config.commission == 0.0003
        assert config.direction == "long"
        assert config.n_quantiles == 5

    def test_backtest_result_serialization(self):
        """验证 BacktestResult 序列化一致性"""
        from analysis_v2.core.types import BacktestResult

        result = BacktestResult(
            total_return=0.15,
            annual_return=0.12,
            sharpe_ratio=1.5,
            max_drawdown=0.1,
            win_rate=0.55,
            equity_curve=[1.0, 1.1, 1.2],
        )

        # 验证 to_dict 输出
        d = result.to_dict()
        assert "total_return" in d
        assert "annual_return" in d
        assert "sharpe_ratio" in d

        # 验证 from_dict 反序列化
        restored = BacktestResult.from_dict(d)
        assert restored.total_return == result.total_return
        assert restored.annual_return == result.annual_return


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
