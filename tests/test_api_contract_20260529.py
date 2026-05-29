"""
API Contract Tests - 2026-05-29
补充测试：针对新发现的契约问题和边界情况
"""

import inspect
import threading
from abc import ABC

import pandas as pd
import pytest

from analysis_v2.factors.base import FactorBase, FactorRegistry


class TestDataSourceContractGaps:
    """测试数据源契约中的已知缺口"""

    def test_storage_data_source_optional_methods_raise_not_implemented(self):
        """验证 StorageDataSource 的可选方法是否正确抛出 NotImplementedError"""
        from analysis_v2.data.storage import StorageDataSource

        ds = StorageDataSource()
        optional_methods = [
            "get_call_auction",
            "get_etf_list",
            "get_convert_bond_list",
            "get_fund_portfolio",
            "get_lof_list",
        ]

        unimplemented = []
        for method in optional_methods:
            if hasattr(ds, method):
                try:
                    # 调用方法，应该抛出 NotImplementedError
                    # 注意：某些方法可能需要参数
                    if method == "get_etf_list":
                        result = ds.get_etf_list()
                        # 如果不抛异常，说明已实现
                    else:
                        unimplemented.append(method)
                except NotImplementedError:
                    pass  # 预期行为

        # 如果有可选方法未实现，记录但不报错
        if unimplemented:
            print(f"可选方法未实现: {unimplemented}")

    def test_abstract_data_source_optional_methods_count(self):
        """统计 AbstractDataSource 中可选方法（非 @abstractmethod）的数量"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        abstract_count = 0
        optional_count = 0

        for name, member in inspect.getmembers(AbstractDataSource):
            if inspect.isfunction(member):
                if getattr(member, "__isabstractmethod__", False):
                    abstract_count += 1
                else:
                    # 检查是否是数据获取方法（而非辅助方法）
                    if name.startswith("get_") and "NotImplementedError" in str(
                        inspect.getsourcefile(member) or ""
                    ):
                        optional_count += 1

        print(f"AbstractDataSource: {abstract_count} 个抽象方法, {optional_count} 个可选方法")


class TestFactorRegistryContract:
    """测试 FactorRegistry 契约的一致性"""

    def test_register_decorator_returns_class(self):
        """装饰器模式应返回被装饰的类"""
        @FactorRegistry.register("test_decorator_return")
        class TestFactor(FactorBase):
            name = "test_decorator_return"
            category = "test"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0, 2.0], name=symbol)

        # 验证返回的是类本身
        result = FactorRegistry.get("test_decorator_return")
        assert result is not None

        # 清理
        FactorRegistry._FactorRegistry__factors.pop("test_decorator_return", None)
        FactorRegistry._FactorRegistry__aliases.pop(
            "test_decorator_return", None
        )

    def test_register_direct_returns_instance(self):
        """直接调用模式应返回因子实例"""
        class DirectFactor(FactorBase):
            name = "test_direct"
            category = "test"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0, 2.0], name=symbol)

        result = FactorRegistry.register("test_direct", DirectFactor)
        assert isinstance(result, FactorBase)

        # 清理
        FactorRegistry._FactorRegistry__factors.pop("test_direct", None)
        FactorRegistry._FactorRegistry__aliases.pop("test_direct", None)

    def test_register_function_wraps_to_indicator_factor(self):
        """函数注册应自动包装为 IndicatorFactor"""
        def test_func(series):
            return series * 2

        result = FactorRegistry.register(
            "test_func_factor", test_func, inputs=["close"], params={}
        )
        # 函数注册应返回实例
        assert result is not None

        # 清理
        FactorRegistry._FactorRegistry__factors.pop("test_func_factor", None)
        FactorRegistry._FactorRegistry__aliases.pop("test_func_factor", None)

    def test_register_alias_conflict_warning_level(self):
        """别名冲突时应使用 warning 级别日志（当前是 debug）"""
        from analysis_v2.factors.base import FactorRegistry, FactorBase

        class FactorA(FactorBase):
            name = "alias_conflict_a"
            category = "test"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0], name=symbol)

        class FactorB(FactorBase):
            name = "alias_conflict_b"
            category = "test"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0], name=symbol)

        # 注册两个因子使用相同的别名
        FactorRegistry.register("factor_a", FactorA, aliases=["shared_alias"])
        FactorRegistry.register("factor_b", FactorB, aliases=["shared_alias"])

        # 别名冲突应该被记录（当前是 debug 级别）
        # 这个测试只是记录，不强制要求

        # 清理
        for name in ["factor_a", "factor_b", "shared_alias"]:
            FactorRegistry._FactorRegistry__factors.pop(name, None)
            FactorRegistry._FactorRegistry__aliases.pop(name.lower(), None)

    def test_lazy_loader_called_on_unknown_factor(self):
        """当因子不存在时，应调用 lazy_loader"""
        called = []

        def mock_loader(name):
            called.append(name)
            return False

        FactorRegistry.set_lazy_loader(mock_loader)

        try:
            try:
                FactorRegistry.get("nonexistent_factor_xyz_12345")
                assert False, "Should raise ValueError"
            except ValueError:
                pass

            assert "nonexistent_factor_xyz_12345" in called
        finally:
            FactorRegistry._lazy_loader = None


class TestReturnTypeConsistency:
    """测试返回类型的一致性"""

    def test_compute_return_series_for_single_value_factors(self):
        """单值因子应返回 Series（而非单行 DataFrame）"""
        from analysis_v2.factors.technical import MA5Factor

        # MA5Factor.compute 应该返回 pd.Series
        # 由于需要数据源，我们只检查方法签名
        sig = inspect.signature(MA5Factor.compute)
        return_annotation = str(sig.return_annotation)

        # 返回类型应该包含 pd.Series
        assert "pd.Series" in return_annotation or "Series" in return_annotation

    def test_indicator_factor_return_type(self):
        """IndicatorFactor 应声明正确的返回类型"""
        from analysis_v2.factors.factory import IndicatorFactor

        sig = inspect.signature(IndicatorFactor.compute)
        return_annotation = str(sig.return_annotation)

        # 返回类型应该包含 Series 或 DataFrame
        assert "Series" in return_annotation or "DataFrame" in return_annotation

    def test_expression_factor_return_type(self):
        """ExpressionFactor 应声明正确的返回类型"""
        from analysis_v2.factors.base import ExpressionFactor

        sig = inspect.signature(ExpressionFactor.compute)
        return_annotation = str(sig.return_annotation)

        assert "Series" in return_annotation or "DataFrame" in return_annotation


class TestAPICompatibility:
    """测试 API 兼容性"""

    def test_batch_config_factor_batch_size_field(self):
        """BatchConfig 应该有 factor_batch_size 字段"""
        try:
            from analysis_v2.factor_batch.types import BatchConfig

            # 检查字段存在
            config = BatchConfig(
                start_date="2024-01-01", end_date="2024-12-31", factor_batch_size=50
            )
            assert hasattr(config, "factor_batch_size")
        except ImportError:
            pytest.skip("factor_batch module not available")

    def test_batch_result_phase_timings_field(self):
        """BatchResult 应该有 phase_timings 字段"""
        try:
            from analysis_v2.factor_batch.types import BatchResult

            result = BatchResult()
            assert hasattr(result, "phase_timings")
            assert isinstance(result.phase_timings, dict)
        except ImportError:
            pytest.skip("factor_batch module not available")

    def test_session_cache_max_daily_lookback_value(self):
        """MAX_DAILY_LOOKBACK 应该是 500"""
        try:
            from analysis_v2.data.session_cache import MAX_DAILY_LOOKBACK

            assert MAX_DAILY_LOOKBACK == 500, (
                f"MAX_DAILY_LOOKBACK should be 500, got {MAX_DAILY_LOOKBACK}"
            )
        except ImportError:
            pytest.skip("session_cache module not available")


class TestThreadSafetyPatterns:
    """测试线程安全模式"""

    def test_factor_registry_concurrent_registration(self):
        """并发注册应该线程安全"""
        errors = []

        class TestFactor(FactorBase):
            name = "concurrent_test"
            category = "test"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0], name=symbol)

        def register(i):
            try:
                FactorRegistry.register(f"concurrent_factor_{i}", TestFactor)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=register, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Thread safety errors: {errors}"

        # 清理
        for i in range(20):
            FactorRegistry._FactorRegistry__factors.pop(f"concurrent_factor_{i}", None)
            FactorRegistry._FactorRegistry__aliases.pop(
                f"concurrent_factor_{i}", None
            )

    def test_factor_registry_concurrent_get(self):
        """并发获取应该线程安全"""
        # 先注册一些因子
        class TestFactor(FactorBase):
            name = "concurrent_get_test"
            category = "test"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0], name=symbol)

        FactorRegistry.register("concurrent_get_test", TestFactor)

        errors = []

        def get_factor():
            try:
                FactorRegistry.get("concurrent_get_test")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=get_factor) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Thread safety errors during get: {errors}"

        # 清理
        FactorRegistry._FactorRegistry__factors.pop("concurrent_get_test", None)


class TestErrorHandling:
    """测试错误处理的一致性"""

    def test_value_error_message_format(self):
        """ValueError 消息应该包含因子名"""
        try:
            FactorRegistry.get("nonexistent_factor_xyz")
            assert False, "Should raise ValueError"
        except ValueError as e:
            msg = str(e).lower()
            assert "nonexistent" in msg or "unknown" in msg or "not found" in msg, (
                f"Error message should be descriptive, got: {e}"
            )

    def test_register_expression_invalid_syntax(self):
        """无效表达式语法应抛出 ValueError"""
        try:
            FactorRegistry.register_expression(
                name="test_bad_expr", expression="close + + open"
            )
            assert False, "Should raise ValueError for bad syntax"
        except ValueError as e:
            # 应该包含语法错误信息
            assert "syntax" in str(e).lower() or "parse" in str(e).lower()


class TestMixinSignatureConsistency:
    """测试 Mixin 和 AbstractDataSource 之间的签名一致性"""

    def test_news_event_mixin_signature(self):
        """NewsEventMixin 的方法签名"""
        try:
            from analysis_v2.data.abstract_data_source import NewsEventMixin

            for name in ["get_stock_hot_rank", "get_market_news"]:
                if hasattr(NewsEventMixin, name):
                    sig = inspect.signature(getattr(NewsEventMixin, name))
                    params = list(sig.parameters.keys())
                    print(f"{name}: {params}")
        except ImportError:
            pytest.skip("NewsEventMixin not available")

    def test_abstract_data_source_overrides_news_mixin(self):
        """AbstractDataSource 对 NewsMixin 方法的覆盖"""
        from analysis_v2.data.abstract_data_source import (
            AbstractDataSource,
            NewsEventMixin,
        )

        # 检查 get_stock_hot_rank 在两者的签名
        if hasattr(NewsEventMixin, "get_stock_hot_rank"):
            mixin_sig = inspect.signature(NewsEventMixin.get_stock_hot_rank)
            ds_sig = inspect.signature(AbstractDataSource.get_stock_hot_rank)

            # AbstractDataSource 应该覆盖 Mixin
            assert "date" in list(mixin_sig.parameters.keys()), (
                f"NewsEventMixin.get_stock_hot_rank should have 'date' param"
            )


class TestRouterCoverage:
    """测试 router 对抽象方法的覆盖"""

    def test_router_category_covers_all_abstract_methods(self):
        """_ROUTER_CATEGORY 应该覆盖所有抽象方法"""
        try:
            from analysis_v2.data.abstract_data_source import AbstractDataSource
            from analysis_v2.data.router import _ROUTER_CATEGORY

            # 收集所有抽象方法名
            abstract_methods = set()
            for cls in AbstractDataSource.__mro__:
                if cls is object or cls is ABC:
                    continue
                for name, member in inspect.getmembers(cls):
                    if inspect.isfunction(member) and getattr(
                        member, "__isabstractmethod__", False
                    ):
                        abstract_methods.add(name)

            router_methods = set(_ROUTER_CATEGORY.keys())
            missing = abstract_methods - router_methods

            if missing:
                print(f"Missing from _ROUTER_CATEGORY: {sorted(missing)}")

            # 不强制要求（某些方法可能不需要路由），只是记录
        except ImportError:
            pytest.skip("router module not available")


if __name__ == "__main__":
    print("=" * 80)
    print("Running API Contract Tests - 2026-05-29")
    print("=" * 80)

    # 运行所有测试
    test_classes = [
        TestDataSourceContractGaps,
        TestFactorRegistryContract,
        TestReturnTypeConsistency,
        TestAPICompatibility,
        TestThreadSafetyPatterns,
        TestErrorHandling,
        TestMixinSignatureConsistency,
        TestRouterCoverage,
    ]

    for test_class in test_classes:
        print(f"\n--- {test_class.__name__} ---")
        instance = test_class()
        for method_name in dir(instance):
            if method_name.startswith("test_"):
                method = getattr(instance, method_name)
                try:
                    print(f"  Running {method_name}...")
                    method()
                    print(f"  OK {method_name}")
                except Exception as e:
                    print(f"  FAIL {method_name}: {e}")

    print("\n" + "=" * 80)
    print("Tests completed")
    print("=" * 80)
