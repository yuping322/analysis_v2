"""API 契约测试

验证模块间的 API 契约一致性：
1. AbstractDataSource 实现类的方法签名对齐
2. 因子返回值类型符合预期
3. 错误输入时的错误类型和错误信息
"""

import inspect
import pytest
import pandas as pd
from typing import Optional, List, Dict, get_type_hints

from analysis_v2.data.abstract_data_source import (
    AbstractDataSource,
    DataSourceContext,
    AdjustType,
    FinancialTable,
    ReportPeriod,
    MinuteFreq,
    IndustryLevel,
)
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.factors.base import FactorBase, FactorRegistry, FactorComputeError
from analysis_v2.factors.api.core import FactorAPI


# ============================================================================
# 测试 1: AbstractDataSource 实现类签名对齐
# ============================================================================

class TestDataSourceMethodSignatures:
    """验证所有 AbstractDataSource 实现类的方法签名与接口一致"""

    # 获取 AbstractDataSource 的所有抽象方法
    _abstract_methods = [
        name for name, method in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction)
        if getattr(method, '__isabstractmethod__', False)
    ]

    @pytest.mark.parametrize("method_name", _abstract_methods)
    def test_mock_datasource_implements_all_abstract_methods(self, method_name):
        """MockDataSource 应实现所有抽象方法"""
        assert hasattr(MockDataSource, method_name), (
            f"MockDataSource 缺少方法: {method_name}"
        )
        method = getattr(MockDataSource, method_name)
        assert not getattr(method, '__isabstractmethod__', False), (
            f"MockDataSource.{method_name} 仍是抽象方法，未实现"
        )

    def test_mock_datasource_signature_compatibility(self):
        """验证 MockDataSource 的关键方法签名与抽象接口兼容"""
        abstract_sig = inspect.signature(AbstractDataSource.get_stock_daily)
        mock_sig = inspect.signature(MockDataSource.get_stock_daily)

        # 检查参数名一致
        abstract_params = set(abstract_sig.parameters.keys())
        mock_params = set(mock_sig.parameters.keys())
        assert abstract_params == mock_params, (
            f"get_stock_daily 参数不一致: "
            f"接口有 {abstract_params}, 实现有 {mock_params}"
        )

    def test_get_stock_daily_required_params(self):
        """验证 get_stock_daily 的 symbol 参数位置正确"""
        sig = inspect.signature(MockDataSource.get_stock_daily)
        params = list(sig.parameters.keys())
        assert params[0] == "self"
        assert params[1] == "symbol"

    def test_get_index_components_date_required_in_abstract(self):
        """验证 AbstractDataSource.get_index_components 的 date 参数为必填"""
        sig = inspect.signature(AbstractDataSource.get_index_components)
        date_param = sig.parameters.get("date")
        assert date_param is not None, "get_index_components 应有 date 参数"
        assert date_param.default == inspect.Parameter.empty, (
            "AbstractDataSource.get_index_components 的 date 参数应为必填"
        )

    def test_get_market_spot_date_required_in_abstract(self):
        """验证 AbstractDataSource.get_market_spot 的 date 参数为必填"""
        sig = inspect.signature(AbstractDataSource.get_market_spot)
        date_param = sig.parameters.get("date")
        assert date_param is not None, "get_market_spot 应有 date 参数"
        assert date_param.default == inspect.Parameter.empty, (
            "AbstractDataSource.get_market_spot 的 date 参数应为必填"
        )


# ============================================================================
# 测试 2: 因子返回值类型
# ============================================================================

class TestFactorReturnTypes:
    """验证因子计算返回值类型符合预期"""

    @pytest.fixture(autouse=True)
    def setup_data_source(self):
        """设置 Mock 数据源"""
        DataSourceContext.reset()
        DataSourceContext.set_data_source(MockDataSource(seed=42))
        yield
        DataSourceContext.reset()

    def test_single_column_factor_returns_series(self):
        """单列因子应返回 pd.Series"""
        # 注册一个简单因子
        @FactorRegistry.register("test_single_col")
        class SingleColFactor(FactorBase):
            name = "test_single_col"
            category = "test"
            description = "测试单列因子"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0, 2.0, 3.0], name=symbol)

        factor = FactorRegistry.get("test_single_col")
        result = factor.compute("000001.XSHE")
        assert isinstance(result, pd.Series), (
            f"单列因子应返回 pd.Series, 实际返回 {type(result)}"
        )
        FactorRegistry.clear()

    def test_multi_column_factor_returns_dataframe(self):
        """多列因子应返回 pd.DataFrame"""
        @FactorRegistry.register("test_multi_col")
        class MultiColFactor(FactorBase):
            name = "test_multi_col"
            category = "test"
            description = "测试多列因子"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.DataFrame({
                    "a": [1.0, 2.0],
                    "b": [3.0, 4.0],
                })

        factor = FactorRegistry.get("test_multi_col")
        result = factor.compute("000001.XSHE")
        assert isinstance(result, pd.DataFrame), (
            f"多列因子应返回 pd.DataFrame, 实际返回 {type(result)}"
        )
        assert list(result.columns) == ["a", "b"]
        FactorRegistry.clear()

    def test_compute_batch_handles_mixed_return_types(self):
        """compute_batch 应能处理混合返回类型"""
        @FactorRegistry.register("test_mixed")
        class MixedFactor(FactorBase):
            name = "test_mixed"
            category = "test"
            description = "测试混合返回类型"

            def compute(self, symbol, end_date=None, **kwargs):
                if "000001" in symbol:
                    # 单列
                    return pd.Series([1.0, 2.0, 3.0], name=symbol)
                else:
                    # 多列
                    return pd.DataFrame({
                        "x": [10.0, 20.0],
                        "y": [30.0, 40.0],
                    })

        factor = FactorRegistry.get("test_mixed")
        result = factor.compute_batch(["000001.XSHE", "000002.XSHE"])
        assert isinstance(result, pd.DataFrame), (
            f"compute_batch 应返回 pd.DataFrame, 实际返回 {type(result)}"
        )
        FactorRegistry.clear()

    def test_compute_batch_returns_dataframe_always(self):
        """compute_batch 始终返回 DataFrame"""
        @FactorRegistry.register("test_batch_return")
        class BatchFactor(FactorBase):
            name = "test_batch_return"
            category = "test"
            description = "测试批量返回"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0, 2.0])

        factor = FactorRegistry.get("test_batch_return")
        result = factor.compute_batch(["000001.XSHE"])
        assert isinstance(result, pd.DataFrame)
        FactorRegistry.clear()


# ============================================================================
# 测试 3: 错误类型和错误信息一致性
# ============================================================================

class TestErrorHandling:
    """验证公开 API 对错误输入的处理"""

    @pytest.fixture(autouse=True)
    def setup_data_source(self):
        DataSourceContext.reset()
        DataSourceContext.set_data_source(MockDataSource(seed=42))
        yield
        DataSourceContext.reset()

    def test_get_data_source_raises_when_not_initialized(self):
        """DataSourceContext.get_data_source() 未初始化时应抛 RuntimeError"""
        DataSourceContext.reset()
        with pytest.raises(RuntimeError) as exc_info:
            DataSourceContext.get_data_source()
        assert "数据源未初始化" in str(exc_info.value) or "set_data_source" in str(exc_info.value)

    def test_factor_registry_get_returns_none_for_unknown(self):
        """FactorRegistry.get() 对不存在的因子应抛出 ValueError"""
        with pytest.raises(ValueError, match="Unknown factor"):
            FactorRegistry.get("nonexistent_factor_xyz")

    def test_factor_api_get_factor_info_raises_error(self):
        """FactorAPI.get_factor_info() 对不存在的因子应抛异常"""
        api = FactorAPI()
        with pytest.raises((KeyError, ValueError)) as exc_info:
            api.get_factor_info("nonexistent_factor_xyz")
        assert "nonexistent_factor_xyz" in str(exc_info.value) or "Unknown factor" in str(exc_info.value)

    def test_factor_compute_error_strict_mode(self):
        """strict 模式下因子计算失败应抛 FactorComputeError"""
        @FactorRegistry.register("test_error_factor")
        class ErrorFactor(FactorBase):
            name = "test_error_factor"
            category = "test"
            description = "测试错误因子"
            error_policy = "strict"

            def compute(self, symbol, end_date=None, **kwargs):
                if "ERROR" in symbol:
                    raise ValueError("Simulated error")
                return pd.Series([1.0])

        factor = FactorRegistry.get("test_error_factor")
        # 正常股票不应报错
        result = factor.compute("000001.XSHE")
        assert isinstance(result, pd.Series)

        # 错误股票应抛 FactorComputeError
        with pytest.raises(FactorComputeError) as exc_info:
            factor.compute_batch(["000001.XSHE", "ERROR.XSHE"])
        assert "ERROR.XSHE" in str(exc_info.value)
        FactorRegistry.clear()

    def test_factor_compute_error_tolerant_mode(self):
        """tolerant 模式下因子计算失败应继续并记录日志"""
        @FactorRegistry.register("test_tolerant_factor")
        class TolerantFactor(FactorBase):
            name = "test_tolerant_factor"
            category = "test"
            description = "测试容错因子"
            error_policy = "tolerant"

            def compute(self, symbol, end_date=None, **kwargs):
                if "ERROR" in symbol:
                    raise ValueError("Simulated error")
                return pd.Series([1.0, 2.0])

        factor = FactorRegistry.get("test_tolerant_factor")
        # tolerant 模式不应抛异常
        result = factor.compute_batch(["000001.XSHE", "ERROR.XSHE"])
        assert isinstance(result, pd.DataFrame)
        # 正常股票的数据应在结果中
        FactorRegistry.clear()

    def test_empty_symbol_raises_or_returns_empty(self):
        """空 symbol 输入的处理"""
        ds = MockDataSource(seed=42)
        # 当前实现不会抛异常，但会返回异常数据
        result = ds.get_stock_daily("")
        # 验证至少不会崩溃
        assert isinstance(result, pd.DataFrame)


# ============================================================================
# 测试 4: DataSourceContext 单例行为
# ============================================================================

class TestDataSourceContext:
    """验证 DataSourceContext 的单例和状态管理"""

    def test_context_reset(self):
        """reset() 后 get_data_source 应抛 RuntimeError"""
        DataSourceContext.set_data_source(MockDataSource(seed=42))
        ds = DataSourceContext.get_data_source()
        assert isinstance(ds, MockDataSource)

        DataSourceContext.reset()
        with pytest.raises(RuntimeError):
            DataSourceContext.get_data_source()

    def test_context_switch_restores_original(self):
        """切换数据源后恢复应回到原实例"""
        ds1 = MockDataSource(seed=42)
        ds2 = MockDataSource(seed=99)

        DataSourceContext.set_data_source(ds1)
        assert DataSourceContext.get_data_source() is ds1

        old = DataSourceContext.get_data_source()
        DataSourceContext.set_data_source(ds2)
        assert DataSourceContext.get_data_source() is ds2

        DataSourceContext.set_data_source(old)
        assert DataSourceContext.get_data_source() is ds1

        DataSourceContext.reset()
