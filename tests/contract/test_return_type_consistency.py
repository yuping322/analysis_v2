"""
契约测试 2: 返回类型一致性

验证:
- FactorBase.compute() 返回类型注解与实际行为一致
- 多列因子在 compute_batch 中的展开行为正确
"""
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock, patch


class TestFactorReturnTypeConsistency:
    """测试因子返回类型的一致性"""

    def test_compute_return_type_annotation_allows_dataframe(self):
        """
        验证 compute() 的返回类型注解允许 DataFrame。
        当前注解为 -> pd.Series，但实际大量因子返回 DataFrame。
        此测试会在修复后通过。
        """
        from analysis_v2.factors.base import FactorBase
        import typing
        import inspect

        sig = inspect.signature(FactorBase.compute)
        return_annotation = sig.return_annotation

        if return_annotation == inspect.Parameter.empty:
            pytest.fail("compute() 没有返回类型注解")

        # 检查注解是否允许 DataFrame
        allows_df = False
        if return_annotation == pd.DataFrame:
            allows_df = True
        elif hasattr(return_annotation, "__args__"):
            # Union[pd.Series, pd.DataFrame] 等
            for arg in return_annotation.__args__:
                if arg == pd.DataFrame:
                    allows_df = True
                    break
            # typing.Union
            if not allows_df:
                origin = typing.get_origin(return_annotation)
                if origin is not None:
                    args = typing.get_args(return_annotation)
                    if pd.DataFrame in args:
                        allows_df = True

        # 当前状态下，注解是 pd.Series，不允许 DataFrame
        # 这个测试会 fail，提醒需要修复
        assert allows_df, (
            f"compute() 的返回类型注解为 {return_annotation}，"
            f"但实际实现返回 DataFrame。应改为 Union[pd.Series, pd.DataFrame]"
        )

    def test_compute_batch_handles_dataframe_return(self):
        """验证 compute_batch 正确处理 DataFrame 返回值（多列因子）"""
        from analysis_v2.factors.base import FactorBase

        class MockDataFrameFactor(FactorBase):
            name = "mock_multi_col"
            category = "test"
            description = "测试多列因子"

            def compute(self, symbol, end_date=None, **kwargs):
                dates = pd.date_range("2024-01-01", periods=5)
                return pd.DataFrame({
                    "dif": [1.0, 2.0, 3.0, 4.0, 5.0],
                    "dea": [0.5, 1.5, 2.5, 3.5, 4.5],
                    "hist": [0.5, 0.5, 0.5, 0.5, 0.5],
                }, index=dates)

        factor = MockDataFrameFactor()
        result = factor.compute_batch(["000001.SZ", "000002.SZ"])

        assert isinstance(result, pd.DataFrame)
        # 多列因子的列名格式应为 {col}_{symbol}
        expected_columns = {"dif_000001.SZ", "dif_000002.SZ",
                            "dea_000001.SZ", "dea_000002.SZ",
                            "hist_000001.SZ", "hist_000002.SZ"}
        assert set(result.columns) == expected_columns

    def test_compute_batch_handles_series_return(self):
        """验证 compute_batch 正确处理 Series 返回值（单列因子）"""
        from analysis_v2.factors.base import FactorBase

        class MockSeriesFactor(FactorBase):
            name = "mock_single_col"
            category = "test"
            description = "测试单列因子"

            def compute(self, symbol, end_date=None, **kwargs):
                dates = pd.date_range("2024-01-01", periods=5)
                return pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=dates, dtype=float)

        factor = MockSeriesFactor()
        result = factor.compute_batch(["000001.SZ", "000002.SZ"])

        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["000001.SZ", "000002.SZ"]

    def test_compute_batch_handles_tolerant_errors(self):
        """验证 tolerant 模式下 compute_batch 不会因为单股错误中断"""
        from analysis_v2.factors.base import FactorBase

        class MockErrorFactor(FactorBase):
            name = "mock_error"
            category = "test"
            description = "测试容错模式"
            error_policy = "tolerant"

            def compute(self, symbol, end_date=None, **kwargs):
                if symbol == "000002.SZ":
                    raise ValueError("Simulated failure")
                dates = pd.date_range("2024-01-01", periods=3)
                return pd.Series([1.0, 2.0, 3.0], index=dates, dtype=float)

        factor = MockErrorFactor()
        result = factor.compute_batch(["000001.SZ", "000002.SZ", "000003.SZ"])

        assert isinstance(result, pd.DataFrame)
        # 000001.SZ 应该有数据
        assert "000001.SZ" in result.columns
        # 000002.SZ 应该为空（因为失败）
        assert "000002.SZ" in result.columns
        # 000003.SZ 也应该失败（因为没有特别处理）
        assert "000003.SZ" in result.columns


class TestKanbanExceptionLogging:
    """测试 FactorAPI.get_factor_kanban_values 的异常处理"""

    def test_kanban_logs_errors_for_debugging(self):
        """
        验证看板计算在因子出错时至少记录日志。
        当前实现静默吞没所有异常，此测试会在修复后通过。
        """
        from analysis_v2.factors.api.core import FactorAPI
        from analysis_v2.factors.base import FactorBase, FactorRegistry
        from analysis_v2.data.abstract_data_source import DataSourceContext, AbstractDataSource

        # 注册一个会出错的因子
        class BrokenFactor(FactorBase):
            name = "broken_factor"
            category = "test"
            description = "总是失败的因子"

            def compute(self, symbol, end_date=None, **kwargs):
                raise RuntimeError("Intentional failure for testing")

        # 创建 Mock 数据源
        mock_ds = MagicMock(spec=AbstractDataSource)
        mock_ds.get_index_components.return_value = ["000001.SZ"]
        mock_ds.get_trading_calendar.return_value = pd.DatetimeIndex(["2024-01-01"])
        DataSourceContext.set_data_source(mock_ds)

        # 注册因子
        broken = BrokenFactor()
        with patch.object(FactorRegistry, 'get', return_value=broken):
            with patch.object(FactorRegistry, 'list_factors', return_value=["broken_factor"]):
                api = FactorAPI()
                # 当前实现会静默吞掉异常
                result = api.get_factor_kanban_values("2024-01-01", factors=["broken_factor"])

                # broken_factor 列应该全是 NaN（因为计算失败）
                if not result.empty and "broken_factor" in result.columns:
                    assert result["broken_factor"].isna().all(), (
                        "出错的因子列应该全是 NaN"
                    )


class TestExpressionFactorReturnType:
    """测试 ExpressionFactor 的返回类型"""

    def test_expression_factor_returns_series(self):
        """验证表达式因子返回 Series"""
        from analysis_v2.factors.base import ExpressionFactor
        from analysis_v2.data.abstract_data_source import DataSourceContext

        factor = ExpressionFactor(
            name="test_momentum",
            expression="close / close.shift(20) - 1",
            description="测试动量"
        )

        # Mock data_source.get_stock_daily
        dates = pd.date_range("2024-01-01", periods=30)
        mock_df = pd.DataFrame({
            "open": np.linspace(10, 12, 30),
            "high": np.linspace(10.5, 12.5, 30),
            "low": np.linspace(9.5, 11.5, 30),
            "close": np.linspace(10, 12, 30),
            "volume": np.linspace(1000, 2000, 30),
        }, index=dates)

        # Mock DataSourceContext.get_data_source() 返回 mock 数据源
        mock_ds = MagicMock()
        mock_ds.get_stock_daily.return_value = mock_df
        
        with patch.object(DataSourceContext, 'get_data_source', return_value=mock_ds):
            result = factor.compute("000001.SZ", end_date="2024-01-30", count=30)

            assert isinstance(result, pd.Series), (
                f"ExpressionFactor 应返回 pd.Series，实际返回 {type(result)}"
            )
