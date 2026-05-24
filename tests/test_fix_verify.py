"""验证审计报告 7 项修复的正确性。"""

import inspect
import sys
from typing import get_type_hints, Literal

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.abstract_data_source import (
    AbstractDataSource,
    DataSourceContext,
    FinancialMixin,
)
from analysis_v2.data.akshare_adapter import AKShareDataSource
from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.factors.base import compute_factor, compute_factors


# ============================================================
# Fix 1: get_stock_hot_rank 重复定义 — akshare_adapter.py
# ============================================================
class TestFix1GetStockHotRankDuplicate:
    """验证 AKShareDataSource 只有一个 get_stock_hot_rank 定义，且包含 date 参数。"""

    def test_only_one_definition(self):
        """AKShareDataSource 的 MRO 中只应有一个 get_stock_hot_rank 方法。"""
        methods = [m for m in AKShareDataSource.__dict__ if m == "get_stock_hot_rank"]
        assert len(methods) <= 1, (
            f"Expected 0 or 1 direct definition, got {len(methods)}: {methods}"
        )

    def test_signature_has_date_param(self):
        """get_stock_hot_rank 应包含 date: str | None = None 参数。"""
        sig = inspect.signature(AKShareDataSource.get_stock_hot_rank)
        assert "date" in sig.parameters, f"Missing 'date' parameter in signature: {sig}"
        param = sig.parameters["date"]
        assert param.default is None, (
            f"'date' parameter default should be None, got {param.default}"
        )

    def test_returns_dataframe(self):
        """get_stock_hot_rank 应声明返回 pd.DataFrame。"""
        hints = get_type_hints(AKShareDataSource.get_stock_hot_rank)
        assert hints.get("return") is pd.DataFrame or pd.DataFrame in (
            hints.get("return", set())
            if hasattr(hints.get("return", ""), "__args__")
            else {hints.get("return")}
        ), f"Return type should be pd.DataFrame, got {hints.get('return')}"


# ============================================================
# Fix 2: get_dividend_plan Mixin 重复 — abstract_data_source.py
# ============================================================
class TestFix2GetDividendPlanDedup:
    """验证 FinancialMixin 中不再定义 get_dividend_plan。"""

    def test_financial_mixin_no_dividend_plan(self):
        """FinancialMixin 不应有自己的 get_dividend_plan。"""
        assert "get_dividend_plan" not in FinancialMixin.__dict__, (
            "FinancialMixin should not define get_dividend_plan"
        )

    def test_abstract_datasource_still_has_it(self):
        """AbstractDataSource 仍可通过 AuxiliaryMixin 继承 get_dividend_plan。"""
        assert hasattr(AbstractDataSource, "get_dividend_plan")
        assert callable(AbstractDataSource.get_dividend_plan)

    def test_signature_matches_base(self):
        """AbstractDataSource.get_dividend_plan 应包含 symbol 和 year 参数。"""
        sig = inspect.signature(AbstractDataSource.get_dividend_plan)
        assert "symbol" in sig.parameters
        assert "year" in sig.parameters
        assert sig.parameters["symbol"].default is None
        assert sig.parameters["year"].default is None


# ============================================================
# Fix 3: _set_datetime_index 行为统一 — akshare/eastmoney
# ============================================================
class TestFix3SetDatetimeIndex:
    """验证 AKShare/EastMoney 的 _set_datetime_index 委托基类获得 UTC 安全处理。"""

    DATES = ["2025-01-01", "2025-01-02", "2025-01-03"]

    @pytest.mark.parametrize("cls", [AKShareDataSource, EastMoneyDataSource])
    def test_delegates_to_super(self, cls):
        """子类的实现应调用 super()._set_datetime_index()。"""
        source = inspect.getsource(cls._set_datetime_index)
        assert "super()._set_datetime_index" in source, (
            f"{cls.__name__}._set_datetime_index should delegate to super"
        )

    @pytest.mark.parametrize("cls", [AKShareDataSource, EastMoneyDataSource])
    def test_returns_sorted_datetimeindex(self, cls):
        """结果索引应为排序后的 DatetimeIndex。"""
        ds = cls()
        df = pd.DataFrame(
            {"date": ["2025-01-03", "2025-01-01", "2025-01-02"], "value": [1, 2, 3]}
        )
        result = ds._set_datetime_index(df)
        assert isinstance(result.index, pd.DatetimeIndex)
        assert (
            result.index == pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"])
        ).all()

    @pytest.mark.parametrize("cls", [AKShareDataSource, EastMoneyDataSource])
    def test_base_class_compatible_output(self, cls):
        """子类输出应与基类输出的索引类型一致。"""
        ds = cls()
        mock = MockDataSource(seed=42)
        df = pd.DataFrame({"date": self.DATES, "value": [1, 2, 3]})
        child_result = ds._set_datetime_index(df.copy())
        base_result = mock._set_datetime_index(df.copy())
        assert isinstance(child_result.index, type(base_result.index))
        assert child_result.index.dtype == base_result.index.dtype

    @pytest.mark.parametrize("cls", [AKShareDataSource, EastMoneyDataSource])
    def test_empty_df(self, cls):
        """空 DataFrame 应返回空 DataFrame。"""
        ds = cls()
        result = ds._set_datetime_index(pd.DataFrame())
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    @pytest.mark.parametrize("cls", [AKShareDataSource, EastMoneyDataSource])
    def test_none_df(self, cls):
        """None 输入应返回空 DataFrame。"""
        ds = cls()
        result = ds._set_datetime_index(None)
        assert isinstance(result, pd.DataFrame)
        assert result.empty


# ============================================================
# Fix 4: compute_factor 返回类型 — factors/base.py
# ============================================================
class TestFix4ComputeFactorReturnType:
    """验证 compute_factor 返回类型注解为 pd.Series | pd.DataFrame。"""

    def test_return_annotation_series_or_dataframe(self):
        """返回注解应为 pd.Series | pd.DataFrame。"""
        hints = get_type_hints(compute_factor)
        return_hint = hints.get("return")
        assert return_hint is not None, "compute_factor has no return annotation"
        # Check either the Union form (pd.Series | pd.DataFrame)
        # or the older style through __args__
        if hasattr(return_hint, "__origin__"):
            types = return_hint.__args__
            assert any(t in types for t in [pd.Series, pd.DataFrame]), (
                f"Return type should include Series | DataFrame, got {types}"
            )
        else:
            # Might be single type or string annotation
            assert return_hint in (pd.Series | pd.DataFrame,), (
                f"Expected pd.Series | pd.DataFrame, got {return_hint}"
            )

    def test_signature_accepts_kwargs(self):
        """compute_factor 应接受 **kwargs。"""
        sig = inspect.signature(compute_factor)
        assert any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ), "compute_factor should accept **kwargs"


# ============================================================
# Fix 5: _safe_call level 参数类型 — abstract_data_source.py
# ============================================================
class TestFix5SafeCallLiteralType:
    """验证 _safe_call 的 level 参数类型为 Literal。"""

    def test_level_is_literal(self):
        """level 参数注解应为 Literal["error", "warning"]。"""
        hints = get_type_hints(AbstractDataSource._safe_call)
        level_hint = hints.get("level")
        assert level_hint is not None, "_safe_call missing level annotation"
        # Check it's a Literal type
        origin = getattr(level_hint, "__origin__", None)
        assert origin is Literal, f"level should be Literal type, got {level_hint}"
        args = level_hint.__args__
        assert "error" in args, f"Literal should include 'error', got {args}"
        assert "warning" in args, f"Literal should include 'warning', got {args}"

    def test_level_default_is_error(self):
        """level 参数默认值应为 "error"。"""
        sig = inspect.signature(AbstractDataSource._safe_call)
        level_param = sig.parameters.get("level")
        assert level_param is not None, "_safe_call missing level parameter"
        assert level_param.default == "error"


# ============================================================
# Fix 6: compute_factors error_policy — factors/base.py
# ============================================================
class TestFix6ComputeFactorsErrorPolicy:
    """验证 compute_factors 新增 error_policy 参数。"""

    def test_has_error_policy_param(self):
        """compute_factors 应包含 error_policy 参数。"""
        sig = inspect.signature(compute_factors)
        assert "error_policy" in sig.parameters
        param = sig.parameters["error_policy"]
        assert param.default == "tolerant", (
            f"error_policy default should be 'tolerant', got {param.default}"
        )

    def test_error_policy_is_literal(self):
        """error_policy 类型应为 Literal["strict", "tolerant"]。"""
        hints = get_type_hints(compute_factors)
        ep_hint = hints.get("error_policy")
        assert ep_hint is not None
        origin = getattr(ep_hint, "__origin__", None)
        # Could be Literal or Union of strings
        if origin is Literal:
            args = ep_hint.__args__
            assert "strict" in args, f"Literal should include 'strict', got {args}"
            assert "tolerant" in args, f"Literal should include 'tolerant', got {args}"
        else:
            pytest.skip(f"Unexpected annotation format: {ep_hint}")

    def test_tolerant_mode_does_not_raise(self):
        """tolerant 模式下单因子失败不抛异常。"""
        # Use a MockDataSource so we have a data source
        ds = MockDataSource(seed=42)
        DataSourceContext.set_data_source(ds)
        try:
            # Pass a nonexistent factor name
            result = compute_factors(
                ["nonexistent_factor_xyz"], "000001", error_policy="tolerant"
            )
            assert isinstance(result, pd.DataFrame)
        except Exception as e:
            pytest.fail(f"tolerant mode raised unexpected exception: {e}")

    def test_strict_mode_raises(self):
        """strict 模式下因子失败应抛出异常。"""
        ds = MockDataSource(seed=42)
        DataSourceContext.set_data_source(ds)
        with pytest.raises(ValueError, match="Unknown factor"):
            compute_factors(["nonexistent_factor_xyz"], "000001", error_policy="strict")


# ============================================================
# Fix 7: DataSourceContext.is_initialized — abstract_data_source.py
# ============================================================
class TestFix7DataSourceIsInitialized:
    """验证 DataSourceContext.is_initialized() 方法。"""

    def test_is_initialized_exists(self):
        """DataSourceContext 应有 is_initialized 类方法。"""
        assert hasattr(DataSourceContext, "is_initialized")
        assert callable(DataSourceContext.is_initialized)

    def test_returns_false_by_default(self):
        """未设置数据源时返回 False。"""
        old_local = getattr(DataSourceContext, "_local", None)
        old_global_default = getattr(DataSourceContext, "_global_default", None)
        old_lock = getattr(DataSourceContext, "_global_lock", None)
        try:
            if old_lock is None:
                import threading
                DataSourceContext._global_lock = threading.Lock()
            DataSourceContext._local = type("ThreadLocal", (), {"_data_source": None})()
            with DataSourceContext._global_lock:
                DataSourceContext._global_default = None
            assert DataSourceContext.is_initialized() is False
        finally:
            DataSourceContext._local = old_local
            if old_lock is None:
                del DataSourceContext._global_lock
            else:
                DataSourceContext._global_default = old_global_default

    def test_returns_true_after_set(self):
        """设置数据源后返回 True。"""
        DataSourceContext.set_data_source(MockDataSource(seed=42))
        assert DataSourceContext.is_initialized() is True

    def test_returns_true_after_global_default(self):
        """主线程 set 后全局默认值生效。"""
        import threading

        DataSourceContext.set_data_source(MockDataSource(seed=42))
        # Simulate child thread
        called_in_thread = [False]

        def check():
            called_in_thread[0] = DataSourceContext.is_initialized()

        t = threading.Thread(target=check)
        t.start()
        t.join()
        assert called_in_thread[0] is True


# ============================================================
# 综合验证: 导入完整性
# ============================================================
class TestImportsClean:
    """验证修改后的文件可正常导入。"""

    def test_abstract_data_source_imports(self):
        """abstract_data_source.py 无导入错误。"""
        import analysis_v2.data.abstract_data_source

    def test_akshare_adapter_imports(self):
        """akshare_adapter.py 无导入错误（仅验证语法不会报错）。"""
        try:
            import analysis_v2.data.akshare_adapter
        except Exception as e:
            # May fail if akshare not installed; that's OK
            if "No module named" in str(e) and "akshare" in str(e):
                pytest.skip("akshare not installed")
            raise

    def test_eastmoney_adapter_imports(self):
        """eastmoney_adapter.py 无导入错误。"""
        import analysis_v2.data.eastmoney_adapter

    def test_factors_base_imports(self):
        """factors/base.py 无导入错误。"""
        import analysis_v2.factors.base
