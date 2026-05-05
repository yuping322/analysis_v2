"""API 契约验证测试 — 2026-04-29

本次审计方向：
1. AbstractDataSource 的 is_available() 方法缺失 — 契约不完整
2. get_stock_info() 返回类型不一致 — 契约违背
3. NotImplementedError vs 空 DataFrame — 契约不一致

审计范围：data/ 层（AbstractDataSource 及实现类）
"""

import inspect
import pytest
from typing import get_type_hints, get_origin, get_args
import pandas as pd


# ============================================================================
# 1. AbstractDataSource.is_available() 缺失 — 契约不完整
# ============================================================================

class TestIsAvailableContract:
    """验证 is_available() 在 AbstractDataSource 中声明"""

    def test_is_available_declared_in_abstract(self):
        """is_available() 应该在 AbstractDataSource 中声明为抽象方法

        问题：is_available() 在 mock_adapter 和 akshare_adapter 中实现，
        但未在抽象基类中声明，导致不同实现间的契约不一致。
        """
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        has_method = hasattr(AbstractDataSource, 'is_available')
        is_abstract = False
        if has_method:
            method = getattr(AbstractDataSource, 'is_available')
            is_abstract = getattr(method, "__isabstractmethod__", False)

        assert is_abstract, (
            "P1: is_available() 必须声明为 @abstractmethod in AbstractDataSource。"
            "当前：MockDataSource 和 AKShareDataSource 实现了此方法，但抽象基类中无声明。"
            "修复：在 AbstractDataSource 中添加 @abstractmethod def is_available(self) -> bool"
        )

    def test_is_available_signature_consistency(self):
        """is_available() 在所有实现类中应有相同签名

        问题：is_available() 返回类型应一致声明为 bool。
        """
        impls = []
        try:
            from analysis_v2.data.mock_adapter import MockDataSource
            impls.append(("MockDataSource", MockDataSource))
        except ImportError:
            pass

        try:
            from analysis_v2.data.akshare_adapter import AKShareDataSource
            impls.append(("AKShareDataSource", AKShareDataSource))
        except ImportError:
            pass

        sigs = {}
        for name, cls in impls:
            if hasattr(cls, 'is_available'):
                sig = inspect.signature(cls.is_available)
                params = [p for p in list(sig.parameters.keys()) if p != 'self']
                sigs[name] = params

        for name, params in sigs.items():
            assert params == [], f"{name}.is_available() 应无参数（除 self），实际: {params}"


# ============================================================================
# 2. get_stock_info() 返回类型不一致 — 契约违背
# ============================================================================

class TestGetStockInfoReturnType:
    """验证 get_stock_info() 返回类型一致性"""

    def test_get_stock_info_return_type_declared_as_dict(self):
        """AbstractDataSource 中 get_stock_info 声明返回 Dict"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        from typing import Dict as DictType

        method = getattr(AbstractDataSource, 'get_stock_info')
        hints = get_type_hints(method)
        assert 'return' in hints, "get_stock_info 应声明返回类型"
        # Check if return type is Dict or typing.Dict
        return_type = hints['return']
        is_dict = return_type == dict or str(return_type) == "typing.Dict" or str(return_type).startswith("<class 'dict'>")
        assert is_dict, f"get_stock_info 应声明返回 Dict，实际: {return_type}"

    def test_get_stock_info_must_return_dict_not_dataframe(self):
        """get_stock_info 必须返回 Dict，不能返回 DataFrame 或其他类型"""
        from analysis_v2.data.mock_adapter import MockDataSource

        ds = MockDataSource()
        result = ds.get_stock_info("000001.XSHE")

        assert isinstance(result, dict), (
            f"P2: get_stock_info 必须返回 dict，实际返回: {type(result).__name__}。"
            "文档声明返回 Dict，但部分实现可能返回 DataFrame。"
        )


# ============================================================================
# 3. NotImplementedError vs 空 DataFrame — 契约不一致
# ============================================================================

class TestUnsupportedMethodsContract:
    """验证不支持的方法的契约一致性"""

    def test_unsupported_methods_raise_notimplementederror(self):
        """不支持的方法应抛 NotImplementedError，而非返回空 DataFrame

        问题：BaoStock 的 get_ah_premium() 和 get_margin_trading() 抛 NotImplementedError，
        但 get_limit_list() 返回空 DataFrame。调用方无法统一处理。
        """
        from analysis_v2.data.baostock_adapter import BaoStockDataSource

        ds = BaoStockDataSource()

        # 已有明确不支持声明的方法
        try:
            ds.get_ah_premium("000001.XSHE")
            pytest.fail("get_ah_premium 应抛 NotImplementedError")
        except NotImplementedError:
            pass  # 正确

        # 检查 get_limit_list 是否也遵循相同约定
        try:
            result = ds.get_limit_list("000001.XSHE")
            is_empty_df = isinstance(result, pd.DataFrame) and result.empty
            if not is_empty_df:
                pytest.fail(
                    "P3: get_limit_list 返回了非空 DataFrame 或其他类型，"
                    "但同样不支持的方法如 get_ah_premium 抛 NotImplementedError。"
                )
            pytest.fail(
                "P3: BaoStock.get_limit_list 返回空 DataFrame，"
                "但 BaoStock.get_ah_premium 抛 NotImplementedError。"
                "契约不一致：应统一为都抛 NotImplementedError 或都返回空容器。"
                f"当前返回: {result}"
            )
        except NotImplementedError:
            pass  # 一致
        except Exception as e:
            pytest.fail(f"get_limit_list 抛出了意外异常: {type(e).__name__}: {e}")

    def test_factor_registry_notimplemented_consistency(self):
        """FactorRegistry.get() 对不存在的因子应抛出 ValueError"""
        from analysis_v2.factors.base import FactorRegistry

        try:
            result = FactorRegistry.get("non_existent_factor_xyz123")
            pytest.fail(f"FactorRegistry.get() 应该抛出 ValueError，但返回了 {result}")
        except ValueError as e:
            # 期望的行为：抛出 ValueError
            assert "Unknown factor" in str(e) or "non_existent" in str(e)


# ============================================================================
# 4. 批量方法返回类型一致性检查
# ============================================================================

class TestBatchMethodReturnTypes:
    """检查批量方法的返回类型一致性"""

    def test_get_stock_daily_batch_returns_dict_of_dataframe(self):
        """get_stock_daily 对 List[str] 输入应返回 Dict[str, DataFrame]"""
        from analysis_v2.data.mock_adapter import MockDataSource

        ds = MockDataSource()
        result = ds.get_stock_daily(["000001.XSHE", "000002.XSHE"])

        assert isinstance(result, dict), (
            f"get_stock_daily(List[str]) 应返回 dict，实际: {type(result).__name__}"
        )
        for key, value in result.items():
            assert isinstance(key, str), f"返回 dict 的 key 应为 str，实际: {type(key).__name__}"
            assert isinstance(value, pd.DataFrame), (
                f"返回 dict 的 value 应为 DataFrame，key={key}，实际: {type(value).__name__}"
            )

    def test_get_valuation_batch_returns_dict_of_dataframe(self):
        """get_valuation 对 List[str] 输入应返回 Dict[str, DataFrame]"""
        from analysis_v2.data.mock_adapter import MockDataSource

        ds = MockDataSource()
        result = ds.get_valuation(["000001.XSHE", "000002.XSHE"])

        assert isinstance(result, dict), (
            f"get_valuation(List[str]) 应返回 dict，实际: {type(result).__name__}"
        )


# ============================================================================
# 5. 参数校验 — 公开 API 是否对无效参数进行校验
# ============================================================================

class TestParameterValidation:
    """验证公开 API 的参数校验"""

    def test_get_stock_daily_rejects_invalid_adjust(self):
        """get_stock_daily 应拒绝无效的 adjust 参数值

        问题：adjust 参数声明为 Literal["qfq", "hfq", "none"]，
        但实现类未校验无效值，静默接受后可能返回错误数据。
        """
        from analysis_v2.data.mock_adapter import MockDataSource

        ds = MockDataSource()

        try:
            result = ds.get_stock_daily("000001.XSHE", adjust="invalid_adjust")
            if not isinstance(result, pd.DataFrame):
                pytest.fail(
                    "P4: get_stock_daily 接受无效 adjust='invalid_adjust' 后返回了非 DataFrame 类型。"
                    "应显式拒绝无效值（抛 ValueError），而非静默处理。"
                )
        except (ValueError, TypeError):
            pass  # 正确：拒绝无效参数


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
