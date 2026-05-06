"""
契约测试 3: 错误类型一致性

验证:
- 公开 API 抛出的异常类型一致
- 错误信息格式统一
- 参数校验错误有明确的类型
"""
import pytest
import pandas as pd
from unittest.mock import MagicMock, patch


class TestErrorTypeConsistency:
    """测试错误类型一致性"""

    def test_data_source_invalid_symbol_raises_value_error(self):
        """验证无效股票代码应抛出 ValueError"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource

        # 测试抽象基类的接口定义
        # 具体实现应遵循相同的错误类型
        # 这里测试一个具体实现（如 AkShareDataSource）
        from analysis_v2.data.akshare_adapter import AkShareDataSource

        ds = AkShareDataSource()

        with pytest.raises(ValueError, match="symbol"):
            ds.get_stock_daily("INVALID.SZ", end_date="2024-01-01")

    def test_factor_invalid_date_format_raises_value_error(self):
        """验证无效日期格式应抛出 ValueError"""
        from analysis_v2.factors.base import FactorBase

        class MockFactor(FactorBase):
            name = "test_factor"
            category = "test"
            description = "测试因子"

            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0], index=[pd.Timestamp("2024-01-01")])

        factor = MockFactor()

        with pytest.raises(ValueError, match="date"):
            factor.compute("000001.SZ", end_date="invalid-date")

    def test_cache_key_not_found_raises_key_error(self):
        """验证缓存键不存在时抛出 KeyError"""
        from analysis_v2.core.cache import CacheManager

        # 测试缓存接口的错误类型
        cm = CacheManager()

        with pytest.raises(KeyError):
            cm.get("non-existent-key")

    def test_error_messages_include_context(self):
        """验证错误信息包含足够的上下文信息"""
        from analysis_v2.factors.base import FactorBase

        class MockErrorFactor(FactorBase):
            name = "test_error"
            category = "test"
            description = "测试错误因子"

            def compute(self, symbol, end_date=None, **kwargs):
                raise ValueError(f"计算失败: {symbol} 在 {end_date} 无数据")

        factor = MockErrorFactor()

        try:
            factor.compute("000001.SZ", end_date="2024-01-01")
        except ValueError as e:
            assert "000001.SZ" in str(e)
            assert "2024-01-01" in str(e)
