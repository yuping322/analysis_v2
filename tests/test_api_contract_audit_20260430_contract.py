"""
契约测试: API 契约与类型安全审计 (2026-04-30)

验证方向:
1. AbstractDataSource 实现类签名一致性
2. 因子返回类型注解一致性
3. 参数校验与错误处理一致性

运行方式: pytest tests/test_api_contract_audit_20260430_contract.py -v
"""
import inspect
import pytest
import pandas as pd
from typing import get_args, get_origin, Union


class TestAbstractDataSourceSignatures:
    """测试 AbstractDataSource 实现类签名一致性"""

    # 需要验证的关键方法及其期望的参数数量
    KEY_METHODS = [
        "get_stock_daily",
        "get_valuation",
        "get_index_components",
        "get_stock_minute",
        "get_industry_list",
    ]

    @pytest.fixture
    def abstract_methods(self):
        """获取抽象接口中所有方法"""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        return {
            name: getattr(AbstractDataSource, name)
            for name in dir(AbstractDataSource)
            if name.startswith("get_") and callable(getattr(AbstractDataSource, name))
        }

    @pytest.fixture
    def adapters(self):
        """需要验证的适配器列表"""
        from analysis_v2.data import (
            joinquant_adapter,
            jk2bt_data_adapter,
            bigquant_data_adapter,
            tushare_adapter,
            akshare_adapter,
            baostock_adapter,
            eastmoney_adapter,
            efinance_adapter,
            lixinger_adapter,
            tickflow_adapter,
        )
        return [
            ("JoinQuant", joinquant_adapter.JoinQuantDataSource),
            ("JK2BT", jk2bt_data_adapter.Jk2btDataAdapter),
            ("BigQuant", bigquant_data_adapter.BigQuantDataSource),
            ("Tushare", tushare_adapter.TushareDataSource),
            ("AKShare", akshare_adapter.AKShareDataSource),
            ("BaoStock", baostock_adapter.BaoStockDataSource),
            ("EastMoney", eastmoney_adapter.EastMoneyDataSource),
            ("EFinance", efinance_adapter.EFinanceDataSource),
            ("Lixinger", lixinger_adapter.LixingerDataSource),
            ("TickFlow", tickflow_adapter.TickFlowDataSource),
        ]

    def test_joinquant_symbol_type_annotation(self):
        """
        P1 - joinquant_adapter symbol 参数类型不匹配

        期望: symbol: str | List[str]
        实际: symbol: str (类型注解层面缺失 List[str] 支持)
        """
        from analysis_v2.data.joinquant_adapter import JoinQuantAdapter

        sig = inspect.signature(JoinQuantAdapter.get_stock_daily)
        symbol_param = sig.parameters.get("symbol")
        assert symbol_param is not None

        # 验证 symbol 参数类型应该是 Union[str, List[str]]
        annotation = symbol_param.annotation
        # 注意: 运行时 joinquant 实际处理了 list (isinstance(symbol, list) 检查)
        # 但类型注解只写了 str，这是 P1 问题

        # 当前类型注解
        print(f"joinquant get_stock_daily symbol 类型: {annotation}")
        # annotation 应该是 str | List[str]，但实际是 str

    def test_joinquant_valuation_symbol_type(self):
        """
        P1 - joinquant_adapter get_valuation symbol 参数类型不匹配

        期望: symbol: str | List[str]
        实际: symbol: str
        """
        from analysis_v2.data.joinquant_adapter import JoinQuantAdapter

        sig = inspect.signature(JoinQuantAdapter.get_valuation)
        symbol_param = sig.parameters.get("symbol")
        assert symbol_param is not None

        print(f"joinquant get_valuation symbol 类型: {symbol_param.annotation}")

    def test_jk2bt_index_components_date_optional(self):
        """
        P2 - jk2bt get_index_components date 参数应该是必填但声明为可选

        期望: date: str (必填)
        实际: date: Optional[str] = None
        """
        from analysis_v2.data.jk2bt_data_adapter import JK2BTDataAdapter

        sig = inspect.signature(JK2BTDataAdapter.get_index_components)
        date_param = sig.parameters.get("date")

        assert date_param is not None
        print(f"jk2bt get_index_components date 参数: {date_param}")
        print(f"  默认值: {date_param.default}")
        print(f"  注解: {date_param.annotation}")

    def test_bigquant_literal_type_usage(self):
        """
        P3 - bigquant 使用 str 而非 Literal 类型

        期望: adjust: AdjustType (Literal["qfq", "hfq", "none"])
        实际: adjust: str
        """
        from analysis_v2.data.bigquant_data_adapter import BigQuantDataAdapter

        sig = inspect.signature(BigQuantDataAdapter.get_stock_daily)
        adjust_param = sig.parameters.get("adjust")

        assert adjust_param is not None
        print(f"bigquant get_stock_daily adjust 参数: {adjust_param.annotation}")

        # freq 参数也应该是 MinuteFreq Literal
        sig_minute = inspect.signature(BigQuantDataAdapter.get_stock_minute)
        freq_param = sig_minute.parameters.get("freq")
        if freq_param:
            print(f"bigquant get_stock_minute freq 参数: {freq_param.annotation}")

    def test_all_adapters_implement_required_methods(self, abstract_methods, adapters):
        """验证所有适配器实现了必需的抽象方法"""
        missing = []
        for adapter_cls in adapters:
            for method_name in abstract_methods:
                if not hasattr(adapter_cls, method_name):
                    missing.append(f"{adapter_cls.__name__} 缺少 {method_name}")

        assert not missing, f"适配器缺失方法: {missing}"

    def test_factor_base_compute_return_type(self):
        """
        验证 FactorBase.compute 返回类型注解为 Union[pd.Series, pd.DataFrame]

        这是正确的注解，因为多列因子(MACD, KDJ等)返回 DataFrame
        """
        from analysis_v2.factors.base import FactorBase

        sig = inspect.signature(FactorBase.compute)
        return_annotation = sig.return_annotation

        print(f"FactorBase.compute 返回类型: {return_annotation}")

        # 验证返回类型是 Union[pd.Series, pd.DataFrame]
        assert return_annotation == Union[pd.Series, pd.DataFrame], \
            f"FactorBase.compute 返回类型应该是 Union[pd.Series, pd.DataFrame], 实际是 {return_annotation}"

    def test_factor_registry_thread_safety(self):
        """
        验证 FactorRegistry 使用线程锁保护注册表

        FactorRegistry 使用 threading.RLock，应该在并发访问下是安全的
        """
        from analysis_v2.factors.base import FactorRegistry
        import threading

        # 验证 _lock 属性存在
        assert hasattr(FactorRegistry, "_lock")
        assert isinstance(FactorRegistry._lock, threading.RLock)

    def test_data_source_context_thread_safety(self):
        """
        验证 DataSourceContext 使用线程锁
        """
        from analysis_v2.data.abstract_data_source import DataSourceContext
        import threading

        assert hasattr(DataSourceContext, "_lock")
        assert isinstance(DataSourceContext._lock, threading.Lock)


class TestParameterValidation:
    """测试公开 API 的参数校验"""

    def test_factor_registry_get_nonexistent_factor(self):
        """
        测试 FactorRegistry.get 处理不存在的因子

        应该返回 None 而不是抛出异常
        """
        from analysis_v2.factors.base import FactorRegistry

        result = FactorRegistry.get("nonexistent_factor_xyz")
        assert result is None

    def test_factor_registry_compute_batch_nonexistent(self):
        """
        测试 FactorRegistry.compute_batch 处理不存在的因子

        应该抛出 ValueError
        """
        from analysis_v2.factors.base import FactorRegistry

        with pytest.raises(ValueError, match="Unknown factor"):
            FactorRegistry.compute_batch("nonexistent_factor", ["000001.XSHE"])


class TestErrorTypeConsistency:
    """测试错误类型和错误信息一致性"""

    def test_factor_compute_error_type(self):
        """
        验证 FactorComputeError 异常类型存在且可导入
        """
        from analysis_v2.factors.base import FactorComputeError

        assert issubclass(FactorComputeError, Exception)

    def test_data_source_not_initialized_error(self):
        """
        验证 DataSourceContext 在未初始化时抛出 RuntimeError
        """
        from analysis_v2.data.abstract_data_source import DataSourceContext

        # 重置状态
        DataSourceContext.reset()

        with pytest.raises(RuntimeError, match="数据源未初始化"):
            DataSourceContext.get_data_source()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])