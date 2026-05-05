"""
API Contract Audit Tests - 契约测试
验证 API 契约一致性、线程安全、类型注解准确性

运行: pytest tests/test_api_contract_audit_20260501_1808.py -v
"""

from __future__ import annotations

import inspect
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import get_type_hints, get_origin, get_args

import pandas as pd
import pytest


class TestAbstractDataSourceContract:
    """测试 AbstractDataSource 实现类的方法签名与抽象接口一致"""

    def test_all_data_adapters_implement_get_stock_daily_signature(self):
        """验证所有数据适配器的 get_stock_daily 签名与抽象接口一致"""
        from data.abstract_data_source import AbstractDataSource
        from data import (
            akshare_adapter,
            baostock_adapter,
            eastmoney_adapter,
            efinance_adapter,
            joinquant_adapter,
            lixinger_adapter,
            mock_adapter,
            ricequant_adapter,
            tushare_adapter,
        )

        adapters = [
            ("akshare", akshare_adapter.AkshareAdapter),
            ("baostock", baostock_adapter.BaostockAdapter),
            ("eastmoney", eastmoney_adapter.EastmoneyAdapter),
            ("efinance", efinance_adapter.EfinanceAdapter),
            ("joinquant", joinquant_adapter.JoinquantAdapter),
            ("lixinger", lixinger_adapter.LixingerAdapter),
            ("mock", mock_adapter.MockAdapter),
            ("ricequant", ricequant_adapter.RicequantAdapter),
            ("tushare", tushare_adapter.TushareAdapter),
        ]

        mismatches = []
        for name, cls in adapters:
            try:
                impl_sig = inspect.signature(cls.get_stock_daily)
                symbol_param = impl_sig.parameters.get("symbol")
                if symbol_param:
                    ann = str(symbol_param.annotation)
                    supports_list = (
                        "List[str]" in ann or
                        "list[str]" in ann or
                        "Union[str, List[str]]" in ann or
                        "str | list" in ann
                    )
                    if not supports_list:
                        mismatches.append(
                            f"{name}: symbol annotation={ann} (缺少 List[str] 支持)"
                        )
            except Exception as e:
                mismatches.append(f"{name}: {e}")

        assert not mismatches, f"签名不一致:\n" + "\n".join(mismatches)

    def test_joinquant_adapter_get_stock_daily_supports_list_input(self):
        """验证 joinquant_adapter.get_stock_daily 运行时支持 List[str] 输入"""
        from data.joinquant_adapter import JoinquantAdapter
        from unittest.mock import MagicMock, patch

        adapter = JoinquantAdapter()

        with patch.object(adapter, '_require_available'):
            with patch.object(adapter, '_to_jq_symbols', return_value=['000001.XSHE']):
                with patch.object(adapter, '_get_security_info', return_value={'code': '000001.XSHE'}):
                    with patch.object(adapter, '_get_trading_dates', return_value=['2024-01-01']):
                        with patch.object(adapter, '_get_kline', return_value=pd.DataFrame({
                            'open': [10.0],
                            'high': [11.0],
                            'low': [9.5],
                            'close': [10.5],
                            'volume': [1000000],
                            'amount': [10000000.0],
                            'turnover_rate': [0.01],
                            'date': pd.to_datetime(['2024-01-01']),
                        })):
                            result = adapter.get_stock_daily(
                                symbol=['000001.XSHE', '000002.XSHE'],
                                count=1
                            )
                            assert isinstance(result, dict), f"预期 dict，实际 {type(result)}"


class TestFactorRegistryThreadSafety:
    """测试 FactorRegistry 的线程安全性"""

    def test_factor_registry_get_is_thread_safe_for_read_after_write(self):
        """验证 FactorRegistry.get() 在并发注册时的读一致性"""
        from factors.base import FactorRegistry, FactorBase

        original_factors = FactorRegistry._factors.copy()
        original_aliases = FactorRegistry._aliases.copy()

        class DummyFactor(FactorBase):
            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0])

        errors = []

        def register_factor(i):
            try:
                name = f"thread_test_factor_{i % 20}"
                FactorRegistry._factors[name] = DummyFactor()
                FactorRegistry._factors[name].name = name
                FactorRegistry._factors[name].aliases = []

                factor = FactorRegistry.get(name)
                if factor is None:
                    errors.append(f"Thread {i}: 注册 {name} 后读取返回 None")
                elif factor.name != name:
                    errors.append(f"Thread {i}: 注册 {name} 后读取到 {factor.name}")
            except Exception as e:
                errors.append(f"Thread {i}: {e}")

        try:
            threads = []
            for i in range(100):
                t = threading.Thread(target=register_factor, args=(i,))
                threads.append(t)
                t.start()

            for t in threads:
                t.join()

            assert not errors, f"线程安全违规:\n" + "\n".join(errors[:10])
        finally:
            FactorRegistry._factors.clear()
            FactorRegistry._factors.update(original_factors)
            FactorRegistry._aliases.clear()
            FactorRegistry._aliases.update(original_aliases)

    def test_factor_registry_concurrent_register_same_name(self):
        """验证多个线程同时注册同名因子时的行为"""
        from factors.base import FactorRegistry, FactorBase

        original_factors = FactorRegistry._factors.copy()
        original_aliases = FactorRegistry._aliases.copy()

        class DummyFactor(FactorBase):
            def compute(self, symbol, end_date=None, **kwargs):
                return pd.Series([1.0])

        def register_same_name():
            try:
                FactorRegistry.register("concurrent_factor", DummyFactor)
            except Exception:
                pass

        try:
            threads = [threading.Thread(target=register_same_name) for _ in range(10)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            factor = FactorRegistry.get("concurrent_factor")
            assert factor is not None, "并发注册后因子丢失"
        finally:
            FactorRegistry._factors.clear()
            FactorRegistry._factors.update(original_factors)
            FactorRegistry._aliases.clear()
            FactorRegistry._aliases.update(original_aliases)


class TestAutoDataSourceHasData:
    """测试 AutoDataSource.has_data() API 契约"""

    def test_has_data_returns_false_when_core_source_fails(self):
        """验证 has_data() 在核心数据源失败时返回 False"""
        from daily_job.data_loader import DataLoader

        loader = DataLoader()
        loader._failed_sources = ["stock_daily", "valuation"]

        assert loader.has_data() is False

        loader._failed_sources = []

    def test_has_data_returns_true_when_no_failure(self):
        """验证 has_data() 在无失败时返回 True"""
        from daily_job.data_loader import DataLoader

        loader = DataLoader()
        loader._failed_sources = []

        assert loader.has_data() is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
