"""
Signals 模块基础测试
"""

import pytest
import pandas as pd
import numpy as np


def test_import_signals():
    """测试 signals 模块是否可正常导入"""
    from alt_data_pipeline.signals import base
    from alt_data_pipeline.signals import cross
    from alt_data_pipeline.signals import extreme
    from alt_data_pipeline.signals import regime
    from alt_data_pipeline.signals import breakthrough
    from alt_data_pipeline.signals import divergence
    from alt_data_pipeline.signals import patterns
    from alt_data_pipeline.signals import rsrs
    from alt_data_pipeline.signals import sentiment
    
    assert base is not None
    assert cross is not None
    assert extreme is not None
    assert regime is not None
    assert breakthrough is not None
    assert divergence is not None
    assert patterns is not None
    assert rsrs is not None
    assert sentiment is not None


def test_base_signal():
    """测试基础信号类"""
    from alt_data_pipeline.signals.base import SignalBase as BaseSignal
    
    # 测试基类实例化 - 需要实现抽象方法 detect
    class TestSignal(BaseSignal):
        def detect(self, symbol, end_date=None):
            dates = pd.date_range("2024-01-01", periods=3)
            return pd.DataFrame({
                "signal": [1, 0, 1],
                "symbol": symbol,
                "date": dates
            })
    
    # 测试抽象方法强制
    try:
        signal = BaseSignal()
        assert False, "Should not be able to instantiate abstract class"
    except TypeError:
        pass  # Expected
    
    signal = TestSignal()
    assert signal is not None


def test_cross_signals():
    """测试金叉死叉信号"""
    from alt_data_pipeline.signals.cross import MACrossSignal as GoldenCross
    
    # 测试类可以正常实例化
    signal = GoldenCross(fast=5, slow=20)
    assert signal is not None
    assert signal.fast == 5
    assert signal.slow == 20


def test_extreme_signals():
    """测试极值信号"""
    from alt_data_pipeline.signals.extreme import BIASExtremeSignal as OverboughtSignal
    
    # 测试类可以正常实例化
    signal = OverboughtSignal()
    assert signal is not None


def test_regime_signals():
    """测试 regime 信号"""
    from alt_data_pipeline.signals.regime import RegimeTrendSignal as TrendRegime
    
    # 测试类可以正常实例化
    signal = TrendRegime()
    assert signal is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
