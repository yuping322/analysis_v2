"""
表达式因子测试
"""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from analysis_v2.factors.base import FactorRegistry, ExpressionFactor


def create_mock_ohlcv(n=100):
    """创建模拟OHLCV数据"""
    dates = pd.date_range(end=datetime.now(), periods=n, freq='D')
    np.random.seed(42)

    close = 100 * np.exp(np.cumsum(np.random.randn(n) * 0.02))
    high = close * (1 + np.random.rand(n) * 0.02)
    low = close * (1 - np.random.rand(n) * 0.02)
    open_price = close * (1 + np.random.randn(n) * 0.01)
    volume = np.random.randint(1000000, 10000000, n)

    df = pd.DataFrame({
        'open': open_price,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume
    }, index=dates)

    return df


class TestExpressionFactor:

    def test_register_expression(self):
        """测试注册表达式因子"""
        FactorRegistry.clear()

        FactorRegistry.register_expression(
            name="momentum_20",
            expression="close / close.shift(20) - 1",
            description="20日动量因子"
        )

        factor = FactorRegistry.get("momentum_20")
        assert factor is not None
        assert isinstance(factor, ExpressionFactor)
        assert factor.name == "momentum_20"
        assert factor.expression == "close / close.shift(20) - 1"

    def test_compute_expression(self):
        """测试表达式计算"""
        FactorRegistry.clear()

        FactorRegistry.register_expression(
            name="test_factor",
            expression="close / close.shift(1) - 1",
            description="日收益率"
        )

        df = create_mock_ohlcv(50)
        factor = FactorRegistry.get("test_factor")
        result = factor._evaluate_expression(df)

        assert isinstance(result, pd.Series)
        assert len(result) == 50
        assert not result.empty

        expected = df['close'] / df['close'].shift(1) - 1
        pd.testing.assert_series_equal(result, expected)

    def test_price_aliases(self):
        """测试价格别名"""
        FactorRegistry.clear()

        df = create_mock_ohlcv(20)

        factor = ExpressionFactor(name="test", expression="C / O - 1")
        result = factor._evaluate_expression(df)

        assert isinstance(result, pd.Series)
        assert len(result) == 20

        expected = df['close'] / df['open'] - 1
        pd.testing.assert_series_equal(result, expected)

    def test_mylanguage_funcs(self):
        """测试麦语言函数"""
        FactorRegistry.clear()

        df = create_mock_ohlcv(50)

        # SMA(close, 5) == close.rolling(window=5, min_periods=1).mean()
        factor = ExpressionFactor(name="sma_test", expression="SMA(close, 5)")
        result = factor._evaluate_expression(df)
        expected = df['close'].rolling(window=5, min_periods=1).mean()
        assert isinstance(result, pd.Series)
        pd.testing.assert_series_equal(result, expected)

        # REF(close, 3) == close.shift(3)
        factor = ExpressionFactor(name="ref_test", expression="REF(close, 3)")
        result = factor._evaluate_expression(df)
        expected = df['close'].shift(3)
        assert isinstance(result, pd.Series)
        pd.testing.assert_series_equal(result, expected)

        # HHV(high, 10) == high.rolling(window=10, min_periods=1).max()
        factor = ExpressionFactor(name="hhv_test", expression="HHV(high, 10)")
        result = factor._evaluate_expression(df)
        expected = df['high'].rolling(window=10, min_periods=1).max()
        assert isinstance(result, pd.Series)
        pd.testing.assert_series_equal(result, expected)

        # LLV(low, 10) == low.rolling(window=10, min_periods=1).min()
        factor = ExpressionFactor(name="llv_test", expression="LLV(low, 10)")
        result = factor._evaluate_expression(df)
        expected = df['low'].rolling(window=10, min_periods=1).min()
        assert isinstance(result, pd.Series)
        pd.testing.assert_series_equal(result, expected)

        # COUNT(close > close.shift(1), 5)
        factor = ExpressionFactor(name="count_test", expression="COUNT(close > close.shift(1), 5)")
        result = factor._evaluate_expression(df)
        assert isinstance(result, (pd.Series, np.ndarray))
        assert len(result) == 50

        # CROSS(SMA(close, 5), SMA(close, 20))
        factor = ExpressionFactor(name="cross_test", expression="CROSS(SMA(close, 5), SMA(close, 20))")
        result = factor._evaluate_expression(df)
        assert isinstance(result, (pd.Series, np.ndarray))
        assert len(result) == 50

        # IF(close > open, 1, -1) == np.where(close > open, 1, -1)
        factor = ExpressionFactor(name="if_test", expression="IF(close > open, 1, -1)")
        result = factor._evaluate_expression(df)
        expected = pd.Series(np.where(df['close'] > df['open'], 1, -1), index=df.index)
        assert isinstance(result, pd.Series)
        pd.testing.assert_series_equal(result, expected)

        # DIFF(close, 1)
        factor = ExpressionFactor(name="diff_test", expression="DIFF(close, 1)")
        result = factor._evaluate_expression(df)
        assert isinstance(result, (pd.Series, np.ndarray))
        assert len(result) == 50

    def test_numpy_funcs(self):
        """测试numpy函数"""
        FactorRegistry.clear()

        df = create_mock_ohlcv(30)

        factor = ExpressionFactor(name="log_test", expression="np.log(close / close.shift(1))")
        result = factor._evaluate_expression(df)
        assert isinstance(result, (pd.Series, np.ndarray))
        expected = np.log(df['close'] / df['close'].shift(1))
        pd.testing.assert_series_equal(result, expected)

        factor = ExpressionFactor(name="abs_test", expression="np.abs(close - close.shift(1))")
        result = factor._evaluate_expression(df)
        assert isinstance(result, (pd.Series, np.ndarray))
        expected = np.abs(df['close'] - df['close'].shift(1))
        pd.testing.assert_series_equal(result, expected)

        factor = ExpressionFactor(name="sqrt_test", expression="np.sqrt(close)")
        result = factor._evaluate_expression(df)
        assert isinstance(result, (pd.Series, np.ndarray))
        expected = np.sqrt(df['close'])
        pd.testing.assert_series_equal(result, expected)

    def test_complex_expression(self):
        """测试复杂表达式"""
        FactorRegistry.clear()

        expressions = [
            "close / SMA(close, 20) - 1",
            "RSI(close, 14)",
            "(close - LLV(low, 20)) / (HHV(high, 20) - LLV(low, 20))",
            "IF(CROSS(SMA(close, 5), SMA(close, 20)), 1, 0)",
        ]

        df = create_mock_ohlcv(60)

        for i, expr in enumerate(expressions):
            name = f"complex_{i}"
            FactorRegistry.register_expression(name=name, expression=expr)
            factor = FactorRegistry.get(name)
            result = factor._evaluate_expression(df)
            assert isinstance(result, (pd.Series, np.ndarray))
            assert len(result) == 60

    def test_expression_with_aliases(self):
        """测试带别名的表达式因子注册"""
        FactorRegistry.clear()

        FactorRegistry.register_expression(
            name="return_5d",
            expression="C / REF(C, 5) - 1",
            description="5日收益率",
            aliases=["RET5", "return_5"]
        )

        factor1 = FactorRegistry.get("return_5d")
        factor2 = FactorRegistry.get("RET5")
        factor3 = FactorRegistry.get("return_5")

        assert factor1 is not None
        assert factor2 is not None
        assert factor3 is not None
        assert factor1 is factor2 is factor3

    def test_expression_categories(self):
        """测试表达式因子类别"""
        FactorRegistry.clear()

        FactorRegistry.register_expression(
            name="test_momentum",
            expression="close / close.shift(20) - 1",
            description="动量",
            category="momentum"
        )

        factor = FactorRegistry.get("test_momentum")
        assert factor.category == "momentum"

        categories = FactorRegistry.list_categories()
        assert "momentum" in categories

        momentum_factors = FactorRegistry.list_factors(category="momentum")
        assert "test_momentum" in momentum_factors

    def test_register_custom_expression_func(self):
        """测试注册自定义表达式函数"""
        FactorRegistry.clear()

        def zscore(series):
            return (series - series.mean()) / series.std()

        FactorRegistry.register_expression_func("ZSCORE", zscore)

        df = create_mock_ohlcv(30)
        factor = ExpressionFactor(name="zscore_test", expression="ZSCORE(close)")
        result = factor._evaluate_expression(df)

        assert isinstance(result, (pd.Series, np.ndarray))
        assert len(result) == 30

    def test_expression_rejects_import(self):
        """测试拒绝import语句"""
        FactorRegistry.clear()

        factor = ExpressionFactor(name="import_test", expression="import os")
        with pytest.raises((ValueError, SyntaxError, NameError)):
            factor._evaluate_expression(create_mock_ohlcv(10))

    def test_expression_rejects_private_attr(self):
        """测试拒绝访问私有属性"""
        FactorRegistry.clear()

        factor = ExpressionFactor(name="private_test", expression="close.__dict__")
        with pytest.raises((ValueError, AttributeError)):
            factor._evaluate_expression(create_mock_ohlcv(10))
