"""
表达式因子测试
"""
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
        print("✓ register_expression 测试通过")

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
        print("✓ 表达式计算测试通过")

    def test_price_aliases(self):
        """测试价格别名"""
        FactorRegistry.clear()

        df = create_mock_ohlcv(20)

        factor = ExpressionFactor(name="test", expression="C / O - 1")
        result = factor._evaluate_expression(df)

        assert isinstance(result, pd.Series)
        assert len(result) == 20
        print("✓ 价格别名测试通过")

    def test_mylanguage_funcs(self):
        """测试麦语言函数"""
        FactorRegistry.clear()

        expressions = [
            ("sma_test", "SMA(close, 5)", "SMA函数"),
            ("ref_test", "REF(close, 3)", "REF函数"),
            ("hhv_test", "HHV(high, 10)", "HHV函数"),
            ("llv_test", "LLV(low, 10)", "LLV函数"),
            ("count_test", "COUNT(close > close.shift(1), 5)", "COUNT函数"),
            ("cross_test", "CROSS(SMA(close, 5), SMA(close, 20))", "CROSS函数"),
            ("if_test", "IF(close > open, 1, -1)", "IF函数"),
            ("diff_test", "DIFF(close, 1)", "DIFF函数"),
        ]

        df = create_mock_ohlcv(50)

        for name, expr, desc in expressions:
            try:
                factor = ExpressionFactor(name=name, expression=expr)
                result = factor._evaluate_expression(df)
                assert isinstance(result, (pd.Series, np.ndarray)), f"{name} 应返回 Series"
                print(f"  ✓ {desc} ({name})")
            except Exception as e:
                print(f"  ✗ {desc} ({name}) 失败: {e}")
                raise

        print("✓ 麦语言函数测试通过")

    def test_numpy_funcs(self):
        """测试numpy函数"""
        FactorRegistry.clear()

        df = create_mock_ohlcv(30)

        expressions = [
            ("log_test", "np.log(close / close.shift(1))", "np.log"),
            ("abs_test", "np.abs(close - close.shift(1))", "np.abs"),
            ("sqrt_test", "np.sqrt(close)", "np.sqrt"),
        ]

        for name, expr, desc in expressions:
            factor = ExpressionFactor(name=name, expression=expr)
            result = factor._evaluate_expression(df)
            assert isinstance(result, (pd.Series, np.ndarray)), f"{name} 应返回 Series"
            print(f"  ✓ {desc}")

        print("✓ NumPy函数测试通过")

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
            print(f"  ✓ 复杂表达式 {i+1}: {expr[:50]}...")

        print("✓ 复杂表达式测试通过")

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
        print("✓ 表达式别名测试通过")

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
        print("✓ 表达式类别测试通过")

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
        print("✓ 自定义表达式函数测试通过")


if __name__ == "__main__":
    test = TestExpressionFactor()

    print("\n=== 表达式因子测试 ===\n")

    test.test_register_expression()
    test.test_compute_expression()
    test.test_price_aliases()
    test.test_mylanguage_funcs()
    test.test_numpy_funcs()
    test.test_complex_expression()
    test.test_expression_with_aliases()
    test.test_expression_categories()
    test.test_register_custom_expression_func()

    print("\n=== 所有测试通过 ===\n")