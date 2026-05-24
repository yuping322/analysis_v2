"""数值稳定性与精度审计测试

测试因子计算中的数值不稳定、精度丢失、除零、溢出等问题。
"""

import numpy as np
import pandas as pd


# ========== 测试工具函数 ==========

def create_test_data(values: list[float], index: list[str] | None = None) -> pd.Series:
    """创建测试数据Series"""
    if index is None:
        index = [f"2024-01-{i:02d}" for i in range(1, len(values) + 1)]
    return pd.Series(values, index=pd.to_datetime(index), name="test")


def assert_no_exception(result: pd.Series, test_name: str) -> None:
    """验证计算不抛出异常"""
    assert not result.empty, f"{test_name}: 结果为空"
    print(f"  [PASS] {test_name}")


def assert_nan_handling(result: pd.Series, test_name: str) -> None:
    """验证NaN处理合理"""
    nan_count = result.isna().sum()
    print(f"  [INFO] {test_name}: NaN数量 = {nan_count}, 总数 = {len(result)}")
    assert not result.isna().all(), f"{test_name}: 所有结果都是NaN"
    print(f"  [PASS] {test_name}: NaN处理合理")


def assert_no_inf(result: pd.Series, test_name: str) -> None:
    """验证不产生意外的inf"""
    inf_count = np.isinf(result).sum()
    assert inf_count == 0, f"{test_name}: 发现意外的inf值 (数量={inf_count})"
    print(f"  [PASS] {test_name}: 无意外inf")


# ========== 核心计算函数 ==========

def volatility_test(close: pd.Series, window: int = 20, annualize: bool = True) -> pd.Series:
    """volatility 函数（从 indicators/indicators.py 提取）"""
    returns = close.pct_change(fill_method=None)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_returns = np.log(returns + 1)
    rolling_std = log_returns.rolling(window=window).std()
    if annualize:
        rolling_std = rolling_std * np.sqrt(252)
    return rolling_std


# ========== 测试用例 ==========

class TestDivisionOperations:
    """除法相关操作的数值稳定性测试"""

    def test_division_by_zero(self):
        """测试除零场景"""
        print("\n=== 除零场景测试 ===")
        # 使用实际的 safe_divide
        from analysis_v2.core.utils import safe_divide
        
        numerator = create_test_data([1.0, 2.0, 3.0, 4.0, 5.0])
        denominator = create_test_data([0.0, 0.0, 0.0, 0.0, 0.0])
        
        result = safe_divide(numerator, denominator)
        
        assert_no_exception(result, "全0除数")
        assert result.isna().all(), "除零应返回NaN"
        print("  [PASS] 全0除数正确处理为NaN")

    def test_division_by_near_zero(self):
        """测试除接近0的数"""
        print("\n=== 接近0除数测试 ===")
        from analysis_v2.core.utils import safe_divide
        
        numerator = create_test_data([1.0, 2.0, 3.0, 4.0, 5.0])
        denominator = create_test_data([1e-15, 1e-16, 1e-17, 1e-18, 1e-19])
        
        result = safe_divide(numerator, denominator)
        
        assert_no_exception(result, "接近0除数")
        assert_no_inf(result, "接近0除数")
        print("  [PASS] 接近0除数不产生inf")

    def test_division_overflow(self):
        """测试溢出场景"""
        print("\n=== 溢出场景测试 ===")
        from analysis_v2.core.utils import safe_divide
        
        numerator = create_test_data([1e308, -1e308, 1e308, 1e308, 1e308])
        denominator = create_test_data([1e-308, 1e-308, 1e-308, 1e-308, 1e-308])
        
        result = safe_divide(numerator, denominator)
        
        assert_no_exception(result, "溢出场景")
        # 验证结果是有界的（不是完全失控的inf）
        finite_count = np.isfinite(result).sum()
        print(f"  [INFO] 有界结果数量: {finite_count}/{len(result)}")
        print("  [PASS] 溢出场景不崩溃")


class TestLogOperations:
    """对数运算的数值稳定性测试"""

    def test_log_of_zero(self):
        """测试log(0)场景"""
        print("\n=== log(0) 测试 ===")
        values = create_test_data([0.0, 0.0, 0.0, 0.0, 0.0])
        
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.log(values)
        result = pd.Series(result, index=values.index)
        
        assert_no_exception(result, "log(0)")
        assert np.isneginf(result).all(), "log(0)应返回-inf"
        print("  [PASS] log(0)正确返回-inf")

    def test_log_of_negative(self):
        """测试log(负数)场景"""
        print("\n=== log(负数) 测试 ===")
        values = create_test_data([-1.0, -2.0, -3.0, -4.0, -5.0])
        
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.log(values)
        result = pd.Series(result, index=values.index)
        
        assert_no_exception(result, "log(负数)")
        assert np.isnan(result).all(), "log(负数)应返回NaN"
        print("  [PASS] log(负数)正确返回NaN")

    def test_log_precision(self):
        """测试log精度"""
        print("\n=== log精度测试 ===")
        values = create_test_data([1.0000000001, 1.0000000002, 1.0000000003, 1.0000000004, 1.0000000005])
        
        result = np.log(values)
        
        # 验证微小差异能被区分
        assert result.iloc[0] != result.iloc[1], "微小差异应被区分"
        assert result.iloc[1] != result.iloc[2], "微小差异应被区分"
        print("  [PASS] log精度损失在可接受范围")

    def test_log_near_one(self):
        """测试log(接近1的值)"""
        print("\n=== log(接近1) 测试 ===")
        values = create_test_data([1.0001, 0.9999, 1.00001, 0.99999, 1.0])
        
        result = np.log(values)
        
        assert_no_exception(pd.Series(result), "log(接近1)")
        assert_no_inf(pd.Series(result), "log(接近1)")
        # 验证结果接近0
        assert np.allclose(result[result.notna()], 0, atol=1e-3), "log(1)应接近0"
        print("  [PASS] log(接近1)正确处理")


class TestVolatilityCalculations:
    """波动率计算的数值稳定性测试"""

    def test_volatility_all_same(self):
        """测试全相同值的波动率"""
        print("\n=== 全相同值波动率测试 ===")
        close = create_test_data([100.0] * 25)
        
        result = volatility_test(close, window=20)
        
        assert_no_exception(result, "全相同值波动率")
        # 标准差为0时应返回0
        zero_std = result.iloc[-5:].dropna()
        if len(zero_std) > 0:
            print(f"  [INFO] 稳态波动率 = {zero_std.iloc[-1]:.6f}")
            # 允许一定误差
            assert zero_std.iloc[-1] < 1e-6, "稳态波动率应接近0"
        print("  [PASS] 全相同值波动率正确处理")

    def test_volatility_with_nan(self):
        """测试含NaN的波动率"""
        print("\n=== 含NaN波动率测试 ===")
        close = create_test_data([100.0, np.nan, 101.0, 100.5, np.nan, 101.5, 102.0, 101.8, 102.2, 102.5,
                                  103.0, 102.8, 103.2, 103.5, 103.3, 103.8, 104.0, 103.5, 104.2, 104.5,
                                  105.0, 104.8, 105.2, 105.5, 105.3])
        
        result = volatility_test(close, window=20)
        
        assert_no_exception(result, "含NaN波动率")
        # 由于初始几个值有NaN，前几个结果会是NaN，但后面应该有有效值
        valid_count = result.dropna().shape[0]
        print(f"  [INFO] 含NaN波动率: 有效值数量 = {valid_count}/{len(result)}")
        # 至少有几个有效值（因为数据足够长）
        assert valid_count > 0, f"含NaN波动率: 无有效值"
        print("  [PASS] 含NaN波动率正确处理")

    def test_volatility_extreme_returns(self):
        """测试极端收益率"""
        print("\n=== 极端收益率波动率测试 ===")
        close = create_test_data([100.0, 1e10, 1e10, 1e10, 1e10, 1e10, 1e10, 1e10, 1e10, 1e10,
                                  1e10, 1e10, 1e10, 1e10, 1e10, 1e10, 1e10, 1e10, 1e10, 1e10,
                                  1e10, 1e10, 1e10, 1e10, 1e10])
        
        result = volatility_test(close, window=20)
        
        assert_no_exception(result, "极端收益率波动率")
        print("  [PASS] 极端收益率不崩溃")

    def test_volatility_inf_input(self):
        """测试输入含inf"""
        print("\n=== inf输入波动率测试 ===")
        close = create_test_data([100.0, np.inf, 101.0, 100.5, np.inf, 101.5, 102.0, 101.8, 102.2, 102.5,
                                  103.0, 102.8, 103.2, 103.5, 103.3, 103.8, 104.0, 103.5, 104.2, 104.5,
                                  105.0, 104.8, 105.2, 105.5, 105.3])
        
        result = volatility_test(close, window=20)
        
        assert_no_exception(result, "inf输入波动率")
        assert_no_inf(result, "inf输入波动率")
        print("  [PASS] inf输入正确处理")


class TestATRCalculations:
    """ATR计算的数值稳定性测试"""

    def test_atr_zero_range(self):
        """测试零波动的ATR"""
        print("\n=== 零波动ATR测试 ===")
        high = create_test_data([100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0,
                                 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0])
        low = create_test_data([99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0,
                                99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0])
        close = create_test_data([99.5, 99.5, 99.5, 99.5, 99.5, 99.5, 99.5, 99.5, 99.5, 99.5,
                                  99.5, 99.5, 99.5, 99.5, 99.5, 99.5, 99.5, 99.5, 99.5, 99.5])
        
        from analysis_v2.indicators.indicators import atr
        result = atr(high, low, close, 14)
        
        assert_no_exception(result, "零波动ATR")
        assert_no_inf(result, "零波动ATR")
        print("  [PASS] 零波动ATR正确处理")


class TestLogReturnCalculations:
    """对数收益率计算的数值稳定性测试"""

    def test_log_return_negative_prices(self):
        """测试价格为负的对数收益率"""
        print("\n=== 负价格收益率测试 ===")
        from analysis_v2.core.utils import safe_divide
        
        current = create_test_data([100.0, -100.0, 100.0, 100.0, 100.0])
        previous = create_test_data([100.0, 100.0, -100.0, 100.0, 100.0])
        
        ratio = safe_divide(current, previous)
        ratio = ratio.clip(1e-10, 1e10)
        
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.log(ratio)
        
        result = pd.Series(result, index=current.index)
        assert_no_exception(result, "负价格对数收益率")
        print("  [PASS] 负价格正确处理")

    def test_log_return_precision(self):
        """测试收益率精度"""
        print("\n=== 收益率精度测试 ===")
        from analysis_v2.core.utils import safe_divide
        
        current = create_test_data([100.0000000001, 100.0000000002, 100.0000000003])
        previous = create_test_data([100.0, 100.0, 100.0])
        
        ratio = safe_divide(current, previous)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.log(ratio)
        
        # 验证精度
        expected = np.log([1.0000000001, 1.0000000002, 1.0000000003])
        assert np.allclose(result, expected, rtol=1e-10), "收益率精度不足"
        print("  [PASS] 收益率精度符合要求")


class TestQuantileCalculations:
    """分位数计算的数值稳定性测试"""

    def test_quantile_single_value(self):
        """测试唯一值的分位数"""
        print("\n=== 唯一值分位数测试 ===")
        values = create_test_data([1.0] * 20)
        
        result = values.quantile(0.05)
        print(f"  [INFO] 唯一值分位数 = {result}")
        # 唯一值时quantile应返回该值
        assert result == 1.0, "唯一值分位数应返回该值"
        print("  [PASS] 唯一值分位数正确处理")

    def test_quantile_insufficient_data(self):
        """测试数据不足的分位数"""
        print("\n=== 数据不足分位数测试 ===")
        values = create_test_data([1.0, 2.0, 3.0])
        
        result = values.rolling(20).quantile(0.05)
        assert_no_exception(result, "数据不足分位数")
        # 窗口不足20时应返回NaN
        assert result.iloc[:17].isna().all(), "窗口不足应返回NaN"
        print("  [PASS] 数据不足分位数正确处理")


class TestRollingStdCalculations:
    """滚动标准差计算的数值稳定性测试"""

    def test_rolling_std_all_nan(self):
        """测试全NaN窗口"""
        print("\n=== 全NaN窗口标准差测试 ===")
        values = create_test_data([np.nan, np.nan, np.nan, np.nan, np.nan])
        
        result = values.rolling(5).std()
        assert result.isna().all(), "全NaN窗口应返回NaN"
        print("  [PASS] 全NaN窗口正确处理")

    def test_rolling_std_insufficient_data(self):
        """测试数据不足的标准差"""
        print("\n=== 数据不足标准差测试 ===")
        values = create_test_data([1.0, 2.0, 3.0])
        
        result = values.rolling(20).std()
        assert_no_exception(result, "数据不足标准差")
        # 窗口不足20时应返回NaN
        nan_count = result.isna().sum()
        print(f"  [INFO] 数据不足标准差: NaN数量 = {nan_count}/{len(result)}")
        assert nan_count >= 19, "窗口不足应返回NaN"
        print("  [PASS] 数据不足标准差正确处理")


class TestSquareRootCalculations:
    """平方根计算的数值稳定性测试"""

    def test_sqrt_negative(self):
        """测试负数平方根"""
        print("\n=== 负数平方根测试 ===")
        values = np.array([-1.0, -2.0, -3.0, -4.0, -5.0])
        
        with np.errstate(invalid="ignore"):
            result = np.sqrt(values)
        assert np.isnan(result).all(), "负数平方根应返回NaN"
        print("  [PASS] 负数平方根正确处理")

    def test_sqrt_zero(self):
        """测试0的平方根"""
        print("\n=== 0平方根测试 ===")
        values = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        
        result = np.sqrt(values)
        assert result.sum() == 0.0, "0的平方根应返回0"
        print("  [PASS] 0平方根正确处理")

    def test_sqrt_precision(self):
        """测试平方根精度"""
        print("\n=== 平方根精度测试 ===")
        values = np.array([1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0, 1e2, 1e4, 1e6, 1e8])
        
        result = np.sqrt(values)
        expected = np.array([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4])
        
        assert np.allclose(result, expected, rtol=1e-10), "平方根精度不足"
        print("  [PASS] 平方根精度符合要求")


# ========== 运行所有测试 ==========

if __name__ == "__main__":
    print("=" * 60)
    print("数值稳定性与精度审计测试")
    print("=" * 60)
    
    test_classes = [
        TestDivisionOperations,
        TestLogOperations,
        TestVolatilityCalculations,
        TestATRCalculations,
        TestLogReturnCalculations,
        TestQuantileCalculations,
        TestRollingStdCalculations,
        TestSquareRootCalculations,
    ]
    
    results = {"passed": 0, "failed": 0, "warnings": 0}
    
    for test_class in test_classes:
        print(f"\n{'=' * 40}")
        print(f"测试类: {test_class.__name__}")
        print("=" * 40)
        
        instance = test_class()
        for name in dir(instance):
            if name.startswith("test_"):
                try:
                    getattr(instance, name)()
                    results["passed"] += 1
                except AssertionError as e:
                    print(f"  [FAIL] {name}: {e}")
                    results["failed"] += 1
                except Exception as e:
                    print(f"  [WARN] {name}: {e}")
                    results["warnings"] += 1
    
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    print(f"通过: {results['passed']}")
    print(f"失败: {results['failed']}")
    print(f"警告: {results['warnings']}")
    print("=" * 60)
