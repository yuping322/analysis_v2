"""
数值稳定性与精度审计 - 因子计算
测试除零、溢出、精度丢失、NaN传播等场景
"""
import numpy as np
import pandas as pd
from analysis_v2.core.utils import safe_divide
from analysis_v2.indicators.indicators import atr, volatility, rsi


def test_safe_divide():
    """测试 safe_divide 的数值稳定性"""
    print("=" * 60)
    print("测试 1: safe_divide 函数")
    print("=" * 60)
    
    # 场景1: 除零
    result = safe_divide(pd.Series([1.0, 2.0, 3.0]), pd.Series([1.0, 0.0, 1.0]))
    print(f"除零场景: {result.tolist()}")
    
    # 场景2: 接近零
    result = safe_divide(pd.Series([1.0]), pd.Series([1e-15]))
    print(f"接近零 (1e-15): {result.tolist()}")
    
    # 场景3: 全零
    result = safe_divide(pd.Series([1.0, 2.0]), pd.Series([0.0, 0.0]))
    print(f"全零分母: {result.tolist()}")
    
    print("✓ safe_divide 测试通过\n")


def test_volatility_calculation():
    """测试波动率相关计算的数值稳定性"""
    print("=" * 60)
    print("测试 2: 波动率计算")
    print("=" * 60)
    
    n = 100
    results = {}
    
    # 场景1: 正常数据
    np.random.seed(42)
    normal_data = pd.Series(np.random.randn(n) * 0.02 + 0.001)
    vol_normal = volatility(normal_data, 20)
    results["normal"] = vol_normal.iloc[-1] if not vol_normal.empty else np.nan
    print(f"正常数据波动率: {results['normal']:.6f}")
    
    # 场景2: 全相同值（标准差为0）
    same_data = pd.Series([1.0] * n)
    vol_same = volatility(same_data, 20)
    results["same_value"] = vol_same.iloc[-1]
    print(f"全相同值波动率: {results['same_value']}")
    
    # 场景3: 极端值
    extreme_data = pd.Series([1e308, -1e308, 1e308, -1e308] + [1.0] * (n-4))
    vol_extreme = volatility(extreme_data, 20)
    results["extreme"] = vol_extreme.iloc[-1]
    print(f"极端值波动率: {results['extreme']}")
    
    # 场景4: 含NaN数据
    nan_data = pd.Series([1.0, np.nan, 1.0, 1.0] + [1.0] * (n-4))
    vol_nan = volatility(nan_data, 20)
    results["has_nan"] = not vol_nan.isna().all()
    print(f"含NaN数据: 有有效结果 = {results['has_nan']}")
    
    print("✓ 波动率测试完成\n")
    return results


def test_log_returns():
    """测试对数收益率计算的数值稳定性"""
    print("=" * 60)
    print("测试 3: 对数收益率计算")
    print("=" * 60)
    
    # 场景1: 正常价格变化
    close = pd.Series([100, 101, 99, 102, 100])
    returns = np.log(close / close.shift(1)).dropna()
    print(f"正常收益率: {returns.tolist()}")
    
    # 场景2: 零价格（无法计算）
    close_zero = pd.Series([100, 0, 99])
    with np.errstate(divide='ignore', invalid='ignore'):
        returns_zero = np.log(close_zero / close_zero.shift(1))
    print(f"含零价格收益率: {returns_zero.tolist()}")
    
    # 场景3: 极端价格变化 (1e308)
    close_extreme = pd.Series([1.0, 1e308])
    with np.errstate(divide='ignore', invalid='ignore'):
        returns_extreme = np.log(close_extreme / close_extreme.shift(1))
    print(f"极端价格变化: {returns_extreme.tolist()}")
    
    # 场景4: 精度损失测试
    close1 = pd.Series([1.0000000001, 1.0000000002])
    close2 = pd.Series([1.0000000010, 1.0000000011])
    returns1 = np.log(close1 / close1.shift(1)).iloc[-1]
    returns2 = np.log(close2 / close2.shift(1)).iloc[-1]
    rel_diff = abs(returns1 - returns2) / abs(returns2) if returns2 != 0 else np.nan
    print(f"精度差异测试 (相对差): {rel_diff:.2e}")
    
    print("✓ 对数收益率测试完成\n")


def test_rolling_std():
    """测试滚动标准差计算的数值稳定性"""
    print("=" * 60)
    print("测试 4: 滚动标准差计算")
    print("=" * 60)
    
    # 场景1: 全相同值
    same_data = pd.Series([5.0] * 100)
    rolling_std = same_data.rolling(window=20).std()
    result = rolling_std.iloc[-1]
    print(f"全相同值标准差: {result}")
    
    # 场景2: 接近零的方差
    small_data = pd.Series([1.0, 1.0 + 1e-15, 1.0 - 1e-15] * 33)
    rolling_std = small_data.rolling(window=20).std()
    result = rolling_std.iloc[-1]
    print(f"微小差异标准差: {result}")
    
    print("✓ 滚动标准差测试完成\n")


def test_atr_calculation():
    """测试 ATR 计算的数值稳定性"""
    print("=" * 60)
    print("测试 5: ATR (Average True Range) 计算")
    print("=" * 60)
    
    # 场景1: 正常数据
    high = pd.Series([100, 102, 104, 103, 105])
    low = pd.Series([98, 99, 100, 101, 103])
    close = pd.Series([99, 101, 102, 102, 104])
    atr_result = atr(high, low, close, 14)
    print(f"正常ATR: {atr_result.tolist()}")
    
    # 场景2: high == low（无波动）
    high_eq = pd.Series([100.0] * 10)
    low_eq = pd.Series([100.0] * 10)
    close_eq = pd.Series([100.0] * 10)
    atr_eq = atr(high_eq, low_eq, close_eq, 14)
    print(f"high==low ATR: {atr_eq.tolist()}")
    
    # 场景3: 极端价格
    high_ext = pd.Series([1e308] * 5)
    low_ext = pd.Series([1.0] * 5)
    close_ext = pd.Series([1e308] * 5)
    with np.errstate(over='ignore'):
        atr_ext = atr(high_ext, low_ext, close_ext, 14)
    print(f"极端价格ATR: {atr_ext.tolist()}")
    
    print("✓ ATR 测试完成\n")


def test_rsi_calculation():
    """测试 RSI 计算的数值稳定性"""
    print("=" * 60)
    print("测试 6: RSI (相对强弱指标) 计算")
    print("=" * 60)
    
    # 场景1: 正常数据
    close = pd.Series([100, 102, 101, 103, 102, 104, 103, 105])
    rsi_result = rsi(close, 14)
    print(f"正常RSI: {rsi_result.tolist()}")
    
    # 场景2: 全上升（无下跌）
    up_data = pd.Series([100, 101, 102, 103, 104, 105, 106, 107])
    rsi_up = rsi(up_data, 14)
    print(f"全上升RSI: {rsi_up.tolist()}")
    
    # 场景3: 全下降（无上升）
    down_data = pd.Series([107, 106, 105, 104, 103, 102, 101, 100])
    rsi_down = rsi(down_data, 14)
    print(f"全下降RSI: {rsi_down.tolist()}")
    
    # 场景4: 全部相同
    flat_data = pd.Series([100.0] * 20)
    rsi_flat = rsi(flat_data, 14)
    print(f"全相同RSI: {rsi_flat.tolist()}")
    
    print("✓ RSI 测试完成\n")


def test_matrix_inversion():
    """测试矩阵求逆的数值稳定性"""
    print("=" * 60)
    print("测试 7: 矩阵运算稳定性")
    print("=" * 60)
    
    # 场景1: 病态矩阵（条件数很大）
    epsilon = 1e-10
    ill_cond = np.array([
        [1.0, 1.0],
        [1.0, 1.0 + epsilon]
    ])
    
    try:
        cond = np.linalg.cond(ill_cond)
        print(f"病态矩阵条件数: {cond:.2e}")
        inv = np.linalg.inv(ill_cond)
        identity = ill_cond @ inv
        print(f"A @ A^-1 = I 验证: {np.allclose(identity, np.eye(2))}")
    except np.linalg.LinAlgError as e:
        print(f"病态矩阵求逆失败: {e}")
    
    # 场景2: 接近奇异的矩阵
    near_singular = np.array([
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 6.0],
        [1.0, 1.0, 1.0]
    ])
    
    try:
        cond_ns = np.linalg.cond(near_singular)
        print(f"接近奇异矩阵条件数: {cond_ns:.2e}")
        inv_ns = np.linalg.inv(near_singular)
        print("接近奇异矩阵求逆成功")
    except np.linalg.LinAlgError as e:
        print(f"接近奇异矩阵求逆失败: {e}")
    
    print("✓ 矩阵运算测试完成\n")


def test_covariance_estimation():
    """测试协方差估计的数值稳定性"""
    print("=" * 60)
    print("测试 8: 协方差估计")
    print("=" * 60)
    
    # 场景1: 单点数据
    single_point = np.array([[1.0, 2.0]])
    try:
        cov = np.cov(single_point, rowvar=False)
        print(f"单点协方差: {cov}")
    except Exception as e:
        print(f"单点协方差失败: {e}")
    
    # 场景2: 常数数据
    constant = np.array([[1.0, 2.0, 3.0]] * 5)
    cov_const = np.cov(constant, rowvar=False)
    print(f"常数数据协方差: {cov_const.tolist()}")
    
    # 场景3: NaN数据
    nan_data = np.array([
        [1.0, np.nan, 3.0],
        [1.0, 2.0, 3.0],
        [1.0, 2.0, 3.0]
    ])
    cov_nan = np.cov(nan_data, rowvar=False)
    print(f"NaN数据协方差: {cov_nan}")
    
    print("✓ 协方差估计测试完成\n")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("数值稳定性与精度审计")
    print("=" * 60 + "\n")
    
    test_safe_divide()
    test_volatility_calculation()
    test_log_returns()
    test_rolling_std()
    test_atr_calculation()
    test_rsi_calculation()
    test_matrix_inversion()
    test_covariance_estimation()
    
    print("\n" + "=" * 60)
    print("审计完成")
    print("=" * 60)
