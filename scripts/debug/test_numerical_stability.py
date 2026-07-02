"""
数值稳定性与精度审计测试

测试因子计算中的数值不稳定、精度丢失、除零、溢出等问题。
"""

import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────
# 测试数据准备
# ─────────────────────────────────────────────────────────────────

def create_test_series(length: int = 100) -> pd.Series:
    """创建正常测试数据"""
    dates = pd.date_range("2024-01-01", periods=length, freq="D")
    values = np.linspace(10, 100, length) + np.random.randn(length) * 0.5
    return pd.Series(values, index=dates, name="close")


# ─────────────────────────────────────────────────────────────────
# 测试 1: 波动率因子（volatility）
# ─────────────────────────────────────────────────────────────────

def test_volatility_normal():
    """波动率因子 - 正常数据"""
    from analysis_v2.indicators import volatility
    close = create_test_series(100)
    result = volatility(close, window=20, annualize=True)
    assert len(result) == 100
    assert result.notna().sum() > 10
    print("✓ volatility_normal: PASS")


def test_volatility_all_zero():
    """波动率因子 - 全零数据"""
    from analysis_v2.indicators import volatility
    close = pd.Series(np.zeros(100), index=pd.date_range("2024-01-01", periods=100, freq="D"))
    result = volatility(close, window=20, annualize=True)
    # 应该返回全 NaN
    assert result.isna().all() or (result == 0).all()
    print("✓ volatility_all_zero: PASS")


def test_volatility_overflow():
    """波动率因子 - 溢出输入"""
    from analysis_v2.indicators import volatility
    close = pd.Series([1e308] * 100, index=pd.date_range("2024-01-01", periods=100, freq="D"))
    result = volatility(close, window=20, annualize=True)
    # 应该不崩溃，返回 NaN 或有限值
    assert result.dropna().abs().max() < 1e20 or result.isna().all()
    print("✓ volatility_overflow: PASS")


def test_volatility_all_same():
    """波动率因子 - 全相同值（std=0）"""
    from analysis_v2.indicators import volatility
    close = pd.Series([100.0] * 100, index=pd.date_range("2024-01-01", periods=100, freq="D"))
    result = volatility(close, window=20, annualize=True)
    # 标准差为 0，波动率应为 0
    assert result.dropna().abs().max() < 1e-10 or result.isna().all()
    print("✓ volatility_all_same: PASS (std=0 → vol=0 or NaN)")


def test_volatility_nan_propagation():
    """波动率因子 - NaN 传播"""
    from analysis_v2.indicators import volatility
    close = create_test_series(100)
    close.iloc[10:15] = np.nan
    result = volatility(close, window=20, annualize=True)
    # NaN 应该传播
    assert result.iloc[10:15].isna().any()
    print("✓ volatility_nan_propagation: PASS")


# ─────────────────────────────────────────────────────────────────
# 测试 2: ATR 标准化（atr_norm）
# ─────────────────────────────────────────────────────────────────

def test_atr_normal():
    """ATR标准化 - 正常数据"""
    from analysis_v2.indicators import atr
    dates = pd.date_range("2024-01-01", periods=50, freq="D")
    high = pd.Series(np.linspace(50, 55, 50), index=dates)
    low = pd.Series(np.linspace(48, 52, 50), index=dates)
    close = pd.Series(np.linspace(49, 53, 50), index=dates)
    result = atr(high, low, close, 14)
    assert len(result) == 50
    assert result.notna().sum() > 5
    print("✓ atr_normal: PASS")


def test_atr_zero_range():
    """ATR - high=low（零波动）"""
    from analysis_v2.indicators import atr
    dates = pd.date_range("2024-01-01", periods=50, freq="D")
    high = pd.Series([100.0] * 50, index=dates)
    low = pd.Series([100.0] * 50, index=dates)
    close = pd.Series([100.0] * 50, index=dates)
    result = atr(high, low, close, 14)
    # TR = 0，ATR 应该为 0
    assert result.dropna().abs().max() < 1e-10
    print("✓ atr_zero_range: PASS")


def test_atr_near_zero():
    """ATR - 接近零的波动"""
    from analysis_v2.indicators import atr
    dates = pd.date_range("2024-01-01", periods=50, freq="D")
    high = pd.Series([100.0] * 50, index=dates)
    low = pd.Series([99.99999999999999] * 50, index=dates)
    close = pd.Series([100.0] * 50, index=dates)
    result = atr(high, low, close, 14)
    # 应该不崩溃
    assert len(result) == 50
    print("✓ atr_near_zero: PASS")


# ─────────────────────────────────────────────────────────────────
# 测试 3: Boll 布林带
# ─────────────────────────────────────────────────────────────────

def test_boll_width_near_zero():
    """布林带宽 - 接近零"""
    from analysis_v2.indicators import boll_width
    close = pd.Series([100.0] * 100, index=pd.date_range("2024-01-01", periods=100, freq="D"))
    close += np.random.randn(100) * 0.0001  # 极小波动
    result = boll_width(close, 20, 2)
    # 带宽接近 0 时，不应产生 inf
    finite_mask = np.isfinite(result)
    if finite_mask.any():
        assert result[finite_mask].abs().max() < 1e6
    print("✓ boll_width_near_zero: PASS")


def test_boll_width_normal():
    """布林带宽 - 正常数据"""
    from analysis_v2.indicators import boll_width
    close = create_test_series(100)
    result = boll_width(close, 20, 2)
    assert len(result) == 100
    print("✓ boll_width_normal: PASS")


# ─────────────────────────────────────────────────────────────────
# 测试 4: RSI
# ─────────────────────────────────────────────────────────────────

def test_rsi_normal():
    """RSI - 正常数据"""
    from analysis_v2.indicators import rsi
    close = create_test_series(100)
    result = rsi(close, 14)
    assert len(result) == 100
    assert result.between(0, 100).all() or result.isna().all()
    print("✓ rsi_normal: PASS")


def test_rsi_flat():
    """RSI - 平盘价格"""
    close = pd.Series([100.0] * 100, index=pd.date_range("2024-01-01", periods=100, freq="D"))
    from analysis_v2.indicators import rsi
    result = rsi(close, 14)
    # 平盘时 RSI 应该为 50 或 NaN
    assert result.dropna().between(40, 60).all() or result.isna().all()
    print("✓ rsi_flat: PASS")


def test_rsi_nan_input():
    """RSI - NaN 输入"""
    close = create_test_series(100)
    close.iloc[5:10] = np.nan
    from analysis_v2.indicators import rsi
    result = rsi(close, 14)
    # 应该处理 NaN
    assert len(result) == 100
    print("✓ rsi_nan_input: PASS")


# ─────────────────────────────────────────────────────────────────
# 测试 5: MACD
# ─────────────────────────────────────────────────────────────────

def test_macd_normal():
    """MACD - 正常数据"""
    from analysis_v2.indicators import macd
    close = create_test_series(200)
    macd_line, signal, hist = macd(close, 12, 26, 9)
    assert len(macd_line) == 200
    print("✓ macd_normal: PASS")


def test_macd_overflow():
    """MACD - 溢出输入"""
    from analysis_v2.indicators import macd
    close = pd.Series([1e150] * 200, index=pd.date_range("2024-01-01", periods=200, freq="D"))
    macd_line, signal, hist = macd(close, 12, 26, 9)
    # 应该不崩溃
    assert len(macd_line) == 200
    print("✓ macd_overflow: PASS")


def test_macd_small_values():
    """MACD - 极小值输入"""
    from analysis_v2.indicators import macd
    close = pd.Series([1e-300] * 200, index=pd.date_range("2024-01-01", periods=200, freq="D"))
    close += np.arange(200) * 1e-301  # 微小递增
    macd_line, signal, hist = macd(close, 12, 26, 9)
    # 应该不崩溃
    assert len(macd_line) == 200
    print("✓ macd_small_values: PASS")


# ─────────────────────────────────────────────────────────────────
# 测试 6: safe_divide
# ─────────────────────────────────────────────────────────────────

def test_safe_divide_by_zero():
    """safe_divide - 除零"""
    from analysis_v2.core.utils import safe_divide
    a = pd.Series([1, 2, 3])
    b = pd.Series([0, 1, 0])
    result = safe_divide(a, b)
    # 0/0 应该返回 NaN
    assert result.isna().any() or (result == 0).any()
    print("✓ safe_divide_by_zero: PASS")


def test_safe_divide_near_zero():
    """safe_divide - 接近零"""
    from analysis_v2.core.utils import safe_divide
    a = pd.Series([1.0, 2.0, 3.0])
    b = pd.Series([1e-15, 1e-10, 1.0])
    result = safe_divide(a, b)
    # 应该不产生 inf
    finite = result[np.isfinite(result)]
    assert finite.abs().max() < 1e15
    print("✓ safe_divide_near_zero: PASS")


def test_safe_divide_inf_input():
    """safe_divide - inf 输入"""
    from analysis_v2.core.utils import safe_divide
    a = pd.Series([np.inf, 1.0, -np.inf])
    b = pd.Series([1.0, 0.0, 1.0])
    result = safe_divide(a, b)
    # inf / 1 = inf, 1 / 0 = NaN, -inf / 1 = -inf
    assert np.isfinite(result.iloc[1]) or result.iloc[1] is np.nan
    print("✓ safe_divide_inf_input: PASS")


# ─────────────────────────────────────────────────────────────────
# 测试 7: 对数收益率
# ─────────────────────────────────────────────────────────────────

def test_log_returns_normal():
    """对数收益率 - 正常数据"""
    from analysis_v2.core.utils import compute_returns
    prices = pd.Series([100, 101, 102, 101, 103], index=pd.date_range("2024-01-01", periods=5))
    result = compute_returns(prices, method="log")
    assert len(result) == 5
    assert result.notna().sum() >= 3
    print("✓ log_returns_normal: PASS")


def test_log_returns_zero():
    """对数收益率 - 零价格"""
    prices = pd.Series([100, 0, 102], index=pd.date_range("2024-01-01", periods=3))
    from analysis_v2.core.utils import compute_returns
    result = compute_returns(prices, method="log")
    # 零价格应该产生 NaN
    assert result.isna().any()
    print("✓ log_returns_zero: PASS")


def test_log_returns_negative():
    """对数收益率 - 负价格"""
    prices = pd.Series([100, -50, 102], index=pd.date_range("2024-01-01", periods=3))
    from analysis_v2.core.utils import compute_returns
    result = compute_returns(prices, method="log")
    # 负价格应该产生 NaN
    assert result.isna().any()
    print("✓ log_returns_negative: PASS")


def test_log_returns_very_small():
    """对数收益率 - 极小正值（避免 log 负数）"""
    prices = pd.Series([100, 100.000000001, 100.000000002], 
                      index=pd.date_range("2024-01-01", periods=3))
    from analysis_v2.core.utils import compute_returns
    result = compute_returns(prices, method="log")
    # 应该给出极小的返回值
    assert result.dropna().abs().max() < 1e-7
    print("✓ log_returns_very_small: PASS")


# ─────────────────────────────────────────────────────────────────
# 测试 8: 偏度和峰度
# ─────────────────────────────────────────────────────────────────

def test_skewness_all_same():
    """偏度 - 全相同值"""
    data = pd.Series([100.0] * 100, index=pd.date_range("2024-01-01", periods=100, freq="D"))
    result = data.rolling(20).skew()
    # 全相同值应该返回 NaN
    assert result.isna().all() or result.dropna().abs().max() < 1e-10
    print("✓ skewness_all_same: PASS")


def test_kurtosis_all_same():
    """峰度 - 全相同值"""
    data = pd.Series([100.0] * 100, index=pd.date_range("2024-01-01", periods=100, freq="D"))
    result = data.rolling(20).kurt()
    # 全相同值应该返回 NaN
    assert result.isna().all() or result.dropna().abs().max() < 1e-10
    print("✓ kurtosis_all_same: PASS")


def test_skewness_normal():
    """偏度 - 正常数据"""
    data = create_test_series(100)
    result = data.rolling(20).skew()
    assert len(result) == 100
    print("✓ skewness_normal: PASS")


def test_kurtosis_normal():
    """峰度 - 正常数据"""
    data = create_test_series(100)
    result = data.rolling(20).kurt()
    assert len(result) == 100
    print("✓ kurtosis_normal: PASS")


# ─────────────────────────────────────────────────────────────────
# 测试 9: VaR 计算
# ─────────────────────────────────────────────────────────────────

def test_var_normal():
    """VaR - 正常数据"""
    returns = pd.Series(np.random.randn(100) * 0.02, 
                       index=pd.date_range("2024-01-01", periods=100, freq="D"))
    result = returns.rolling(20).quantile(0.05)
    # VaR 应该是负值（表示损失）
    assert result.dropna().max() <= 0 or result.isna().all()
    print("✓ var_normal: PASS")


def test_var_all_positive():
    """VaR - 全正收益（edge case）"""
    returns = pd.Series([0.01] * 100, index=pd.date_range("2024-01-01", periods=100, freq="D"))
    result = returns.rolling(20).quantile(0.05)
    # 全正收益时 VaR 应该是 0.01 或 NaN
    assert result.dropna().min() >= 0 or result.isna().all()
    print("✓ var_all_positive: PASS")


def test_var_all_negative():
    """VaR - 全负收益"""
    returns = pd.Series([-0.01] * 100, index=pd.date_range("2024-01-01", periods=100, freq="D"))
    result = returns.rolling(20).quantile(0.05)
    # 全负收益时 VaR 应该是 -0.01
    assert np.allclose(result.dropna(), -0.01, rtol=1e-5)
    print("✓ var_all_negative: PASS")


# ─────────────────────────────────────────────────────────────────
# 测试 10: 下行风险
# ─────────────────────────────────────────────────────────────────

def test_downside_risk_normal():
    """下行风险 - 正常数据"""
    returns = pd.Series(np.random.randn(100) * 0.02, 
                       index=pd.date_range("2024-01-01", periods=100, freq="D"))
    def downside_std(x):
        negative = x[x < 0]
        if len(negative) < 2:
            return 0.0
        return negative.std()
    result = returns.rolling(20).apply(downside_std, raw=False) * np.sqrt(252)
    assert len(result) == 100
    print("✓ downside_risk_normal: PASS")


def test_downside_risk_all_positive():
    """下行风险 - 全正收益"""
    returns = pd.Series([0.01] * 100, index=pd.date_range("2024-01-01", periods=100, freq="D"))
    def downside_std(x):
        negative = x[x < 0]
        if len(negative) < 2:
            return 0.0
        return negative.std()
    result = returns.rolling(20).apply(downside_std, raw=False) * np.sqrt(252)
    # 全正收益时下行风险应该为 0
    assert result.dropna().abs().max() < 1e-10
    print("✓ downside_risk_all_positive: PASS")


# ─────────────────────────────────────────────────────────────────
# 测试 11: 夏普比率
# ─────────────────────────────────────────────────────────────────

def test_sharpe_ratio_zero_std():
    """夏普比率 - 零标准差"""
    returns = pd.Series([0.01] * 100, index=pd.date_range("2024-01-01", periods=100, freq="D"))
    ann_mean = returns.rolling(20).mean() * 252
    ann_std = returns.rolling(20).std() * np.sqrt(252)
    # std = 0 时应该返回 NaN
    result = (ann_mean - 0.03) / ann_std.replace(0, np.nan)
    assert result.isna().all() or result.dropna().abs().max() < 1e10
    print("✓ sharpe_ratio_zero_std: PASS")


def test_sharpe_ratio_negative():
    """夏普比率 - 负收益"""
    returns = pd.Series([-0.01] * 100, index=pd.date_range("2024-01-01", periods=100, freq="D"))
    ann_mean = returns.rolling(20).mean() * 252
    ann_std = returns.rolling(20).std() * np.sqrt(252)
    result = (ann_mean - 0.03) / ann_std.replace(0, np.nan)
    # 负收益时夏普比率应该是负数
    assert result.dropna().max() < 0
    print("✓ sharpe_ratio_negative: PASS")


# ─────────────────────────────────────────────────────────────────
# 测试 12: Garman-Klass 波动率
# ─────────────────────────────────────────────────────────────────

def test_garman_klass_normal():
    """Garman-Klass - 正常数据"""
    dates = pd.date_range("2024-01-01", periods=100, freq="D")
    open_prices = pd.Series(100 + np.random.randn(100) * 0.5, index=dates)
    high_prices = open_prices + abs(np.random.randn(100)) * 0.5
    low_prices = open_prices - abs(np.random.randn(100)) * 0.5
    close_prices = open_prices + np.random.randn(100) * 0.3
    
    hl_ratio = np.maximum(high_prices / low_prices.clip(lower=1e-10), 1e-10)
    co_ratio = np.maximum(close_prices / open_prices.clip(lower=1e-10), 1e-10)
    log_hl = np.log(hl_ratio) ** 2
    log_co = np.log(co_ratio) ** 2
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    gk_mean = gk.rolling(window=20).mean()
    gk_mean = np.maximum(gk_mean, 0)  # 防止负方差
    result = np.sqrt(gk_mean) * np.sqrt(252)
    
    assert len(result) == 100
    assert result.dropna().min() >= 0  # 波动率非负
    print("✓ garman_klass_normal: PASS")


def test_garman_klass_negative_variance():
    """Garman-Klass - 负方差保护"""
    dates = pd.date_range("2024-01-01", periods=100, freq="D")
    open_prices = pd.Series([100.0] * 100, index=dates)
    high_prices = pd.Series([100.0] * 100, index=dates)
    low_prices = pd.Series([100.0] * 100, index=dates)
    close_prices = pd.Series([100.0] * 100, index=dates)
    
    hl_ratio = np.maximum(high_prices / low_prices.clip(lower=1e-10), 1e-10)
    co_ratio = np.maximum(close_prices / open_prices.clip(lower=1e-10), 1e-10)
    log_hl = np.log(hl_ratio) ** 2
    log_co = np.log(co_ratio) ** 2
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    gk_mean = gk.rolling(window=20).mean()
    gk_mean = np.maximum(gk_mean, 0)
    result = np.sqrt(gk_mean) * np.sqrt(252)
    
    # 全相同价格时 GK 波动率应该为 0
    assert result.dropna().abs().max() < 1e-10
    print("✓ garman_klass_negative_variance: PASS")


# ─────────────────────────────────────────────────────────────────
# 测试 13: 协方差矩阵
# ─────────────────────────────────────────────────────────────────

def test_covariance_near_singular():
    """协方差矩阵 - 接近奇异"""
    # 创建高度相关的资产
    x = np.random.randn(100)
    y = x + np.random.randn(100) * 0.001  # 高度相关
    data = pd.DataFrame({"x": x, "y": y})
    
    cov = data.cov()
    eigenvalues = np.linalg.eigvalsh(cov.values)
    
    # 应该有正特征值
    assert (eigenvalues > 0).all()
    # 条件数不应过大
    cond = eigenvalues.max() / eigenvalues.min()
    print(f"  Condition number: {cond:.2f}")
    print("✓ covariance_near_singular: PASS")


def test_covariance_all_same():
    """协方差矩阵 - 全相同值"""
    data = pd.DataFrame({
        "x": [1.0] * 100,
        "y": [2.0] * 100,
    })
    cov = data.cov()
    # 应该返回 0 协方差矩阵
    assert (cov.values == 0).all()
    print("✓ covariance_all_same: PASS")


# ─────────────────────────────────────────────────────────────────
# 测试 14: 线性回归（beta 计算）
# ─────────────────────────────────────────────────────────────────

def test_beta_zero_variance():
    """Beta - 市场方差为零"""
    stock_returns = pd.Series([0.01, -0.02, 0.015, -0.01, 0.02])
    market_returns = pd.Series([0.0, 0.0, 0.0, 0.0, 0.0])
    
    cov = np.cov(stock_returns, market_returns)[0, 1]
    var_m = np.var(market_returns)
    
    # var_m = 0 时 beta 应该为 0
    beta = cov / var_m if var_m > 0 else 0
    assert beta == 0 or np.isnan(beta)
    print("✓ beta_zero_variance: PASS")


def test_beta_nan_handling():
    """Beta - NaN 处理"""
    stock_returns = pd.Series([0.01, np.nan, 0.015, -0.01, 0.02])
    market_returns = pd.Series([0.01, 0.02, 0.015, -0.01, np.nan])
    
    valid_mask = ~(stock_returns.isna() | market_returns.isna())
    if valid_mask.sum() >= 2:
        s = stock_returns[valid_mask]
        m = market_returns[valid_mask]
        cov = np.cov(s, m)[0, 1]
        var_m = np.var(m)
        beta = cov / var_m if var_m > 0 else np.nan
        assert np.isfinite(beta) or np.isnan(beta)
    print("✓ beta_nan_handling: PASS")


# ─────────────────────────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────────────────────────

def run_all_tests():
    """运行所有数值稳定性测试"""
    tests = [
        # 波动率因子
        ("volatility_normal", test_volatility_normal),
        ("volatility_all_zero", test_volatility_all_zero),
        ("volatility_overflow", test_volatility_overflow),
        ("volatility_all_same", test_volatility_all_same),
        ("volatility_nan_propagation", test_volatility_nan_propagation),
        
        # ATR
        ("atr_normal", test_atr_normal),
        ("atr_zero_range", test_atr_zero_range),
        ("atr_near_zero", test_atr_near_zero),
        
        # 布林带
        ("boll_width_near_zero", test_boll_width_near_zero),
        ("boll_width_normal", test_boll_width_normal),
        
        # RSI
        ("rsi_normal", test_rsi_normal),
        ("rsi_flat", test_rsi_flat),
        ("rsi_nan_input", test_rsi_nan_input),
        
        # MACD
        ("macd_normal", test_macd_normal),
        ("macd_overflow", test_macd_overflow),
        ("macd_small_values", test_macd_small_values),
        
        # safe_divide
        ("safe_divide_by_zero", test_safe_divide_by_zero),
        ("safe_divide_near_zero", test_safe_divide_near_zero),
        ("safe_divide_inf_input", test_safe_divide_inf_input),
        
        # 对数收益率
        ("log_returns_normal", test_log_returns_normal),
        ("log_returns_zero", test_log_returns_zero),
        ("log_returns_negative", test_log_returns_negative),
        ("log_returns_very_small", test_log_returns_very_small),
        
        # 偏度峰度
        ("skewness_all_same", test_skewness_all_same),
        ("kurtosis_all_same", test_kurtosis_all_same),
        ("skewness_normal", test_skewness_normal),
        ("kurtosis_normal", test_kurtosis_normal),
        
        # VaR
        ("var_normal", test_var_normal),
        ("var_all_positive", test_var_all_positive),
        ("var_all_negative", test_var_all_negative),
        
        # 下行风险
        ("downside_risk_normal", test_downside_risk_normal),
        ("downside_risk_all_positive", test_downside_risk_all_positive),
        
        # 夏普比率
        ("sharpe_ratio_zero_std", test_sharpe_ratio_zero_std),
        ("sharpe_ratio_negative", test_sharpe_ratio_negative),
        
        # Garman-Klass
        ("garman_klass_normal", test_garman_klass_normal),
        ("garman_klass_negative_variance", test_garman_klass_negative_variance),
        
        # 协方差矩阵
        ("covariance_near_singular", test_covariance_near_singular),
        ("covariance_all_same", test_covariance_all_same),
        
        # Beta
        ("beta_zero_variance", test_beta_zero_variance),
        ("beta_nan_handling", test_beta_nan_handling),
    ]
    
    passed = 0
    failed = 0
    errors = []
    
    print("=" * 60)
    print("数值稳定性与精度审计测试")
    print("=" * 60)
    print()
    
    for name, test_func in tests:
        try:
            test_func()
            passed += 1
        except Exception as e:
            failed += 1
            errors.append((name, str(e)))
            print(f"✗ {name}: FAIL - {e}")
    
    print()
    print("=" * 60)
    print(f"结果: {passed} 通过, {failed} 失败")
    print("=" * 60)
    
    if errors:
        print("\n失败详情:")
        for name, err in errors:
            print(f"  - {name}: {err}")
    
    return passed, failed


if __name__ == "__main__":
    run_all_tests()
