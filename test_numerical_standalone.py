#!/usr/bin/env python
"""数值稳定性快速测试脚本 - 独立版本（修复版）"""
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

print('=' * 60)
print('数值稳定性测试 - 独立数值函数')
print('=' * 60)

results = {"passed": 0, "exceptions": 0, "warnings": []}

def safe_divide(a, b, fill_value=np.nan):
    """安全除法"""
    a = pd.Series(a) if not isinstance(a, pd.Series) else a
    b = pd.Series(b) if not isinstance(b, pd.Series) else b
    with np.errstate(divide='ignore', invalid='ignore'):
        result = a / b
        result = result.where(np.isfinite(result), fill_value)
    return result

def volatility_indicator(close, window=20, annualize=True):
    """波动率指标"""
    close = pd.Series(close) if not isinstance(close, pd.Series) else close
    returns = safe_divide(close, close.shift(1))
    returns = np.log(returns)
    result = returns.rolling(window=window).std()
    if annualize:
        result = result * np.sqrt(252)
    return result

def parkinson_vol_indicator(high, low, window=20, annualize=True):
    """Parkinson波动率"""
    high = pd.Series(high) if not isinstance(high, pd.Series) else high
    low = pd.Series(low) if not isinstance(low, pd.Series) else low
    hl_ratio = safe_divide(high, low)
    hl_ratio = hl_ratio.clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
    result = np.sqrt(log_hl.rolling(window=window).mean() / (4 * np.log(2)))
    if annualize:
        result = result * np.sqrt(252)
    return result

def garman_klass_vol_indicator(open_, high, low, close, window=20, annualize=True):
    """Garman-Klass波动率"""
    open_ = pd.Series(open_) if not isinstance(open_, pd.Series) else open_
    high = pd.Series(high) if not isinstance(high, pd.Series) else high
    low = pd.Series(low) if not isinstance(low, pd.Series) else low
    close = pd.Series(close) if not isinstance(close, pd.Series) else close
    hl_ratio = safe_divide(high, low).clip(lower=1e-10)
    co_ratio = safe_divide(close, open_).clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
    log_co = np.log(co_ratio) ** 2
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    gk_mean = gk.rolling(window=window).mean()
    gk_mean = np.maximum(gk_mean, 0)
    result = np.sqrt(gk_mean)
    if annualize:
        result = result * np.sqrt(252)
    return result

def rsi_indicator(close, window=14):
    """RSI指标"""
    close = pd.Series(close) if not isinstance(close, pd.Series) else close
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(window=window).mean()
    avg_loss = loss.rolling(window=window).mean()
    rs = safe_divide(avg_gain, avg_loss, fill_value=np.inf)
    rs = rs.replace([np.inf, -np.inf], 1.0).fillna(1.0)
    rsi = 100 - (100 / (1 + rs))
    return rsi

def downside_risk_indicator(close, window=20, annualize=True):
    """下行风险指标"""
    close = pd.Series(close) if not isinstance(close, pd.Series) else close
    returns = safe_divide(close, close.shift(1))
    returns = np.log(returns)
    def _downside_std(x):
        negative = x[x < 0]
        if len(negative) < 2:
            return 0.0
        return negative.std()
    result = returns.rolling(window=window).apply(_downside_std, raw=True)
    if annualize:
        result = result * np.sqrt(252)
    return result

def var_95_indicator(close, window=20):
    """VaR 95%"""
    close = pd.Series(close) if not isinstance(close, pd.Series) else close
    returns = safe_divide(close, close.shift(1))
    returns = np.log(returns)
    result = returns.rolling(window=window).quantile(0.05)
    return result

def sortino_ratio_indicator(close, window=20, target_return=0):
    """Sortino比率"""
    close = pd.Series(close) if not isinstance(close, pd.Series) else close
    returns = safe_divide(close, close.shift(1))
    returns = np.log(returns)
    excess = returns - target_return
    downside = excess.clip(upper=0)
    downside_std = downside.rolling(window=window).std()
    mean_return = returns.rolling(window=window).mean()
    result = safe_divide(mean_return, downside_std)
    return result

def variance_indicator(close, window=20):
    """方差"""
    close = pd.Series(close) if not isinstance(close, pd.Series) else close
    returns = safe_divide(close, close.shift(1))
    returns = np.log(returns)
    return returns.rolling(window=window).var()

def rolling_std_indicator(close, window=20):
    """滚动标准差"""
    close = pd.Series(close) if not isinstance(close, pd.Series) else close
    returns = safe_divide(close, close.shift(1))
    returns = np.log(returns)
    return returns.rolling(window=window).std()

def test(name, func, *args, **kwargs):
    try:
        result = func(*args, **kwargs)
        if isinstance(result, pd.Series):
            vals = result.dropna().values[:3]
        else:
            vals = np.array(result).flatten()[:3]
        print(f"[PASS] {name}: {vals}")
        results["passed"] += 1
        return result
    except Exception as e:
        print(f"[EXCEPTION] {name}: {type(e).__name__}: {e}")
        results["exceptions"] += 1
        return None

print('\n--- 除零场景测试 ---')
test("volatility(all_zero)", volatility_indicator, pd.Series([0.0] * 30), 20)
test("volatility(identical)", volatility_indicator, pd.Series([100.0] * 30), 20)
test("parkinson(zero_range)", parkinson_vol_indicator, pd.Series([100.0] * 30), pd.Series([100.0] * 30), 20)
test("variance(identical)", variance_indicator, pd.Series([100.0] * 50), 20)
test("rolling_std(identical)", rolling_std_indicator, pd.Series([100.0] * 30), 20)
test("downside_risk(flat)", downside_risk_indicator, pd.Series([100.0] * 30), 20)

print('\n--- 溢出场景测试 ---')
test("volatility(1e10)", volatility_indicator, pd.Series([1e10, 1e10+1, 1e10+2] * 10), 20)
test("garman_klass(extreme)", garman_klass_vol_indicator,
     pd.Series([101.0, 1e10, 102.0] * 10), pd.Series([1e10, 99.0, 100.0] * 10),
     pd.Series([99.0, 98.0, 99.0] * 10), pd.Series([100.0, 99.5, 100.5] * 10), 20)
print(f"log(1e10): {np.log(1e10):.2f}")
print(f"log(1e308): {np.log(1e308):.2f}")
print(f"log(1e310) [should inf]: {np.log(1e310)}")

print('\n--- NaN传播测试 ---')
test("volatility(with_nan)", volatility_indicator, pd.Series([100.0, np.nan, 101.0, 100.0, np.nan] * 6), 20)
test("rsi(with_nan)", rsi_indicator, pd.Series([100.0, np.nan, 105.0, 100.0, 95.0] * 6), 14)

print('\n--- 无穷值测试 ---')
test("volatility(with_inf)", volatility_indicator, pd.Series([100.0, np.inf, 101.0, 100.0, -np.inf] * 6), 20)
test("parkinson(with_inf)", parkinson_vol_indicator, pd.Series([101.0, np.inf, 102.0] * 10), pd.Series([99.0, 99.0, 100.0] * 10), 20)
test("garman_klass(with_inf)", garman_klass_vol_indicator,
     pd.Series([101.0, np.inf, 102.0] * 10), pd.Series([1e10, 99.0, 100.0] * 10),
     pd.Series([99.0, 98.0, 99.0] * 10), pd.Series([100.0, 99.5, 100.5] * 10), 20)

print('\n--- 精度场景测试 ---')
vol1 = test("vol(1.0000000001)", volatility_indicator, pd.Series([100.0000000001] * 25), 20)
vol2 = test("vol(1.0000000002)", volatility_indicator, pd.Series([100.0000000002] * 25), 20)
if vol1 is not None and vol2 is not None:
    v1, v2 = vol1.dropna().values[0], vol2.dropna().values[0]
    print(f"  Precision diff: {abs(v1 - v2):.2e}")

print('\n--- RSI 特殊场景 ---')
test("rsi(all_up)", rsi_indicator, pd.Series(np.linspace(100, 120, 30)), 14)
test("rsi(all_down)", rsi_indicator, pd.Series(np.linspace(120, 100, 30)), 14)
test("rsi(no_change)", rsi_indicator, pd.Series([100.0] * 30), 14)

print('\n--- Sortino 特殊场景 ---')
test("sortino(no_downside)", sortino_ratio_indicator, pd.Series(np.linspace(100, 120, 30)), 20)
test("sortino(all_down)", sortino_ratio_indicator, pd.Series(np.linspace(120, 100, 30)), 20)
test("sortino(flat)", sortino_ratio_indicator, pd.Series([100.0] * 30), 20)

print('\n--- VaR 特殊场景 ---')
test("var_95(single_value)", var_95_indicator, pd.Series([100.0] * 25), 20)
test("var_95(negative)", var_95_indicator, pd.Series(np.linspace(120, 80, 30)), 20)

print('\n--- 下行风险特殊场景 ---')
test("downside_risk(no_downside)", downside_risk_indicator, pd.Series(np.linspace(100, 120, 30)), 20)
test("downside_risk(all_down)", downside_risk_indicator, pd.Series(np.linspace(120, 100, 30)), 20)

print('\n' + '=' * 60)
print("测试摘要")
print(f"通过: {results['passed']}")
print(f"异常: {results['exceptions']}")
