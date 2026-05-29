"""
数值稳定性与精度审计测试 - 警告检测版

检查是否会产生运行时警告（RuntimeWarning）
"""

import numpy as np
import pandas as pd
import warnings
from datetime import datetime


def volatility(close: pd.Series, window: int = 20) -> pd.Series:
    return close.pct_change().rolling(window=window).std() * np.sqrt(252)

def parkinson_volatility(high: pd.Series, low: pd.Series, window: int = 20) -> pd.Series:
    hl_ratio = np.log(high / low)
    return np.sqrt((hl_ratio ** 2).rolling(window=window).mean() / (4 * np.log(2))) * np.sqrt(252)

def garman_klass_volatility(open_: pd.Series, high: pd.Series, low: pd.Series, 
                            close: pd.Series, window: int = 20) -> pd.Series:
    log_hl = np.log(high / low)
    log_co = np.log(close / open_)
    hl_sq = log_hl ** 2
    log_oc = np.log(open_ / close.shift(1))
    term1 = 0.5 * hl_sq
    term2 = (2 * np.log(2)) * (log_co ** 2) - log_oc.shift(1) ** 2
    result = np.sqrt((term1 - term2).rolling(window=window).mean()) * np.sqrt(252)
    return result

def downside_risk(close: pd.Series, window: int = 20) -> pd.Series:
    returns = close.pct_change()
    mean_return = returns.rolling(window=window).mean()
    downside = returns - mean_return
    downside_squared = downside.where(downside < 0, 0) ** 2
    return np.sqrt(downside_squared.rolling(window=window).sum() / window) * np.sqrt(252)

def efficiency_ratio(close: pd.Series, window: int = 20) -> pd.Series:
    direction = np.abs(close - close.shift(window))
    volatility = np.abs(close - close.shift(1)).rolling(window=window).sum()
    return direction / volatility

def rogers_satchell_volatility(open_: pd.Series, high: pd.Series, low: pd.Series,
                               close: pd.Series, window: int = 20) -> pd.Series:
    log_hc = np.log(high / close)
    log_lc = np.log(low / close)
    log_ho = np.log(high / open_)
    log_lo = np.log(low / open_)
    rs = log_hc * log_ho + log_lc * log_lo
    return np.sqrt(rs.rolling(window=window).mean()) * np.sqrt(252)


def main():
    print("=" * 60)
    print("数值稳定性与精度审计 - 警告检测")
    print("=" * 60)
    
    n = 100
    base_close = pd.Series(np.linspace(10, 11, n), name='close')
    base_high = pd.Series(np.linspace(10.5, 11.5, n), name='high')
    base_low = pd.Series(np.linspace(9.5, 10.5, n), name='low')
    base_open = pd.Series(np.linspace(10, 11, n), name='open')
    
    # 记录所有警告
    warnings_captured = []
    
    def capture_warnings(func, *args):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", RuntimeWarning)
            result = func(*args)
            if w:
                for warning in w:
                    warnings_captured.append({
                        'func': func.__name__,
                        'category': warning.category.__name__,
                        'message': str(warning.message)
                    })
        return result
    
    # 测试各个函数
    print("\n[1] volatility")
    capture_warnings(volatility, base_close)
    capture_warnings(volatility, pd.Series([1e308]*n))
    capture_warnings(volatility, pd.Series([0.0]*n))
    
    print("\n[2] parkinson_volatility")
    capture_warnings(parkinson_volatility, base_high, base_low)
    capture_warnings(parkinson_volatility, pd.Series([0.0]*n), pd.Series([0.0]*n))
    capture_warnings(parkinson_volatility, pd.Series([np.inf]*n), pd.Series([np.inf]*n))
    
    print("\n[3] garman_klass_volatility")
    capture_warnings(garman_klass_volatility, base_open, base_high, base_low, base_close)
    capture_warnings(garman_klass_volatility, pd.Series([0.0]*n), pd.Series([0.0]*n), pd.Series([0.0]*n), pd.Series([0.0]*n))
    capture_warnings(garman_klass_volatility, pd.Series([np.inf]*n), pd.Series([np.inf]*n), pd.Series([np.inf]*n), pd.Series([np.inf]*n))
    
    print("\n[4] downside_risk")
    capture_warnings(downside_risk, base_close)
    capture_warnings(downside_risk, pd.Series([np.inf]*n))
    
    print("\n[5] efficiency_ratio")
    capture_warnings(efficiency_ratio, base_close)
    capture_warnings(efficiency_ratio, pd.Series([0.0]*n))
    capture_warnings(efficiency_ratio, pd.Series([np.inf]*n))
    
    print("\n[6] rogers_satchell_volatility")
    capture_warnings(rogers_satchell_volatility, base_open, base_high, base_low, base_close)
    capture_warnings(rogers_satchell_volatility, pd.Series([0.0]*n), pd.Series([0.0]*n), pd.Series([0.0]*n), pd.Series([0.0]*n))
    capture_warnings(rogers_satchell_volatility, pd.Series([np.inf]*n), pd.Series([np.inf]*n), pd.Series([np.inf]*n), pd.Series([np.inf]*n))
    
    # 报告
    print("\n" + "=" * 60)
    print("警告汇总")
    print("=" * 60)
    
    if warnings_captured:
        print(f"\n发现 {len(warnings_captured)} 个警告:\n")
        for w in warnings_captured:
            print(f"  [{w['func']}] {w['category']}: {w['message']}")
    else:
        print("\n未发现警告（所有边界情况处理正确）")
    
    return warnings_captured


if __name__ == '__main__':
    main()
