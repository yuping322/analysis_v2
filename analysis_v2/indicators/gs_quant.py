"""
GS-Quant 风格因子计算函数

纯函数实现，接收 Series/DataFrame，返回计算结果。
移植自源系统 factor/generator/custom/gs_quant.py

设计原则:
1. 所有函数只接收 Series/DataFrame，不负责数据获取
2. 返回计算结果，不负责数据存储
3. 依赖 scipy, statsmodels（可选依赖）
"""
from __future__ import annotations


from typing import Optional
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    from scipy import stats as scipy_stats
    from statsmodels.tsa.stattools import acf, pacf, adfuller
    HAS_STATSMODELS = True
except ImportError:
    scipy_stats = None
    acf = None
    pacf = None
    adfuller = None
    HAS_STATSMODELS = False


def gs_returns(prices: pd.Series) -> pd.Series:
    """计算日收益率"""
    return prices.pct_change(fill_method=None)


def gs_log_returns(prices: pd.Series) -> pd.Series:
    """计算对数收益率"""
    return np.log(prices / prices.shift(1))


def gs_excess_returns(prices: pd.Series, benchmark: pd.Series) -> pd.Series:
    """计算超额收益"""
    return prices.pct_change(fill_method=None) - benchmark.pct_change(fill_method=None)


def gs_cumulative_returns(prices: pd.Series) -> pd.Series:
    """计算累计收益率"""
    return prices / prices.iloc[0] - 1


def gs_trailing_return(prices: pd.Series, window: int = 60) -> pd.Series:
    """计算尾随收益"""
    return (prices / prices.shift(window) - 1).dropna()


def gs_rolling_returns(prices: pd.Series, window: int = 20) -> pd.Series:
    """计算滚动收益率"""
    return prices.pct_change(fill_method=None).rolling(window=window).mean()


def gs_rolling_log_returns(prices: pd.Series, window: int = 20) -> pd.Series:
    """计算滚动对数收益率"""
    return np.log(prices / prices.shift(1)).rolling(window=window).mean()


def gs_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.02,
                    annualization_factor: int = 252) -> float:
    """夏普比率"""
    excess = returns - risk_free_rate / annualization_factor
    if len(excess) < 2:
        return np.nan
    if excess.std() < 1e-10:
        return 0.0
    return np.sqrt(annualization_factor) * excess.mean() / excess.std()


def gs_sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.02,
                     annualization_factor: int = 252) -> float:
    """索提诺比率"""
    excess = returns - risk_free_rate / annualization_factor
    downside = excess[excess < 0]
    if len(downside) < 2:
        return np.nan
    dd = np.sqrt(np.mean(downside ** 2))
    if dd == 0:
        return np.nan
    return np.sqrt(annualization_factor) * excess.mean() / dd


def gs_information_ratio(returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """信息比率"""
    active = returns - benchmark_returns
    if len(active) < 2 or active.std() < 1e-10:
        return np.nan
    return active.mean() / active.std()


def gs_treynor_ratio(returns: pd.Series, beta: float,
                     risk_free_rate: float = 0.02) -> float:
    """特雷诺比率"""
    if beta == 0:
        return np.nan
    return (returns.mean() - risk_free_rate / 252) / beta


def gs_calmar_ratio(prices: pd.Series, annualization_factor: int = 252) -> float:
    """Calmar 比率 = CAGR / 最大回撤"""
    dd = gs_max_drawdown(prices)
    if dd == 0:
        return np.nan
    return gs_cagr(prices, annualization_factor) / dd


def gs_mar_ratio(prices: pd.Series, annualization_factor: int = 252) -> float:
    """MAR 比率"""
    return gs_calmar_ratio(prices, annualization_factor)


def gs_omega_ratio(returns: pd.Series, threshold: float = 0.0) -> float:
    """Omega 比率"""
    r = returns.dropna()
    gain = np.sum(np.clip(r - threshold, 0, None))
    loss = np.sum(np.clip(threshold - r, 0, None))
    return np.nan if loss == 0 else gain / loss


def gs_var_historical(returns: pd.Series, alpha: float = 0.95) -> float:
    """历史法 VaR"""
    r = returns.dropna().sort_values()
    if len(r) < 2:
        return 0.0
    q = r.quantile(1 - alpha)
    return -q


def gs_es_historical(returns: pd.Series, alpha: float = 0.95) -> float:
    """历史法 Expected Shortfall"""
    r = returns.dropna()
    if len(r) < 2:
        return 0.0
    var = r.quantile(1 - alpha)
    tail = r[r <= var]
    return -tail.mean() if len(tail) > 0 else 0.0


def gs_volatility(prices: pd.Series, window: int = 20,
                  annualization_factor: int = 252) -> pd.Series:
    """波动率序列"""
    return prices.pct_change(fill_method=None).rolling(window=window).std() * np.sqrt(annualization_factor)


def gs_rolling_volatility(prices: pd.Series, window: int = 20,
                          annualization_factor: int = 252) -> pd.Series:
    """滚动波动率（同 gs_volatility）"""
    return gs_volatility(prices, window, annualization_factor)


def gs_downside_deviation(returns: pd.Series, threshold: float = 0.0,
                          window: int = 20) -> pd.Series:
    """下行偏差序列"""
    r = returns - threshold
    downside = np.where(r < 0, r, 0.0)
    downside = pd.Series(downside, index=returns.index)
    return downside.pow(2).rolling(window=window).mean().pow(0.5)


def gs_rolling_sharpe(returns: pd.Series, window: int = 60,
                      annualization_factor: int = 252, threshold: float = 0.0) -> pd.Series:
    """滚动 Sharpe"""
    er = returns - threshold
    mu = er.rolling(window=window).mean()
    sd = er.rolling(window=window).std()
    return np.sqrt(annualization_factor) * (mu / sd)


def gs_rolling_sortino(returns: pd.Series, window: int = 60,
                       annualization_factor: int = 252, threshold: float = 0.0) -> pd.Series:
    """滚动 Sortino"""
    er = returns - threshold
    mu = er.rolling(window=window).mean()
    dd = gs_downside_deviation(returns, threshold=threshold, window=window)
    return np.sqrt(annualization_factor) * (mu / dd)


def gs_tracking_error(port_returns: pd.Series, bench_returns: pd.Series,
                      window: int = 60) -> pd.Series:
    """跟踪误差序列"""
    return (port_returns - bench_returns).rolling(window=window).std()


def gs_max_drawdown(prices: pd.Series) -> float:
    """最大回撤"""
    if len(prices) < 2:
        return np.nan
    cummax = prices.cummax()
    dd = np.where(cummax == 0, 0.0, (prices - cummax) / cummax)
    return float(dd.min())


def gs_drawdown_series(prices: pd.Series) -> pd.Series:
    """回撤序列"""
    cummax = prices.cummax()
    return pd.Series(
        np.where(cummax == 0, 0.0, (prices - cummax) / cummax),
        index=prices.index,
    )


def gs_drawdown_duration(prices: pd.Series) -> int:
    """最长回撤时长（天数）"""
    dd = gs_drawdown_series(prices)
    durations = []
    current = 0
    for v in dd:
        if v < 0:
            current += 1
        else:
            durations.append(current)
            current = 0
    durations.append(current)
    return int(np.max(durations)) if durations else 0


def gs_average_drawdown(prices: pd.Series) -> float:
    """平均回撤深度"""
    dd = gs_drawdown_series(prices)
    negatives = dd[dd < 0]
    return float(negatives.mean()) if len(negatives) else 0.0


def gs_average_recovery_time(prices: pd.Series) -> float:
    """平均恢复时间（天数）"""
    dd = gs_drawdown_series(prices)
    recovery_times = []
    in_dd = False
    trough_i = None
    peak_val = prices.iloc[0]
    for i in range(len(prices)):
        price = prices.iloc[i]
        peak_val = max(peak_val, price)
        if price < peak_val:
            if not in_dd:
                in_dd = True
                trough_i = i
        else:
            if in_dd and trough_i is not None:
                recovery_times.append(i - trough_i)
            in_dd = False
            trough_i = None
    return float(np.mean(recovery_times)) if recovery_times else 0.0


def gs_cagr(prices: pd.Series, annualization_factor: int = 252) -> float:
    """复合年化增长率"""
    n = len(prices)
    if n < 2:
        return np.nan
    total_return = prices.iloc[-1] / prices.iloc[0]
    return total_return ** (annualization_factor / n) - 1


def gs_beta(prices: pd.Series, benchmark: pd.Series, window: int = 20) -> pd.Series:
    """滚动 Beta"""
    ret = prices.pct_change(fill_method=None)
    bench_ret = benchmark.pct_change(fill_method=None)
    cov = ret.rolling(window=window).cov(bench_ret)
    var = bench_ret.rolling(window=window).var()
    return cov / var


def gs_correlation(s1: pd.Series, s2: pd.Series, window: int = 20) -> pd.Series:
    """滚动相关性"""
    return s1.rolling(window=window).corr(s2)


def gs_skewness(series: pd.Series) -> float:
    """偏度"""
    if not HAS_STATSMODELS:
        return float(series.dropna().skew())
    return float(scipy_stats.skew(series.dropna()))


def gs_kurtosis(series: pd.Series) -> float:
    """峰度"""
    if not HAS_STATSMODELS:
        return float(series.dropna().kurtosis())
    return float(scipy_stats.kurtosis(series.dropna()))


def gs_excess_kurtosis(series: pd.Series) -> float:
    """超额峰度"""
    if not HAS_STATSMODELS:
        return float(series.dropna().kurtosis())
    return float(scipy_stats.kurtosis(series.dropna()))


def gs_autocorrelation(series: pd.Series, lags: int = 5) -> np.ndarray:
    """自相关"""
    if not HAS_STATSMODELS:
        return np.array([np.nan] * (lags + 1))
    try:
        return acf(series.dropna(), nlags=lags)
    except Exception as e:
        logger.debug("gs_autocorrelation failed: %s", e)
        return np.array([np.nan] * (lags + 1))


def gs_partial_autocorrelation(series: pd.Series, lags: int = 5) -> np.ndarray:
    """偏自相关"""
    if not HAS_STATSMODELS:
        return np.array([np.nan] * (lags + 1))
    try:
        return pacf(series.dropna(), nlags=lags)
    except Exception as e:
        logger.debug("gs_partial_autocorrelation failed: %s", e)
        return np.array([np.nan] * (lags + 1))


def gs_is_stationary(series: pd.Series, significance_level: float = 0.05) -> bool:
    """ADF 平稳性检验"""
    if not HAS_STATSMODELS:
        return False
    try:
        result = adfuller(series.dropna())
        return result[1] < significance_level
    except Exception as e:
        logger.debug("gs_is_stationary failed: %s", e)
        return False
