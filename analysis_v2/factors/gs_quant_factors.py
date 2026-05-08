"""
GS-Quant 风格因子注册

将 indicators/gs_quant.py 中的函数注册为因子，使用 gs_ 前缀。
"""
from __future__ import annotations


import logging
import pandas as pd
from .factory import FactorRegistry
from ..indicators import gs_quant as gs

logger = logging.getLogger(__name__)


def gs_sharpe_wrapper(close: pd.Series, risk_free_rate: float = 0.02,
                      annualization_factor: int = 252) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    val = gs.gs_sharpe_ratio(returns, risk_free_rate, annualization_factor)
    return pd.Series([val], index=[returns.index[-1]] if len(returns) >0 else close.index[-1:])


def gs_sortino_wrapper(close: pd.Series, risk_free_rate: float = 0.02,
                       annualization_factor: int = 252) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    val = gs.gs_sortino_ratio(returns, risk_free_rate, annualization_factor)
    return pd.Series([val], index=[returns.index[-1]] if len(returns) >0 else close.index[-1:])


def gs_omega_wrapper(close: pd.Series, threshold: float = 0.0) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    val = gs.gs_omega_ratio(returns, threshold)
    return pd.Series([val], index=[returns.index[-1]] if len(returns) >0 else close.index[-1:])


def gs_var_wrapper(close: pd.Series, alpha: float = 0.95) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    val = gs.gs_var_historical(returns, alpha)
    return pd.Series([val], index=[returns.index[-1]] if len(returns) >0 else close.index[-1:])


def gs_es_wrapper(close: pd.Series, alpha: float = 0.95) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    val = gs.gs_es_historical(returns, alpha)
    return pd.Series([val], index=[returns.index[-1]] if len(returns) >0 else close.index[-1:])


def gs_skewness_wrapper(close: pd.Series) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    val = gs.gs_skewness(returns)
    return pd.Series([val], index=[returns.index[-1]] if len(returns) >0 else close.index[-1:])


def gs_kurtosis_wrapper(close: pd.Series) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    val = gs.gs_kurtosis(returns)
    return pd.Series([val], index=[returns.index[-1]] if len(returns) >0 else close.index[-1:])


def gs_excess_kurtosis_wrapper(close: pd.Series) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    val = gs.gs_excess_kurtosis(returns)
    return pd.Series([val], index=[returns.index[-1]] if len(returns) >0 else close.index[-1:])


def gs_autocorrelation_wrapper(close: pd.Series, lags: int = 5) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    result = returns.rolling(window=lags * 2 + 1).apply(lambda x: pd.Series(x).autocorr(lag=lags), raw=False)
    result.name = 'autocorrelation'
    return result


def gs_partial_autocorrelation_wrapper(close: pd.Series, lags: int = 5) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    try:
        from statsmodels.tsa.stattools import pacf as statsmodels_pacf
        pacf_values = statsmodels_pacf(returns, nlags=lags)
        result = pd.Series(pacf_values[lags], index=returns.index)
    except Exception as e:
        logger.debug("gs_partial_autocorrelation_wrapper: statsmodels failed, using fallback: %s", e)
        result = returns.rolling(window=lags * 2 + 1).apply(lambda x: pd.Series(x).autocorr(lag=lags), raw=False)
    result.name = 'partial_autocorrelation'
    return result


# ── 风险度量 ────────────────────────────────────────────────────

FactorRegistry.register("gs_sharpe_ratio", gs_sharpe_wrapper, inputs=["close"],
                category="gs_quant", description="夏普比率")

FactorRegistry.register("gs_sortino_ratio", gs_sortino_wrapper, inputs=["close"],
                category="gs_quant", description="索提诺比率")

FactorRegistry.register("gs_calmar_ratio", gs.gs_calmar_ratio, inputs=["close"],
                category="gs_quant", description="Calmar 比率")

FactorRegistry.register("gs_mar_ratio", gs.gs_mar_ratio, inputs=["close"],
                category="gs_quant", description="MAR 比率")

FactorRegistry.register("gs_omega_ratio", gs_omega_wrapper, inputs=["close"],
                category="gs_quant", description="Omega 比率")

FactorRegistry.register("gs_max_drawdown", gs.gs_max_drawdown, inputs=["close"],
                category="gs_quant", description="最大回撤")

FactorRegistry.register("gs_cagr", gs.gs_cagr, inputs=["close"],
                category="gs_quant", description="复合年化增长率")

# ── VaR / ES ────────────────────────────────────────────────────

FactorRegistry.register("gs_var_historical", gs_var_wrapper, inputs=["close"],
                category="gs_quant", description="历史法 VaR")

FactorRegistry.register("gs_es_historical", gs_es_wrapper, inputs=["close"],
                category="gs_quant", description="历史法 Expected Shortfall")

# ── 波动率 ──────────────────────────────────────────────────────

FactorRegistry.register("gs_volatility", gs.gs_volatility, inputs=["close"],
                params={"window": 20}, category="gs_quant", description="波动率序列")

def gs_downside_deviation_wrapper(close: pd.Series, threshold: float = 0.0,
                                   window: int = 20) -> pd.Series:
    return gs.gs_downside_deviation(close.pct_change(fill_method=None).dropna(), threshold, window)

FactorRegistry.register("gs_downside_deviation", gs_downside_deviation_wrapper, inputs=["close"],
                params={"window": 20}, category="gs_quant", description="下行偏差序列")

# ── 时序滚动指标 ────────────────────────────────────────────────

def gs_rolling_sharpe_wrapper(close: pd.Series, window: int = 60, 
                              risk_free_rate: float = 0.02, 
                              annualization_factor: int = 252) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    # Use rolling apply to compute Sharpe ratio for each window
    def compute_sharpe(x):
        return gs.gs_sharpe_ratio(pd.Series(x), risk_free_rate, annualization_factor)
    return returns.rolling(window=window).apply(compute_sharpe, raw=True)

def gs_rolling_sortino_wrapper(close: pd.Series, window: int = 60, 
                               risk_free_rate: float = 0.02, 
                               annualization_factor: int = 252) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()
    # Use rolling apply to compute Sortino ratio for each window
    def compute_sortino(x):
        return gs.gs_sortino_ratio(pd.Series(x), risk_free_rate, annualization_factor)
    return returns.rolling(window=window).apply(compute_sortino, raw=True)

FactorRegistry.register("gs_rolling_sharpe", gs_rolling_sharpe_wrapper, inputs=["close"],
                params={"window": 60}, category="gs_quant", description="滚动 Sharpe")

FactorRegistry.register("gs_rolling_sortino", gs_rolling_sortino_wrapper, inputs=["close"],
                params={"window": 60}, category="gs_quant", description="滚动 Sortino")

# ── 回撤分析 ────────────────────────────────────────────────────

FactorRegistry.register("gs_drawdown_series", gs.gs_drawdown_series, inputs=["close"],
                category="gs_quant", description="回撤序列")

FactorRegistry.register("gs_drawdown_duration", gs.gs_drawdown_duration, inputs=["close"],
                category="gs_quant", description="最长回撤时长")

FactorRegistry.register("gs_average_drawdown", gs.gs_average_drawdown, inputs=["close"],
                category="gs_quant", description="平均回撤深度")

FactorRegistry.register("gs_average_recovery_time", gs.gs_average_recovery_time, inputs=["close"],
                category="gs_quant", description="平均恢复时间")

# ── 统计分析 ────────────────────────────────────────────────────

FactorRegistry.register("gs_skewness", gs_skewness_wrapper, inputs=["close"],
                category="gs_quant", description="偏度")

FactorRegistry.register("gs_kurtosis", gs_kurtosis_wrapper, inputs=["close"],
                category="gs_quant", description="峰度")

FactorRegistry.register("gs_excess_kurtosis", gs_excess_kurtosis_wrapper, inputs=["close"],
                category="gs_quant", description="超额峰度")

FactorRegistry.register("gs_autocorrelation", gs_autocorrelation_wrapper, inputs=["close"],
                params={"lags": 5}, category="gs_quant", description="自相关")

FactorRegistry.register("gs_partial_autocorrelation", gs_partial_autocorrelation_wrapper, inputs=["close"],
                params={"lags": 5}, category="gs_quant", description="偏自相关")

# ── 收益序列 ────────────────────────────────────────────────────

FactorRegistry.register("gs_cumulative_returns", gs.gs_cumulative_returns, inputs=["close"],
                category="gs_quant", description="累计收益率")

FactorRegistry.register("gs_rolling_returns", gs.gs_rolling_returns, inputs=["close"],
                params={"window": 20}, category="gs_quant", description="滚动收益率")

FactorRegistry.register("gs_rolling_volatility", gs.gs_rolling_volatility, inputs=["close"],
                params={"window": 20}, category="gs_quant", description="滚动波动率")
