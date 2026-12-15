"""
GS-Quant 风格因子注册

将 indicators/gs_quant.py 中的函数注册为因子，使用 gs_ 前缀。
每个因子包含 detail 字段，提供数据来源、构造方法、经济含义等详细说明。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..indicators import gs_quant as gs
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)


def gs_sharpe_wrapper(
    close: pd.Series,
    risk_free_rate: float = 0.02,
    annualization_factor: int = 252,
    window: int = 60,
) -> pd.Series:
    """PIT-safe rolling annualized Sharpe ratio."""
    returns = close.pct_change(fill_method=None)
    rf_daily = risk_free_rate / float(annualization_factor)
    excess = returns - rf_daily
    mean = excess.rolling(window=window, min_periods=max(20, window // 2)).mean()
    std = returns.rolling(window=window, min_periods=max(20, window // 2)).std()
    return (mean / std.replace(0, np.nan)) * np.sqrt(annualization_factor)


def gs_sortino_wrapper(
    close: pd.Series,
    risk_free_rate: float = 0.02,
    annualization_factor: int = 252,
    window: int = 60,
) -> pd.Series:
    """PIT-safe rolling annualized Sortino ratio."""
    returns = close.pct_change(fill_method=None)
    rf_daily = risk_free_rate / float(annualization_factor)
    excess = returns - rf_daily
    down_sq = np.minimum(excess, 0.0) ** 2
    min_p = max(20, window // 2)
    mean = excess.rolling(window=window, min_periods=min_p).mean()
    dd = np.sqrt(down_sq.rolling(window=window, min_periods=min_p).mean())
    return (mean / dd.replace(0, np.nan)) * np.sqrt(annualization_factor)


def gs_omega_wrapper(
    close: pd.Series, threshold: float = 0.0, window: int = 60
) -> pd.Series:
    """PIT-safe rolling Omega ratio."""
    returns = close.pct_change(fill_method=None)
    min_p = max(20, window // 2)
    gains = np.maximum(returns - threshold, 0.0).rolling(window=window, min_periods=min_p).sum()
    losses = np.maximum(threshold - returns, 0.0).rolling(window=window, min_periods=min_p).sum()
    return gains / losses.replace(0, np.nan)


def gs_var_wrapper(
    close: pd.Series, alpha: float = 0.95, window: int = 60
) -> pd.Series:
    """PIT-safe rolling historical VaR (positive loss magnitude)."""
    returns = close.pct_change(fill_method=None)
    return -returns.rolling(window=window, min_periods=max(20, window // 2)).quantile(1.0 - alpha)


def gs_es_wrapper(
    close: pd.Series, alpha: float = 0.95, window: int = 60
) -> pd.Series:
    """PIT-safe rolling historical Expected Shortfall (CVaR)."""
    returns = close.pct_change(fill_method=None).to_numpy(dtype=float)
    n = len(returns)
    out = np.full(n, np.nan)
    q_tail = max(1, int(np.floor((1.0 - alpha) * window)))
    if n >= window:
        win_view = np.lib.stride_tricks.sliding_window_view(returns, window)
        finite_cnt = np.isfinite(win_view).sum(axis=1)
        filled = np.where(np.isfinite(win_view), win_view, np.inf)
        part = np.partition(filled, q_tail - 1, axis=1)[:, :q_tail]
        es_vals = -np.nanmean(np.where(np.isfinite(part), part, np.nan), axis=1)
        out[window - 1 :] = np.where(finite_cnt >= max(20, window // 2), es_vals, np.nan)
    return pd.Series(out, index=close.index)


def gs_skewness_wrapper(close: pd.Series, window: int = 60) -> pd.Series:
    """PIT-safe rolling return skewness."""
    returns = close.pct_change(fill_method=None)
    return returns.rolling(window=window, min_periods=max(20, window // 2)).skew()


def gs_kurtosis_wrapper(close: pd.Series, window: int = 60) -> pd.Series:
    """PIT-safe rolling return kurtosis (Pearson = Fisher + 3)."""
    returns = close.pct_change(fill_method=None)
    return returns.rolling(window=window, min_periods=max(20, window // 2)).kurt() + 3.0


def gs_excess_kurtosis_wrapper(close: pd.Series, window: int = 60) -> pd.Series:
    """PIT-safe rolling return excess kurtosis (Fisher)."""
    returns = close.pct_change(fill_method=None)
    return returns.rolling(window=window, min_periods=max(20, window // 2)).kurt()


def gs_autocorrelation_wrapper(close: pd.Series, lags: int = 5, window: int = 30) -> pd.Series:
    """Vectorized PIT-safe rolling lagged autocorrelation."""
    returns = close.pct_change(fill_method=None)
    win = max(window, lags * 3 + 2)
    result = returns.rolling(window=win, min_periods=max(lags * 2 + 1, 12)).corr(returns.shift(lags))
    result.name = "autocorrelation"
    return result


def gs_partial_autocorrelation_wrapper(
    close: pd.Series, lags: int = 5, window: int = 60
) -> pd.Series:
    """Vectorized PIT-safe rolling lagged autocorrelation."""
    returns = close.pct_change(fill_method=None)
    win = max(window, lags * 3 + 2)
    result = returns.rolling(window=win, min_periods=max(lags * 2 + 1, 12)).corr(returns.shift(lags))
    result.name = "partial_autocorrelation"
    return result



# ── PIT-safe rolling wrappers (fix lookahead scalar broadcast) ──────────

def gs_cagr_rolling_wrapper(
    close: pd.Series, window: int = 120, annualization_factor: int = 252
) -> pd.Series:
    """PIT-safe rolling CAGR over trailing `window` trading days."""
    prev = close.shift(window)
    ratio = close / prev.replace(0, np.nan)
    return ratio.where(ratio > 0).pow(annualization_factor / float(window)) - 1.0


def gs_max_drawdown_rolling_wrapper(close: pd.Series, window: int = 120) -> pd.Series:
    """PIT-safe rolling maximum drawdown over trailing `window` trading days."""
    def _mdd(arr: np.ndarray) -> float:
        if len(arr) < 2 or np.isnan(arr).any():
            return np.nan
        cmax = np.maximum.accumulate(arr)
        if np.any(cmax <= 0):
            return np.nan
        return float(np.min((arr - cmax) / cmax))
    return close.rolling(window=window, min_periods=min(20, window)).apply(_mdd, raw=True)


def gs_calmar_rolling_wrapper(
    close: pd.Series, window: int = 120, annualization_factor: int = 252
) -> pd.Series:
    """PIT-safe rolling Calmar ratio = rolling CAGR / |rolling MaxDD|."""
    cagr = gs_cagr_rolling_wrapper(close, window=window, annualization_factor=annualization_factor)
    mdd = gs_max_drawdown_rolling_wrapper(close, window=window)
    return cagr / mdd.replace(0.0, np.nan)


def gs_mar_rolling_wrapper(
    close: pd.Series, window: int = 120, annualization_factor: int = 252
) -> pd.Series:
    """PIT-safe rolling MAR ratio."""
    return gs_calmar_rolling_wrapper(close, window=window, annualization_factor=annualization_factor)


def gs_drawdown_series_rolling_wrapper(close: pd.Series, window: int = 120) -> pd.Series:
    """PIT-safe trailing-window drawdown from rolling peak (start-date invariant)."""
    peak = close.rolling(window=window, min_periods=1).max()
    return (close - peak) / peak.replace(0.0, np.nan)


def gs_drawdown_duration_rolling_wrapper(close: pd.Series, window: int = 120) -> pd.Series:
    """PIT-safe rolling max drawdown duration (days) within trailing `window`."""
    def _dd_dur(arr: np.ndarray) -> float:
        if len(arr) < 2 or np.isnan(arr).any():
            return np.nan
        cmax = np.maximum.accumulate(arr)
        dd = arr - cmax
        best = 0
        cur = 0
        for v in dd:
            if v < 0:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
        return float(best)
    return close.rolling(window=window, min_periods=min(20, window)).apply(_dd_dur, raw=True)


def gs_average_drawdown_rolling_wrapper(close: pd.Series, window: int = 120) -> pd.Series:
    """PIT-safe rolling average drawdown depth within trailing `window`."""
    def _avg_dd(arr: np.ndarray) -> float:
        if len(arr) < 2 or np.isnan(arr).any():
            return np.nan
        cmax = np.maximum.accumulate(arr)
        if np.any(cmax <= 0):
            return np.nan
        dd = (arr - cmax) / cmax
        neg = dd[dd < 0]
        return float(np.mean(neg)) if len(neg) > 0 else 0.0
    return close.rolling(window=window, min_periods=min(20, window)).apply(_avg_dd, raw=True)


def gs_average_recovery_time_rolling_wrapper(close: pd.Series, window: int = 120) -> pd.Series:
    """PIT-safe rolling average recovery time (days) within trailing `window`."""
    def _avg_rec(arr: np.ndarray) -> float:
        if len(arr) < 2 or np.isnan(arr).any():
            return np.nan
        rec = []
        in_dd = False
        start_i = 0
        peak = arr[0]
        for i, px in enumerate(arr):
            if px > peak:
                peak = px
            if px < peak:
                if not in_dd:
                    in_dd = True
                    start_i = i
            else:
                if in_dd:
                    rec.append(i - start_i)
                    in_dd = False
        return float(np.mean(rec)) if rec else 0.0
    return close.rolling(window=window, min_periods=min(20, window)).apply(_avg_rec, raw=True)


def gs_cumulative_returns_rolling_wrapper(close: pd.Series, window: int = 252) -> pd.Series:
    """PIT-safe rolling cumulative return over trailing `window` trading days (start-date invariant)."""
    return close / close.shift(window).replace(0.0, np.nan) - 1.0


# ── 风险度量 ────────────────────────────────────────────────────

FactorRegistry.register(
    "gs_sharpe_ratio",
    gs_sharpe_wrapper,
    inputs=["close"],
    category="gs_quant",
    description="夏普比率",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. 超额收益：r_excess = r - r_f，其中 r_f 为无风险利率（日度）\n"
        "3. 夏普比率 = mean(r_excess) / std(r) × sqrt(252)\n"
        "经济含义：衡量单位总风险所获得的超额回报，值越大表示风险调整后收益越好\n"
        "符号处理/解读：正值表示正超额收益，负值表示收益不足以补偿风险；通常大于1为可接受，大于2为优秀\n"
        "缺失处理：收益率数据不足时返回NaN，returns为空时返回空Series\n"
        "使用场景/局限：用于基金/策略绩效评估，假设收益率正态分布，对极端值敏感\n"
    ),
)

FactorRegistry.register(
    "gs_sortino_ratio",
    gs_sortino_wrapper,
    inputs=["close"],
    category="gs_quant",
    description="索提诺比率",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. 下行偏差 = sqrt(mean(min(r - threshold, 0)^2))，仅考虑低于阈值（默认0）的收益\n"
        "3. 索提诺比率 = mean(r - r_f) / 下行偏差 × sqrt(252)\n"
        "经济含义：衡量单位下行风险所获得的超额回报，优于夏普比率（不惩罚上行波动）\n"
        "符号处理/解读：正值表示正超额收益，值越大越好\n"
        "缺失处理：收益率数据不足时返回NaN\n"
        "使用场景/局限：用于评估不对称风险厌恶型投资者的策略绩效\n"
    ),
)

FactorRegistry.register(
    "gs_calmar_ratio",
    gs_calmar_rolling_wrapper,
    inputs=["close"],
    category="gs_quant",
    description="Calmar 比率",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. 年化收益率 = mean(r) × 252\n"
        "3. 最大回撤 = max(peak - trough) / peak，peak为历史最高点\n"
        "4. Calmar比率 = 年化收益率 / 最大回撤\n"
        "经济含义：衡量单位最大回撤风险所获得的收益\n"
        "符号处理/解读：值越大表示风险调整收益越好\n"
        "缺失处理：数据不足时返回NaN\n"
        "使用场景/局限：适用于关注最大回撤的风险管理场景\n"
    ),
)

FactorRegistry.register(
    "gs_mar_ratio",
    gs_mar_rolling_wrapper,
    inputs=["close"],
    category="gs_quant",
    description="MAR 比率",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. CAGR = (EndValue/StartValue)^(252/n) - 1，n为交易日天数\n"
        "3. 最大回撤 = max(peak - trough) / peak\n"
        "4. MAR比率 = CAGR / 最大回撤\n"
        "经济含义：与Calmar类似，衡量增长与回撤的权衡\n"
        "符号处理/解读：值越大越好\n"
        "缺失处理：数据不足时返回NaN\n"
        "使用场景/局限：适合长期投资策略评估\n"
    ),
)

FactorRegistry.register(
    "gs_omega_ratio",
    gs_omega_wrapper,
    inputs=["close"],
    category="gs_quant",
    description="Omega 比率",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. Omega = ∫(threshold - r)⁺dF(r) / ∫(r - threshold)⁺dF(r)\n"
        "   其中 threshold 为阈值（默认0），(x)⁺ = max(x, 0)\n"
        "3. 等价于：Omega = P(r ≥ threshold) × E[max(r - threshold, 0)] / P(r < threshold) × E[max(threshold - r, 0)]\n"
        "经济含义：全面考虑收益率分布特征，不假设正态分布，衡量盈亏比\n"
        "符号处理/解读：值大于1表示正期望收益，越大越好\n"
        "缺失处理：收益率数据不足时返回NaN\n"
        "使用场景/局限：适用于非正态分布的收益评估，高阶矩敏感\n"
    ),
)

FactorRegistry.register(
    "gs_max_drawdown",
    gs_max_drawdown_rolling_wrapper,
    inputs=["close"],
    category="gs_quant",
    description="最大回撤",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 净值序列：NAV = Close / Close[0]\n"
        "2. 峰值：peak = max(NAV[0:t]) for t in [0, T]\n"
        "3. 回撤：drawdown = (peak - NAV) / peak\n"
        "4. 最大回撤 = max(drawdown)\n"
        "经济含义：衡量策略可能遭受的最大损失幅度\n"
        "符号处理/解读：负值表示回撤幅度，绝对值越大损失越大\n"
        "缺失处理：数据不足时返回NaN\n"
        "使用场景/局限：风险评估核心指标，但不考虑回撤持续时间\n"
    ),
)

FactorRegistry.register(
    "gs_cagr",
    gs_cagr_rolling_wrapper,
    inputs=["close"],
    category="gs_quant",
    description="复合年化增长率",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. 累计收益 = Π(1+rᵢ) - 1\n"
        "3. CAGR = (1 + 累计收益)^(252/n) - 1，n为总交易日数\n"
        "经济含义：复合年化增长率，反映投资的逐年平滑增长率\n"
        "符号处理/解读：正值表示增长，负值表示衰减\n"
        "缺失处理：数据不足时返回NaN\n"
        "使用场景/局限：用于比较不同期限的投资收益\n"
    ),
)

# ── VaR / ES ────────────────────────────────────────────────────

FactorRegistry.register(
    "gs_var_historical",
    gs_var_wrapper,
    inputs=["close"],
    category="gs_quant",
    description="历史法 VaR",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. VaR_α = percentile(r, 1-α)，在α置信水平下（如95%）\n"
        "3. VaR表示在1-α概率下，损失不会超过|VaR|\n"
        "经济含义：在给定置信水平下，未来一定时期内可能的最大损失\n"
        "符号处理/解读：负值表示损失，数值越小风险越大\n"
        "缺失处理：收益率数据不足时返回NaN\n"
        "使用场景/局限：假设历史分布在未来重现，对尾部风险估计可能不足\n"
    ),
)

FactorRegistry.register(
    "gs_es_historical",
    gs_es_wrapper,
    inputs=["close"],
    category="gs_quant",
    description="历史法 Expected Shortfall",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. VaR_α = percentile(r, 1-α)\n"
        "3. ES = mean(r | r < VaR_α)，尾部收益率的均值\n"
        "经济含义：预期亏损，衡量极端情况下的平均损失程度\n"
        "符号处理/解读：负值表示平均损失，数值越小尾部风险越大\n"
        "缺失处理：收益率数据不足时返回NaN\n"
        "使用场景/局限：比VaR更稳健的尾部风险度量，但同样依赖历史分布假设\n"
    ),
)

# ── 波动率 ──────────────────────────────────────────────────────

FactorRegistry.register(
    "gs_volatility",
    gs.gs_volatility,
    inputs=["close"],
    params={"window": 20},
    category="gs_quant",
    description="波动率序列",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. 滚动窗口内标准差：σ = std(r[ t-window : t ])\n"
        "3. 年化波动率 = σ × sqrt(252)\n"
        "经济含义：衡量资产价格变动的离散程度，即风险水平\n"
        "符号处理/解读：非负值，越大表示波动越剧烈\n"
        "缺失处理：窗口内数据不足时返回NaN\n"
        "使用场景/局限：基础风险度量指标，用于风险预算和资产配置\n"
    ),
)


def gs_downside_deviation_wrapper(
    close: pd.Series, threshold: float = 0.0, window: int = 20
) -> pd.Series:
    return gs.gs_downside_deviation(
        close.pct_change(fill_method=None).dropna(), threshold, window
    )


FactorRegistry.register(
    "gs_downside_deviation",
    gs_downside_deviation_wrapper,
    inputs=["close"],
    params={"window": 20},
    category="gs_quant",
    description="下行偏差序列",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. 下行偏差 = sqrt(mean(min(r - threshold, 0)^2))，仅考虑低于阈值（默认0）的收益\n"
        "3. 年化下行偏差 = 下行偏差 × sqrt(252)\n"
        "经济含义：衡量下行风险，只惩罚亏损方向的波动\n"
        "符号处理/解读：非负值，越大表示下行风险越大\n"
        "缺失处理：窗口内数据不足时返回NaN\n"
        "使用场景/局限：用于构建下行风险指标（如Sortino比率）\n"
    ),
)

# ── 时序滚动指标 ────────────────────────────────────────────────


def gs_rolling_sharpe_wrapper(
    close: pd.Series,
    window: int = 60,
    risk_free_rate: float = 0.02,
    annualization_factor: int = 252,
) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()

    # Use rolling apply to compute Sharpe ratio for each window
    def compute_sharpe(x):
        return gs.gs_sharpe_ratio(pd.Series(x), risk_free_rate, annualization_factor)

    return returns.rolling(window=window).apply(compute_sharpe, raw=True)


def gs_rolling_sortino_wrapper(
    close: pd.Series,
    window: int = 60,
    risk_free_rate: float = 0.02,
    annualization_factor: int = 252,
) -> pd.Series:
    returns = close.pct_change(fill_method=None).dropna()

    # Use rolling apply to compute Sortino ratio for each window
    def compute_sortino(x):
        return gs.gs_sortino_ratio(pd.Series(x), risk_free_rate, annualization_factor)

    return returns.rolling(window=window).apply(compute_sortino, raw=True)


FactorRegistry.register(
    "gs_rolling_sharpe",
    gs_rolling_sharpe_wrapper,
    inputs=["close"],
    params={"window": 60},
    category="gs_quant",
    description="滚动 Sharpe",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. 滚动窗口内：Sharpe = mean(r[t-window:t]) / std(r[t-window:t]) × sqrt(252)\n"
        "3. 每个时点计算对应窗口期内的夏普比率\n"
        "经济含义：观察夏普比率随时间变化的情况\n"
        "符号处理/解读：正值表示正超额收益，越大越好\n"
        "缺失处理：窗口内数据不足时返回NaN\n"
        "使用场景/局限：用于分析策略风险调整收益的时序稳定性\n"
    ),
)

FactorRegistry.register(
    "gs_rolling_sortino",
    gs_rolling_sortino_wrapper,
    inputs=["close"],
    params={"window": 60},
    category="gs_quant",
    description="滚动 Sortino",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. 滚动窗口内下行偏差 = sqrt(mean(min(r - threshold, 0)^2))\n"
        "3. Sortino = mean(r) / 下行偏差 × sqrt(252)\n"
        "经济含义：观察下行风险调整收益随时间的变化\n"
        "符号处理/解读：正值表示正超额收益\n"
        "缺失处理：窗口内数据不足时返回NaN\n"
        "使用场景/局限：用于分析策略下行风险调整收益的时序稳定性\n"
    ),
)


@FactorRegistry.register("gs_rolling_sharpe", aliases=[])
class GSRollingSharpeFactor(FactorBase):
    name = "gs_rolling_sharpe"
    category = "gs_quant"
    description = "滚动 Sharpe"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. 滚动窗口内：Sharpe = mean(r[t-window:t]) / std(r[t-window:t]) × sqrt(252)\n"
        "3. 每个时点计算对应窗口期内的夏普比率\n"
        "经济含义：观察夏普比率随时间变化的情况\n"
        "符号处理/解读：正值表示正超额收益，越大越好\n"
        "缺失处理：窗口内数据不足时返回NaN\n"
        "使用场景/局限：用于分析策略风险调整收益的时序稳定性\n"
    )
    min_history = 60

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        from analysis_v2.core.config import WARMUP_MARGIN

        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        params = {"window": 60, "risk_free_rate": 0.02, "annualization_factor": 252}
        params.update({k: v for k, v in kwargs.items() if k in params})
        return gs_rolling_sharpe_wrapper(df["close"], **params)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
        from analysis_v2.indicators.kernels.group_rolling import (
            pct_change as _rpct,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_mean as _rm,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_std as _rs,
        )

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )

        window = kwargs.get("window", 60)
        risk_free_rate = kwargs.get("risk_free_rate", 0.02)
        annualization_factor = kwargs.get("annualization_factor", 252)
        rf_daily = risk_free_rate / annualization_factor

        ret = np.asarray(_rpct(ctx.close, ctx.gl, 1), dtype=float)
        mean_ret = _rm(ret, ctx.gl, window, max(1, window // 2))
        std_ret = _rs(ret, ctx.gl, window, 2)
        result = np.where(
            std_ret != 0,
            (mean_ret - rf_daily) / std_ret * np.sqrt(annualization_factor),
            0.0,
        )

        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("gs_rolling_sortino", aliases=[])
class GSRollingSortinoFactor(FactorBase):
    name = "gs_rolling_sortino"
    category = "gs_quant"
    description = "滚动 Sortino"
    detail = (
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. 滚动窗口内下行偏差 = sqrt(mean(min(r - threshold, 0)^2))\n"
        "3. Sortino = mean(r) / 下行偏差 × sqrt(252)\n"
        "经济含义：观察下行风险调整收益随时间的变化\n"
        "符号处理/解读：正值表示正超额收益\n"
        "缺失处理：窗口内数据不足时返回NaN\n"
        "使用场景/局限：用于分析策略下行风险调整收益的时序稳定性\n"
    )
    min_history = 60

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        from analysis_v2.core.config import WARMUP_MARGIN

        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        params = {"window": 60, "risk_free_rate": 0.02, "annualization_factor": 252}
        params.update({k: v for k, v in kwargs.items() if k in params})
        return gs_rolling_sortino_wrapper(df["close"], **params)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
        from analysis_v2.indicators.kernels.group_rolling import (
            pct_change as _rpct,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_mean as _rm,
        )

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )

        window = kwargs.get("window", 60)
        risk_free_rate = kwargs.get("risk_free_rate", 0.02)
        annualization_factor = kwargs.get("annualization_factor", 252)
        rf_daily = risk_free_rate / annualization_factor

        ret = np.asarray(_rpct(ctx.close, ctx.gl, 1), dtype=float)
        mean_ret = _rm(ret, ctx.gl, window, max(1, window // 2))
        down_ret = np.where(ret < 0, ret, 0.0)
        down_std = np.sqrt(_rm(down_ret**2, ctx.gl, window, 2))
        result = np.where(
            down_std != 0,
            (mean_ret - rf_daily) / down_std * np.sqrt(annualization_factor),
            0.0,
        )

        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ── 回撤分析 ────────────────────────────────────────────────────

FactorRegistry.register(
    "gs_drawdown_series",
    gs_drawdown_series_rolling_wrapper,
    inputs=["close"],
    category="gs_quant",
    description="回撤序列",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 净值序列：NAV = Close / Close[0]\n"
        "2. 滚动峰值：peak[t] = max(NAV[0:t])\n"
        "3. 回撤序列：drawdown[t] = (peak[t] - NAV[t]) / peak[t]\n"
        "经济含义：展示资产从历史高点下跌的幅度随时间的变化\n"
        "符号处理/解读：负值，0表示创历史新高，绝对值越大回撤越深\n"
        "缺失处理：数据不足时返回NaN\n"
        "使用场景/局限：用于回撤分析和风险监控\n"
    ),
)

FactorRegistry.register(
    "gs_drawdown_duration",
    gs_drawdown_duration_rolling_wrapper,
    inputs=["close"],
    category="gs_quant",
    description="最长回撤时长",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 回撤序列：drawdown[t] = (peak[t] - NAV[t]) / peak[t]\n"
        "2. 识别回撤区间：drawdown < 0 的连续区间\n"
        "3. 回撤时长：从峰值到恢复前高的交易日天数\n"
        "4. 最长回撤时长 = max(所有回撤区间的时长)\n"
        "经济含义：衡量资产处于亏损状态的最长持续时间\n"
        "符号处理/解读：非负整数，值越大表示恢复能力越差\n"
        "缺失处理：数据不足时返回NaN\n"
        "使用场景/局限：用于流动性风险和策略恢复能力评估\n"
    ),
)

FactorRegistry.register(
    "gs_average_drawdown",
    gs_average_drawdown_rolling_wrapper,
    inputs=["close"],
    category="gs_quant",
    description="平均回撤深度",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 回撤序列：drawdown[t] = (peak[t] - NAV[t]) / peak[t]\n"
        "2. 识别回撤事件：drawdown < 0 的连续区间\n"
        "3. 每次回撤深度：区间内drawdown的最小值\n"
        "4. 平均回撤深度 = mean(所有回撤深度的绝对值)\n"
        "经济含义：衡量资产在回撤期间的平均损失幅度\n"
        "符号处理/解读：负值，绝对值越大平均回撤越深\n"
        "缺失处理：数据不足时返回NaN\n"
        "使用场景/局限：用于评估策略的典型亏损程度\n"
    ),
)

FactorRegistry.register(
    "gs_average_recovery_time",
    gs_average_recovery_time_rolling_wrapper,
    inputs=["close"],
    category="gs_quant",
    description="平均恢复时间",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 回撤区间：drawdown < 0 的连续区间\n"
        "2. 恢复时间：从回撤谷值恢复到前高所用的天数\n"
        "3. 平均恢复时间 = mean(所有回撤区间的恢复时间)\n"
        "经济含义：衡量资产从亏损中恢复的平均天数\n"
        "符号处理/解读：非负值，越大表示恢复越慢\n"
        "缺失处理：数据不足时返回NaN\n"
        "使用场景/局限：用于评估策略的资金效率和停损优化\n"
    ),
)

# ── 统计分析 ────────────────────────────────────────────────────

FactorRegistry.register(
    "gs_skewness",
    gs_skewness_wrapper,
    inputs=["close"],
    category="gs_quant",
    description="偏度",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. 偏度 = mean((r - mean(r))^3) / std(r)^3\n"
        "3. 衡量收益率分布的不对称性\n"
        "经济含义：正偏表示尾部在右侧（偶有大幅正收益），负偏相反\n"
        "符号处理/解读：正值右偏，负值左偏，0为对称\n"
        "缺失处理：数据不足时返回NaN\n"
        "使用场景/局限：用于评估收益分布形态，辅助风险判断\n"
    ),
)

FactorRegistry.register(
    "gs_kurtosis",
    gs_kurtosis_wrapper,
    inputs=["close"],
    category="gs_quant",
    description="峰度",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. 峰度 = mean((r - mean(r))^4) / std(r)^4\n"
        "3. 衡量收益率分布的尾部厚度\n"
        "经济含义：高峰度意味着极端值出现概率高于正态分布\n"
        "符号处理/解读：值越大尾部越厚，正态分布峰度为3\n"
        "缺失处理：数据不足时返回NaN\n"
        "使用场景/局限：用于识别极端风险和高频异常波动\n"
    ),
)

FactorRegistry.register(
    "gs_excess_kurtosis",
    gs_excess_kurtosis_wrapper,
    inputs=["close"],
    category="gs_quant",
    description="超额峰度",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. 峰度 = mean((r - mean(r))^4) / std(r)^4\n"
        "3. 超额峰度 = 峰度 - 3（正态分布峰度为3）\n"
        "经济含义：正超额峰度表示肥尾分布，极端风险更高\n"
        "符号处理/解读：正值肥尾，负值瘦尾\n"
        "缺失处理：数据不足时返回NaN\n"
        "使用场景/局限：用于极值风险管理和尾部风险测度\n"
    ),
)

FactorRegistry.register(
    "gs_autocorrelation",
    gs_autocorrelation_wrapper,
    inputs=["close"],
    params={"lags": 5},
    category="gs_quant",
    description="自相关",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. 自相关系数：ACF(lag) = Cov(r[t], r[t-lag]) / Var(r)\n"
        "3. 使用指定滞后期数（默认5）计算\n"
        "经济含义：衡量收益率序列的动量/反转效应\n"
        "符号处理/解读：正值表示动量，负值表示反转，0表示随机\n"
        "缺失处理：窗口内数据不足时返回NaN\n"
        "使用场景/局限：用于市场有效性和趋势分析\n"
    ),
)

FactorRegistry.register(
    "gs_partial_autocorrelation",
    gs_partial_autocorrelation_wrapper,
    inputs=["close"],
    params={"lags": 5},
    category="gs_quant",
    description="偏自相关",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. 偏自相关：PACF(lag) = Cov(r[t], r[t-lag] | r[t-1], ..., r[t-lag+1]) / Var(r[t] | r[t-1], ..., r[t-lag+1])\n"
        "3. 使用Yule-Walker或类似方法估计，排除中间滞后项的间接影响\n"
        "经济含义：衡量在控制其他滞后影响后，特定滞后期收益率的直接相关性\n"
        "符号处理/解读：正值表示直接动量效应\n"
        "缺失处理：statsmodels不可用时回退到普通自相关\n"
        "使用场景/局限：用于时间序列建模（ARIMA定阶）\n"
    ),
)

# ── 收益序列 ────────────────────────────────────────────────────

FactorRegistry.register(
    "gs_cumulative_returns",
    gs_cumulative_returns_rolling_wrapper,
    inputs=["close"],
    category="gs_quant",
    description="累计收益率",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. 累计收益 = Π(1+rᵢ) - 1 = cumprod(1 + r) - 1\n"
        "3. 等价于：累计收益 = (Close - Close[0]) / Close[0]\n"
        "经济含义：从起始日至今的累计总收益率\n"
        "符号处理/解读：正值表示累计盈利，负值表示累计亏损\n"
        "缺失处理：数据不足时返回NaN\n"
        "使用场景/局限：用于展示资产的历史增长曲线\n"
    ),
)

FactorRegistry.register(
    "gs_rolling_returns",
    gs.gs_rolling_returns,
    inputs=["close"],
    params={"window": 20},
    category="gs_quant",
    description="滚动收益率",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. 滚动窗口收益 = Π(1+r[t-window:t]) - 1\n"
        "3. 年化滚动收益 = (1 + 窗口收益)^(252/window) - 1\n"
        "经济含义：观察不同时间段内的滚动收益变化\n"
        "符号处理/解读：正值表示区间盈利\n"
        "缺失处理：窗口内数据不足时返回NaN\n"
        "使用场景/局限：用于分析策略收益的时序稳定性和周期性\n"
    ),
)

FactorRegistry.register(
    "gs_rolling_volatility",
    gs.gs_rolling_volatility,
    inputs=["close"],
    params={"window": 20},
    category="gs_quant",
    description="滚动波动率",
    detail=(
        "数据来源：从 self.data_source 获取日线行情数据\n"
        "构造/计算方法：\n"
        "1. 收益率：r = Close/Close.shift(1) - 1\n"
        "2. 滚动窗口内标准差：σ = std(r[t-window:t])\n"
        "3. 年化波动率 = σ × sqrt(252)\n"
        "经济含义：观察资产风险水平随时间的变化\n"
        "符号处理/解读：非负值\n"
        "缺失处理：窗口内数据不足时返回NaN\n"
        "使用场景/局限：用于动态风险监控和波动率择时\n"
    ),
)
