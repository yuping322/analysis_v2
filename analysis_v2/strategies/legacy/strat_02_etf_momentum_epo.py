"""
多品种 ETF 动量轮动 + EPO 优化 (Strategy #2).

基于 JoinQuant 开源策略《多品种ETF动量轮动+EPO优化》:
  - 动量评分: annualized_return × R² (log-linear regression on close prices)
  - 组合优化: EPO (Expected-Prescient Optimization) 带协方差收缩

Porting notes (vs JoinQuant original):
  - 无全局状态 g.* — 所有参数在 __init__ 中配置
  - get_rank() → momentum_score() 纯函数, pandas-in/pandas-out
  - epo() 与原文 equation 7 / equation 16 完全一致
  - run_optimization → _run_epo_allocation() 使用 FactorCache 标准 API
  - BaseStrategy.generate_signals/get_weights 接口适配
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd
from scipy.linalg import solve

from analysis_v2.strategies.base import BaseStrategy

logger = logging.getLogger(__name__)


# ── 默认 ETF 池 (13 只: 商品/海外/宽基/窄基) ──────────────────────

DEFAULT_ETF_POOL: list[str] = [
    # 商品
    "518880.XSHG",  # 黄金ETF
    "159985.XSHE",  # 豆粕ETF
    # 海外
    "513100.XSHG",  # 纳指ETF
    # 宽基
    "510300.XSHG",  # 沪深300ETF
    "159915.XSHE",  # 创业板
    # 窄基
    "159992.XSHE",  # 创新药ETF
    "515700.XSHG",  # 新能车ETF
    "510150.XSHG",  # 消费ETF
    "515790.XSHG",  # 光伏ETF
    "515880.XSHG",  # 通信ETF
    "512720.XSHG",  # 计算机ETF
    "512660.XSHG",  # 军工ETF
    "159740.XSHE",  # 恒生科技ETF
]

# ── 纯函数 ─────────────────────────────────────────────────


def momentum_score(
    close_panel: pd.DataFrame,
    lookback: int = 34,
) -> pd.Series:
    """动量评分: annualized_return × R² (log-linear regression).

    Args:
        close_panel: DataFrame(date × symbol), 至少 lookback+1 行.
        lookback: 回归窗口.

    Returns:
        Series(symbol → score).
    """
    recent = close_panel.iloc[-lookback:]
    scores: dict[str, float] = {}
    for col in recent.columns:
        raw_vals = recent[col].dropna().values
        raw_vals = raw_vals[raw_vals > 0]
        if len(raw_vals) < lookback // 2:
            continue
        y = np.log(raw_vals)
        x = np.arange(len(y))
        slope, intercept = np.polyfit(x, y, 1)
        annualized_return = math.exp(max(-20.0, min(20.0, slope * 250.0))) - 1.0
        residuals = y - (slope * x + intercept)
        ss_res = np.sum(residuals**2)
        ss_tot = (len(y) - 1) * np.var(y, ddof=1)
        if ss_tot == 0:
            continue
        r_squared = 1 - ss_res / ss_tot
        scores[col] = annualized_return * r_squared

    result = pd.Series(scores, dtype=float)
    return result.sort_values(ascending=False)


def epo(
    returns: pd.DataFrame,
    signal: pd.Series | np.ndarray,
    lambda_: float = 10.0,
    method: str = "simple",
    w: float = 0.2,
    anchor: np.ndarray | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """EPO (Expected-Prescient Optimization) 带协方差收缩.

    实现原文 equation 7 (shrunk correlation) 和 equation 16 (EPO weights).

    Args:
        returns: 收益率 DataFrame(date × asset).
        signal: 预期收益率信号 (mean returns).
        lambda_: 风险厌恶系数 (越大权重越保守).
        method: ``"simple"`` (eq 16) 或 ``"anchored"`` (带锚定).
        w: 收缩强度 [0,1]; 0=不收缩, 1=完全收缩到单位阵.
        anchor: 锚定权重 (仅 ``"anchored"`` 方法使用).
        normalize: 若 True, 截断负权重并归一化到和为 1.

    Returns:
        ndarray, 资产权重 (和为 1, 若 normalize=True).

    References:
        Equation 7:  shrunk_cor = (1-w)I@corr + wI
        Equation 16: epo = (1/lambda) * inv_shrunk_cov @ signal
    """
    n = returns.shape[1]
    vcov = returns.cov().values
    corr = returns.corr().values
    I = np.eye(n)
    V = np.zeros((n, n))
    np.fill_diagonal(V, np.diag(vcov))
    std = np.sqrt(V)
    s = np.asarray(signal).flatten()
    a = np.asarray(anchor).flatten() if anchor is not None else None

    # equation 7:  shrunk correlation
    shrunk_cor = ((1 - w) * I @ corr) + (w * I)
    cov_tilde = std @ shrunk_cor @ std

    inv_shrunk_cov = solve(cov_tilde, I)

    if method == "simple":
        # equation 16
        epo_weights = (1.0 / lambda_) * inv_shrunk_cov @ s
    elif method == "anchored":
        if a is None:
            msg = "anchor required for 'anchored' method"
            raise ValueError(msg)
        # endogenous gamma (eq 10 area) with zero-signal guard
        denom_quad = float(s.T @ inv_shrunk_cov @ cov_tilde @ inv_shrunk_cov @ s)
        if denom_quad <= 1e-18:
            epo_weights = a.copy()
        else:
            gamma = np.sqrt(max(0.0, float(a.T @ cov_tilde @ a))) / np.sqrt(denom_quad)
            epo_weights = inv_shrunk_cov @ (((1 - w) * gamma * s) + (w * I @ V @ a))
    else:
        msg = f"Unknown epo method: {method!r}"
        raise ValueError(msg)

    if normalize:
        epo_weights = np.where(epo_weights < 0, 0.0, epo_weights)
        total = epo_weights.sum()
        if total > 0:
            epo_weights = epo_weights / total
        else:
            epo_weights = np.ones(n) / n

    return epo_weights


# ── Strategy 类 ────────────────────────────────────────────────


class Strat02_ETF_Momentum_EPO(BaseStrategy):
    """多品种 ETF 动量轮动 + EPO (Expected-Prescient Optimization).

    流程:
      1. 用 momentum_score() 对 ETF 池排序
      2. 选 top_k 高分 ETF
      3. 用 epo() 做组合优化 (协方差收缩 + 权重分配)

    Examples:
        >>> strat = Strat02_ETF_Momentum_EPO()
        >>> strat.top_k
        3
    """

    name = "Strat02_ETF_Momentum_EPO"
    version = "1.0.0"
    author = "JoinQuant / openhe -> analysis_v2"
    description = (
        "多品种 ETF 动量轮动 + EPO 优化 — momentum scoring + covariance shrinkage"
    )
    tags = ["etf", "momentum", "epo", "asset-allocation"]

    def __init__(
        self,
        etf_pool: list[str] | None = None,
        top_k: int = 3,
        lookback: int = 34,
        lambda_: float = 10.0,
        epo_w: float = 0.2,
        epo_method: str = "anchored",
        return_lookback: int = 120,
    ):
        self.etf_pool = etf_pool or list(DEFAULT_ETF_POOL)
        self.top_k = top_k
        self.lookback = lookback
        self.lambda_ = lambda_
        self.epo_w = epo_w
        self.epo_method = epo_method
        self.return_lookback = return_lookback

    # ── BaseStrategy interface ──────────────────────────────

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        close_panel = kwargs.get("close")
        if close_panel is not None:
            scores = momentum_score(close_panel, lookback=self.lookback)
        else:
            scores = factor

        scores = scores[scores > 0]
        if scores.empty:
            return pd.Series(
                0,
                index=factor.index if isinstance(factor, pd.Series) else self.etf_pool,
            )

        top = scores.head(self.top_k)
        return pd.Series(
            {sym: 1.0 if sym in top.index else 0.0 for sym in scores.index},
        )

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        close_panel = kwargs.get("close")
        if close_panel is None:
            return _equal_weights(signals)

        selected = signals[signals > 0].index.tolist()
        if not selected:
            return pd.Series(0.0, index=signals.index)

        matched = [s for s in selected if s in close_panel.columns]
        if len(matched) < 2:
            return _equal_weights(signals)

        prices = close_panel[matched].iloc[-self.return_lookback:]
        returns = prices.pct_change().dropna()
        if returns.empty or len(returns) < 5:
            return _equal_weights(signals)

        # inverse-variance anchor
        d = np.diag(returns.cov().values)
        safe_d = np.where(d > 1e-12, d, 1e-12)
        anchor = (1.0 / safe_d) / (1.0 / safe_d).sum()

        weights_arr = epo(
            returns=returns,
            signal=returns.mean().values,
            lambda_=self.lambda_,
            method=self.epo_method,
            w=self.epo_w,
            anchor=anchor,
        )

        weights = pd.Series(0.0, index=signals.index)
        for sym, wgt in zip(matched, weights_arr, strict=False):
            if sym in weights.index:
                weights[sym] = wgt
        return weights


# ── helpers ─────────────────────────────────────────────────


def _equal_weights(signals: pd.Series) -> pd.Series:
    selected = signals[signals > 0]
    if selected.empty:
        return pd.Series(0.0, index=signals.index)
    w = 1.0 / len(selected)
    result = pd.Series(0.0, index=signals.index)
    result[selected.index] = w
    return result
