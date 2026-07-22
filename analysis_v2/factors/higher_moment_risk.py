"""高阶矩风险因子 — 协偏度 / 下行beta / 特质偏度

覆盖 docs/factors/economic_completeness_audit.md 中标记为 P0 的"高阶矩定价"
系统性空白。均为经典资产定价异象，仅需个股日收益 + 市场指数日收益（沪深300），
无需新数据。

因子:
    - coskewness_60: 协偏度（Harvey-Siddique 2000）
    - downside_beta_252: 下行beta（Ang-Chen-Xing 2006）
    - idiosyncratic_skewness_60: 特质偏度（Boyer-Mitton-Vorkink 2010）
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.config import WARMUP_MARGIN
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry

_BENCHMARK = "000300.SH"


def _aligned_returns(
    factor: FactorBase,
    symbol: str,
    end_date: str | None,
    need_count: int,
    index_code: str = _BENCHMARK,
) -> tuple[pd.Series, pd.Series] | None:
    """取个股与市场指数的对齐日收益率序列（复用 barra.BetaFactor 的取数方式）。"""
    df = factor.data_source.get_stock_daily(
        symbol, end_date=end_date, count=need_count, adjust="qfq"
    )
    if df.empty or "close" not in df.columns:
        return None
    stock_ret = df["close"].astype(float).pct_change(fill_method=None)
    index_df = factor.data_source.get_index_daily(
        index_code, end_date=end_date, count=need_count
    )
    if index_df.empty or "close" not in index_df.columns:
        return None
    market_ret = index_df["close"].astype(float).pct_change(fill_method=None)
    common = stock_ret.index.intersection(market_ret.index)
    if len(common) == 0:
        return None
    return stock_ret.loc[common], market_ret.loc[common]


@FactorRegistry.register(
    "coskewness_60", aliases=["COSKEWNESS_60", "协偏度", "coskewness"]
)
class Coskewness60Factor(FactorBase):
    """协偏度（Harvey-Siddique 2000）— 个股对市场收益平方的协动。"""

    name = "coskewness_60"
    category = "higher_moment"
    description = "协偏度（Harvey-Siddique 2000），60日滚动"
    min_history = 60
    detail = (
        "数据来源：get_stock_daily(close)，get_index_daily(000300.SH close)\n"
        "构造/计算方法（Harvey & Siddique 2000 标准化协偏度）：\n"
        "在60日滚动窗口内，去均值后 CS = E[ε_i·ε_m²] / (√E[ε_i²]·E[ε_m²])，\n"
        "其中 ε_i=r_i-mean(r_i)，ε_m=r_m-mean(r_m)\n"
        "经济含义：个股在市场大幅波动时的协动方向。协偏度为负的股票在市场下跌"
        "（负收益被平方放大）时更易同向下跌，投资者要求风险补偿，故低/负协偏度"
        "预期更高收益\n"
        "缺失处理：窗口不足或市场平方矩为0时返回NaN；返回时截断至请求长度"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        window = 60
        need = (count + window if count else window + 10) + WARMUP_MARGIN
        aligned = _aligned_returns(self, symbol, end_date, need)
        if aligned is None:
            return pd.Series(dtype=float)
        r_i, r_m = aligned

        def _coskew(idx_win: np.ndarray) -> float:
            # idx_win 是窗口内的整数位置，用于同时取 r_i / r_m
            xi = ri_arr[idx_win]
            xm = rm_arr[idx_win]
            xi = xi - np.nanmean(xi)
            xm = xm - np.nanmean(xm)
            denom = np.sqrt(np.nanmean(xi**2)) * np.nanmean(xm**2)
            if denom == 0 or not np.isfinite(denom):
                return np.nan
            return float(np.nanmean(xi * xm**2) / denom)

        ri_arr = r_i.to_numpy(dtype=float)
        rm_arr = r_m.to_numpy(dtype=float)
        pos = pd.Series(np.arange(len(ri_arr)), index=r_i.index)
        result = pos.rolling(window=window).apply(
            lambda w: _coskew(w.astype(int)), raw=True
        )
        return _trim_result(result, count)


@FactorRegistry.register(
    "downside_beta_252", aliases=["DOWNSIDE_BETA_252", "下行beta", "downside_beta"]
)
class DownsideBeta252Factor(FactorBase):
    """下行beta（Ang-Chen-Xing 2006）— 市场低于其均值时的条件beta。"""

    name = "downside_beta_252"
    category = "higher_moment"
    description = "下行beta（Ang-Chen-Xing 2006），252日滚动，市场收益<均值时的条件beta"
    min_history = 252
    detail = (
        "数据来源：get_stock_daily(close)，get_index_daily(000300.SH close)\n"
        "构造/计算方法（Ang-Chen-Xing 2006）：\n"
        "在252日滚动窗口内，仅取市场收益 r_m < mean(r_m) 的下行日，\n"
        "β⁻ = Cov(r_i, r_m | r_m<μ_m) / Var(r_m | r_m<μ_m)\n"
        "经济含义：股票对市场下跌的敏感度。高下行beta的股票在熊市中损失更大，"
        "投资者要求更高预期收益作为下行风险补偿\n"
        "缺失处理：下行样本<10或下行方差为0时返回NaN；返回时截断至请求长度"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        window = 252
        need = (count + window if count else window + 10) + WARMUP_MARGIN
        aligned = _aligned_returns(self, symbol, end_date, need)
        if aligned is None:
            return pd.Series(dtype=float)
        r_i, r_m = aligned
        ri_arr = r_i.to_numpy(dtype=float)
        rm_arr = r_m.to_numpy(dtype=float)

        def _dbeta(idx_win: np.ndarray) -> float:
            xi = ri_arr[idx_win]
            xm = rm_arr[idx_win]
            mask = xm < np.nanmean(xm)
            xi_d, xm_d = xi[mask], xm[mask]
            if np.sum(np.isfinite(xi_d) & np.isfinite(xm_d)) < 10:
                return np.nan
            var_m = np.nanvar(xm_d)
            if var_m == 0 or not np.isfinite(var_m):
                return np.nan
            cov = np.nanmean(
                (xi_d - np.nanmean(xi_d)) * (xm_d - np.nanmean(xm_d))
            )
            return float(cov / var_m)

        pos = pd.Series(np.arange(len(ri_arr)), index=r_i.index)
        result = pos.rolling(window=window).apply(
            lambda w: _dbeta(w.astype(int)), raw=True
        )
        return _trim_result(result, count)


@FactorRegistry.register(
    "idiosyncratic_skewness_60",
    aliases=["IDIOSYNCRATIC_SKEWNESS_60", "特质偏度", "idio_skewness"],
)
class IdiosyncraticSkewness60Factor(FactorBase):
    """特质偏度（Boyer-Mitton-Vorkink 2010）— 市场模型残差的偏度。"""

    name = "idiosyncratic_skewness_60"
    category = "higher_moment"
    description = "特质偏度（Boyer-Mitton-Vorkink 2010），60日市场模型残差偏度"
    min_history = 60
    detail = (
        "数据来源：get_stock_daily(close)，get_index_daily(000300.SH close)\n"
        "构造/计算方法（Boyer-Mitton-Vorkink 2010）：\n"
        "在60日滚动窗口内对 r_i = α + β·r_m + ε 做OLS，取残差ε的样本偏度\n"
        "（用单因子市场模型；系统 gs_ivol 的FF3残差框架为多因子版，此处用市场"
        "单因子以保持个股级可算、无需SMB/HML面板）\n"
        "经济含义：彩票型偏好——投资者为高特质正偏度（小概率大涨）支付溢价，"
        "导致高特质偏度股票未来收益偏低\n"
        "缺失处理：窗口不足或市场方差为0时返回NaN；返回时截断至请求长度"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        window = 60
        need = (count + window if count else window + 10) + WARMUP_MARGIN
        aligned = _aligned_returns(self, symbol, end_date, need)
        if aligned is None:
            return pd.Series(dtype=float)
        r_i, r_m = aligned
        ri_arr = r_i.to_numpy(dtype=float)
        rm_arr = r_m.to_numpy(dtype=float)

        def _idio_skew(idx_win: np.ndarray) -> float:
            xi = ri_arr[idx_win]
            xm = rm_arr[idx_win]
            valid = np.isfinite(xi) & np.isfinite(xm)
            if np.sum(valid) < window // 2:
                return np.nan
            xi_v, xm_v = xi[valid], xm[valid]
            var_m = np.var(xm_v)
            if var_m == 0:
                return np.nan
            beta = np.cov(xi_v, xm_v, ddof=0)[0, 1] / var_m
            alpha = np.mean(xi_v) - beta * np.mean(xm_v)
            resid = xi_v - alpha - beta * xm_v
            sd = np.std(resid)
            if sd == 0:
                return np.nan
            return float(np.mean(((resid - np.mean(resid)) / sd) ** 3))

        pos = pd.Series(np.arange(len(ri_arr)), index=r_i.index)
        result = pos.rolling(window=window).apply(
            lambda w: _idio_skew(w.astype(int)), raw=True
        )
        return _trim_result(result, count)
