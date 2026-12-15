"""
股票网络中心度因子

基于华西证券（2021.03）《股票网络与网络中心度因子研究》：
- SCC: 空间中心度（Spatial Centrality Centrality）
- TCC: 时间中心度（Temporal Centrality Centrality）
- CC:  综合中心度（Composite Centrality）
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

_SCC_WINDOW = 60


def _calc_scc(returns: np.ndarray) -> np.ndarray:
    """SCC = 1 / (2 * (1 - mean_pairwise_corr))

    returns: (window, n_stocks) array
    returns: (n_stocks,) array
    """
    arr = np.nan_to_num(returns, nan=0.0, posinf=0.0, neginf=0.0)
    std = arr.std(axis=0)
    valid = std > 1e-12
    n = arr.shape[1]
    out = np.full(n, np.nan, dtype=float)
    if valid.sum() < 2:
        return out
    sub = arr[:, valid]
    corr = np.corrcoef(sub, rowvar=False)
    m = corr.shape[0]
    sum_corr = np.nansum(corr, axis=1) - np.nan_to_num(np.diag(corr), nan=1.0)
    p_bar = sum_corr / max(m - 1, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[valid] = 1.0 / (2.0 * np.maximum(1.0 - p_bar, 1e-6))
    return out


def _calc_tcc(returns: np.ndarray) -> np.ndarray:
    """TCC = 1 / E[z²]  where z = (r - r_market) / σ_market

    returns: (window, n_stocks) array
    returns: (n_stocks,) array
    """
    arr = np.nan_to_num(returns)
    r_m = np.mean(arr, axis=1, keepdims=True)
    sigma_m = np.std(arr, axis=1, keepdims=True)
    z = (arr - r_m) / np.maximum(sigma_m, 1e-12)
    e_z_sq = np.nanmean(np.square(z), axis=0)
    return 1.0 / np.maximum(e_z_sq, 1e-12)


class NetworkCentralityBase(FactorBase):
    """Base for cross-sectional network centrality factors.

    compute_batch reads returns for the full universe over a 60d window,
    computes the correlation matrix once, then derives all factor values.
    """

    category = "network"
    cross_sectional = True
    phase = 1
    min_history = _SCC_WINDOW + 5
    error_policy = "tolerant"

    def _get_returns(
        self, symbols: list[str], end_date: str | None, start_date: str | None
    ) -> pd.DataFrame | None:
        from analysis_v2.data.context import DataSourceContext

        close = None
        ds = DataSourceContext.get_data_source()
        if ds is not None and hasattr(ds, "get_market_panels"):
            try:
                mp = ds.get_market_panels(start=start_date, end=end_date, columns=["close"])
                if isinstance(mp, dict) and mp.get("close") is not None and not mp["close"].empty:
                    close = mp["close"]
            except Exception:
                close = None
        if close is None or close.empty:
            from analysis_v2.core import FactorCache

            cache = FactorCache()
            ohlcv = cache.load_market_panel(start_date, end_date)
            close = ohlcv.get("close")
        if close is None or close.empty:
            return None
        symbols_present = [s for s in symbols if s in close.columns]
        if not symbols_present:
            return None
        # rolling returns at default _SCC_WINDOW
        ret = close[symbols_present].pct_change()
        # drop first NaN row
        ret = ret.iloc[1:]
        if start_date:
            ret = ret.loc[ret.index >= pd.Timestamp(start_date)]
        return ret

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def _compute_factor(self, returns_window: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _compute_degree(self, returns_window: np.ndarray) -> np.ndarray | None:
        return None

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        returns = self._get_returns(symbols, end_date, start_date)
        if returns is None or returns.empty:
            return pd.DataFrame()
        syms = returns.columns.tolist()
        arr = returns.values.astype(float)
        n_dates = arr.shape[0]

        if n_dates < _SCC_WINDOW:
            return pd.DataFrame(np.nan, index=returns.index, columns=syms)

        result_rows = []
        result_index = []
        for t in range(_SCC_WINDOW, n_dates + 1):
            window = arr[t - _SCC_WINDOW : t, :]
            try:
                vals = self._compute_factor(window.T)
                # degree info is returned alongside if applicable
                if isinstance(vals, tuple):
                    vals, degree_vals = vals
                else:
                    degree_vals = None
            except Exception:
                vals = np.full(len(syms), np.nan)
                degree_vals = None

            if vals.shape != (len(syms),):
                vals = np.full(len(syms), np.nan)

            if degree_vals is not None:
                # blend: multiply factor by log(1+degree) to weight by connectivity
                vals = vals * np.log1p(degree_vals)

            result_rows.append(vals)
            result_index.append(returns.index[t - 1])

        return pd.DataFrame(
            result_rows, index=pd.DatetimeIndex(result_index), columns=syms
        )


@FactorRegistry.register("network_scc", aliases=["SCC"])
class NetworkSCCFactor(NetworkCentralityBase):
    """空间中心度 — SCC = 1 / (2*(1-mean_pairwise_corr))

    60d回测窗口，基于Pearson相关系数衡量股票在网络中与其他股票的关联度。
    SCC值越大 → 越中心（与其他股票相关性越强）。
    """

    name = "network_scc"
    description = "空间网络中心度因子（60d Pearson相关系数距离）"
    detail = (
        "数据来源：FactorCache.load_market_panel -> close.pct_change()\n"
        "窗口：60个交易日\n"
        "算法：1 / (2*(1-mean_pairwise_corr))\n"
        "见华西证券研报公式2.2-2.3\n"
        "经济含义：股票在网络空间维度上的中心程度\n"
    )

    def _compute_factor(self, returns_window: np.ndarray) -> np.ndarray | tuple:
        return _calc_scc(returns_window)


@FactorRegistry.register("network_tcc", aliases=["TCC"])
class NetworkTCCFactor(NetworkCentralityBase):
    """时间中心度 — TCC = 1 / E[z²]

    其中z = (r - r_market) / σ_market，衡量收益率偏离市场的时间稳定性。
    TCC值越大 → 收益率越稳定（偏离市场的波动越小）。
    """

    name = "network_tcc"
    description = "时间网络中心度因子（60d 市场偏离稳定性）"
    detail = (
        "数据来源：FactorCache.load_market_panel -> close.pct_change()\n"
        "窗口：60个交易日\n"
        "算法：1 / E[z²], z =标准化市场偏离\n"
        "见华西证券研报公式2.5-2.6\n"
        "经济含义：股票收益率随时间的稳定性\n"
    )

    def _compute_factor(self, returns_window: np.ndarray) -> np.ndarray | tuple:
        return _calc_tcc(returns_window)


@FactorRegistry.register("network_cc", aliases=["CC"])
class NetworkCCFactor(NetworkCentralityBase):
    """综合中心度 — CC = 0.5*SCC + 0.5*TCC"""

    name = "network_cc"
    description = "综合网络中心度因子（0.5*SCC + 0.5*TCC）"
    detail = (
        "数据来源：依赖 SCC 和 TCC 的中间结果\n"
        "算法：CC_i = 0.5 * norm(SCC_i) + 0.5 * norm(TCC_i)\n"
        "其中 norm(x) = (x-mean)/std 做横截面标准化\n"
        "经济含义：综合衡量股票在空间和时间维度的网络中心度\n"
        "SCC权重0.5，TCC权重0.5\n"
    )

    def _compute_factor(self, returns_window: np.ndarray) -> np.ndarray | tuple:
        scc = _calc_scc(returns_window)
        tcc = _calc_tcc(returns_window)
        # cross-sectional standardize both
        scc_z = (scc - np.nanmean(scc)) / np.maximum(np.nanstd(scc), 1e-12)
        tcc_z = (tcc - np.nanmean(tcc)) / np.maximum(np.nanstd(tcc), 1e-12)
        return 0.5 * scc_z + 0.5 * tcc_z
