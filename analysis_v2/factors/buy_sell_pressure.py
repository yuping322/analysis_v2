"""
Buy/Sell Pressure 因子 — 量价关系因子

基于东方证券《因子选股系列研究六十：基于量价关系度量股票的买卖压力》(20191029)，
通过价格对 VWAP 的偏离度量股票的买卖压力：
  - APB (Anomalous Price Behaviour) = (close - VWAP) / VWAP × volume_weight
  - BuyPressure = rolling_sum(positive APB) / rolling_sum(|APB|)
  - 越大 → 买入压力越强

Reference:
  - 东方证券《基于量价关系度量股票的买卖压力》(2019)
  - 源代码: QuantsPlaybook/B-因子构建类/基于量价关系度量股票的买卖压力/py/CalFunc.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry

logger = __import__("logging").getLogger(__name__)


def _rolling_vwap(close: np.ndarray, volume: np.ndarray, window: int) -> np.ndarray:
    """滚动 VWAP: sum(close × volume) / sum(volume)。

    输出对齐窗口最后一个时点，长度与输入相同（前 window-1 个为 NaN）。
    """
    n = len(close)
    out = np.full(n, np.nan)
    if n < window:
        return out
    # 用 cumsum 加速
    cv = volume.cumsum()
    cpv = (close * volume).cumsum()
    # 窗口 [i-window+1, i] 的 VWAP
    for i in range(window - 1, n):
        v_sum = cv[i] - (cv[i - window] if i - window >= 0 else 0.0)
        if v_sum <= 0 or not np.isfinite(v_sum):
            continue
        pv_sum = cpv[i] - (cpv[i - window] if i - window >= 0 else 0.0)
        out[i] = pv_sum / v_sum
    return out


def _apb_series(
    close: np.ndarray, volume: np.ndarray, vwap_window: int
) -> np.ndarray:
    """APB = (close - VWAP_vwap_window) / VWAP_vwap_window。

    用滚动 VWAP 作为基准。
    """
    vwap = _rolling_vwap(close, volume, vwap_window)
    with np.errstate(divide="ignore", invalid="ignore"):
        apb = np.where(vwap > 0, (close - vwap) / vwap, np.nan)
    return apb


def _buy_pressure(apb: np.ndarray, window: int) -> np.ndarray:
    """BuyPressure = rolling_sum(positive_apb) / rolling_sum(|apb|)。

    越大 → 买入压力越强（>0 表示买压主导，<0 表示卖压主导）。
    """
    n = len(apb)
    out = np.full(n, np.nan)
    if n < window:
        return out
    pos = np.where(np.isnan(apb), 0.0, np.maximum(apb, 0.0))
    abs_apb = np.where(np.isnan(apb), 0.0, np.abs(apb))
    # 滚动窗口需全有效
    valid_count_cum = (~np.isnan(apb)).cumsum()
    cum_pos = pos.cumsum()
    cum_abs = abs_apb.cumsum()
    for i in range(window - 1, n):
        v_in_window = valid_count_cum[i] - (
            valid_count_cum[i - window] if i - window >= 0 else 0
        )
        if v_in_window < window:
            continue  # 窗口存在 NaN，跳过
        pos_sum = cum_pos[i] - (cum_pos[i - window] if i - window >= 0 else 0.0)
        abs_sum = cum_abs[i] - (cum_abs[i - window] if i - window >= 0 else 0.0)
        if abs_sum <= 0 or not np.isfinite(abs_sum):
            continue
        out[i] = pos_sum / abs_sum
    return out


# ══════════════════════════════════════════════════════════════════════════════
# BuyPressure5d — 5日买卖压力
# ══════════════════════════════════════════════════════════════════════════════


@FactorRegistry.register(
    "buy_pressure_5d",
    aliases=["BUY_PRESSURE_5D", "buy_pressure_5"],
)
class BuyPressure5dFactor(FactorBase):
    """5日滚动买卖压力因子。

    APB_t = (close_t - VWAP_5d_t) / VWAP_5d_t
    BuyPressure_5d = rolling_sum(positive APB, 5) / rolling_sum(|APB|, 5)

    越大 → 近 5 日买入压力越强。
    """

    name = "buy_pressure_5d"
    category = "buy_pressure"
    description = "VWAP-based buying pressure, 5d window"
    min_history = 20
    error_policy = "tolerant"

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count or 60, 60)

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        required = {"close", "volume"}
        if not required.issubset(df.columns):
            return pd.Series(dtype=float)

        close = df["close"].astype(float).to_numpy()
        volume = df["volume"].astype(float).to_numpy()

        apb = _apb_series(close, volume, vwap_window=5)
        bp = _buy_pressure(apb, window=5)

        s = pd.Series(bp, index=df.index, name="buy_pressure_5d")
        if count is not None and len(s) > count:
            s = s.iloc[-count:]
        return s

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from ._vectorize import get_or_create_ctx

        ctx = get_or_create_ctx(
            None, symbols, end_date, start_date, self.data_source,
            self.min_history, **kwargs,
        )
        if ctx is None or ctx.daily is None or ctx.daily.empty:
            cols: dict[str, pd.Series] = {}
            for sym in symbols:
                try:
                    s = self.compute(sym, end_date=end_date, **kwargs)
                    if not s.empty:
                        cols[sym] = s
                except Exception as exc:
                    logger.debug("buy_pressure_5d %s: %s", sym, exc)
                    continue
            return pd.DataFrame(cols)

        daily = ctx.daily.sort_values(["symbol", "date"]).reset_index(drop=True)
        if not {"close", "volume"}.issubset(daily.columns):
            cols2: dict[str, pd.Series] = {}
            for sym in symbols:
                try:
                    s = self.compute(sym, end_date=end_date, **kwargs)
                    if not s.empty:
                        cols2[sym] = s
                except Exception as exc:
                    logger.debug("buy_pressure_5d %s: %s", sym, exc)
                    continue
            return pd.DataFrame(cols2)

        results: list[pd.Series] = []
        for sym, g in daily.groupby("symbol"):
            if len(g) < 20:
                continue
            try:
                g = g.sort_values("date").reset_index(drop=True)
                c = g["close"].astype(float).to_numpy()
                v = g["volume"].astype(float).to_numpy()
                apb = _apb_series(c, v, vwap_window=5)
                bp = _buy_pressure(apb, window=5)
                results.append(
                    pd.Series(bp, index=g["date"].values, name=sym)
                )
            except Exception as exc:
                logger.debug("buy_pressure_5d %s: %s", sym, exc)
                continue

        if not results:
            return pd.DataFrame()
        wide = pd.concat(results, axis=1)
        wide.index = pd.to_datetime(wide.index)
        if start_date:
            wide = wide.loc[wide.index >= pd.Timestamp(start_date)]
        return wide


# ══════════════════════════════════════════════════════════════════════════════
# BuyPressure20d — 20日买卖压力
# ══════════════════════════════════════════════════════════════════════════════


@FactorRegistry.register(
    "buy_pressure_20d",
    aliases=["BUY_PRESSURE_20D", "buy_pressure_20"],
)
class BuyPressure20dFactor(FactorBase):
    """20日滚动买卖压力因子。

    APB_t = (close_t - VWAP_20d_t) / VWAP_20d_t
    BuyPressure_20d = rolling_sum(positive APB, 20) / rolling_sum(|APB|, 20)
    """

    name = "buy_pressure_20d"
    category = "buy_pressure"
    description = "VWAP-based buying pressure, 20d window"
    min_history = 20
    error_policy = "tolerant"

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count or 80, 80)

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        required = {"close", "volume"}
        if not required.issubset(df.columns):
            return pd.Series(dtype=float)

        close = df["close"].astype(float).to_numpy()
        volume = df["volume"].astype(float).to_numpy()

        apb = _apb_series(close, volume, vwap_window=20)
        bp = _buy_pressure(apb, window=20)

        s = pd.Series(bp, index=df.index, name="buy_pressure_20d")
        if count is not None and len(s) > count:
            s = s.iloc[-count:]
        return s

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from ._vectorize import get_or_create_ctx

        ctx = get_or_create_ctx(
            None, symbols, end_date, start_date, self.data_source,
            self.min_history, **kwargs,
        )
        if ctx is None or ctx.daily is None or ctx.daily.empty:
            cols: dict[str, pd.Series] = {}
            for sym in symbols:
                try:
                    s = self.compute(sym, end_date=end_date, **kwargs)
                    if not s.empty:
                        cols[sym] = s
                except Exception as exc:
                    logger.debug("buy_pressure_20d %s: %s", sym, exc)
                    continue
            return pd.DataFrame(cols)

        daily = ctx.daily.sort_values(["symbol", "date"]).reset_index(drop=True)
        if not {"close", "volume"}.issubset(daily.columns):
            cols2: dict[str, pd.Series] = {}
            for sym in symbols:
                try:
                    s = self.compute(sym, end_date=end_date, **kwargs)
                    if not s.empty:
                        cols2[sym] = s
                except Exception as exc:
                    logger.debug("buy_pressure_20d %s: %s", sym, exc)
                    continue
            return pd.DataFrame(cols2)

        results: list[pd.Series] = []
        for sym, g in daily.groupby("symbol"):
            if len(g) < 40:
                continue
            try:
                g = g.sort_values("date").reset_index(drop=True)
                c = g["close"].astype(float).to_numpy()
                v = g["volume"].astype(float).to_numpy()
                apb = _apb_series(c, v, vwap_window=20)
                bp = _buy_pressure(apb, window=20)
                results.append(
                    pd.Series(bp, index=g["date"].values, name=sym)
                )
            except Exception as exc:
                logger.debug("buy_pressure_20d %s: %s", sym, exc)
                continue

        if not results:
            return pd.DataFrame()
        wide = pd.concat(results, axis=1)
        wide.index = pd.to_datetime(wide.index)
        if start_date:
            wide = wide.loc[wide.index >= pd.Timestamp(start_date)]
        return wide


# ══════════════════════════════════════════════════════════════════════════════
# APB Indicator — 价格对 VWAP 的偏离
# ══════════════════════════════════════════════════════════════════════════════


@FactorRegistry.register(
    "apb_indicator",
    aliases=["APB", "apb"],
)
class APBIndicatorFactor(FactorBase):
    """APB — 价格对 VWAP 的偏离作为买卖压力。

    APB_t = (close_t - VWAP_t) / VWAP_t × volume_weight
    其中 volume_weight = volume_t / rolling_mean(volume, window)
    （成交放量则 APB 信号被放大，缩量则被压制）
    """

    name = "apb_indicator"
    category = "buy_pressure"
    description = "APB — 价格对VWAP的偏离作为买卖压力"
    min_history = 20
    error_policy = "tolerant"

    def compute(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count or 60, 60)

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        required = {"close", "volume"}
        if not required.issubset(df.columns):
            return pd.Series(dtype=float)

        close = df["close"].astype(float).to_numpy()
        volume = df["volume"].astype(float).to_numpy()

        vwap = _rolling_vwap(close, volume, window=20)
        vol_mean = _rolling_mean(volume, window=20)
        with np.errstate(divide="ignore", invalid="ignore"):
            volume_weight = np.where(vol_mean > 0, volume / vol_mean, np.nan)
            deviation = np.where(vwap > 0, (close - vwap) / vwap, np.nan)
            apb = deviation * volume_weight

        s = pd.Series(apb, index=df.index, name="apb_indicator")
        if count is not None and len(s) > count:
            s = s.iloc[-count:]
        return s

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from ._vectorize import get_or_create_ctx

        ctx = get_or_create_ctx(
            None, symbols, end_date, start_date, self.data_source,
            self.min_history, **kwargs,
        )
        if ctx is None or ctx.daily is None or ctx.daily.empty:
            cols: dict[str, pd.Series] = {}
            for sym in symbols:
                try:
                    s = self.compute(sym, end_date=end_date, **kwargs)
                    if not s.empty:
                        cols[sym] = s
                except Exception as exc:
                    logger.debug("apb_indicator %s: %s", sym, exc)
                    continue
            return pd.DataFrame(cols)

        daily = ctx.daily.sort_values(["symbol", "date"]).reset_index(drop=True)
        if not {"close", "volume"}.issubset(daily.columns):
            cols2: dict[str, pd.Series] = {}
            for sym in symbols:
                try:
                    s = self.compute(sym, end_date=end_date, **kwargs)
                    if not s.empty:
                        cols2[sym] = s
                except Exception as exc:
                    logger.debug("apb_indicator %s: %s", sym, exc)
                    continue
            return pd.DataFrame(cols2)

        results: list[pd.Series] = []
        for sym, g in daily.groupby("symbol"):
            if len(g) < 40:
                continue
            try:
                g = g.sort_values("date").reset_index(drop=True)
                c = g["close"].astype(float).to_numpy()
                v = g["volume"].astype(float).to_numpy()
                vwap = _rolling_vwap(c, v, window=20)
                vol_mean = _rolling_mean(v, window=20)
                with np.errstate(divide="ignore", invalid="ignore"):
                    volume_weight = np.where(
                        vol_mean > 0, v / vol_mean, np.nan
                    )
                    dev = np.where(vwap > 0, (c - vwap) / vwap, np.nan)
                    apb = dev * volume_weight
                results.append(
                    pd.Series(apb, index=g["date"].values, name=sym)
                )
            except Exception as exc:
                logger.debug("apb_indicator %s: %s", sym, exc)
                continue

        if not results:
            return pd.DataFrame()
        wide = pd.concat(results, axis=1)
        wide.index = pd.to_datetime(wide.index)
        if start_date:
            wide = wide.loc[wide.index >= pd.Timestamp(start_date)]
        return wide


def _rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    """滚动均值（前 window-1 个为 NaN）。"""
    n = len(x)
    out = np.full(n, np.nan)
    if n < window:
        return out
    cum = x.cumsum()
    for i in range(window - 1, n):
        s = cum[i] - (cum[i - window] if i - window >= 0 else 0.0)
        out[i] = s / window
    return out


__all__ = [
    "APBIndicatorFactor",
    "BuyPressure5dFactor",
    "BuyPressure20dFactor",
]
