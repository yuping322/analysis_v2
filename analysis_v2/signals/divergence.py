"""
背离信号

检测价格与指标之间的背离
"""

from __future__ import annotations

import pandas as pd

from ..indicators import macd, rsi
from .base import SignalBase


def _find_local_extrema(
    series: pd.Series, window: int = 5
) -> tuple[pd.Series, pd.Series]:
    """
    Rolling-window local extrema detector (boolean mask).

    Identifies points ``i`` such that:

      - ``series[i] == rolling_max[i-window+1..i]`` (window maximum, ties = True)
      - ``series[i] > series[i-1]`` and ``series[i] > series[i-2]``

    with a symmetric condition for local lows.

    .. note::
        This is **NOT** the same as a "strict 5-point centre" detector
        (e.g. :func:`analysis_v2.signals.patterns._strict_local_extrema`):

        - rolling window **includes** points where multiple bars tie at the
          window max (they all return ``True``);
        - the strict version requires ``i`` to be strictly greater than
          ``i±1`` and ``i±2``.

        They can produce different peak/valley counts on the same series.
        Pick deliberately — see ``docs/refactor/signals_consolidation_plan.md``.

    Args:
        series: data series (will be used as-is; NaNs preserved).
        window: rolling-window length (default 5).

    Returns:
        ``(local_high_mask, local_low_mask)`` — two boolean ``pd.Series``
        aligned to ``series.index``. Both masks are ``False`` on the first
        ``window`` rows and where the input is constant (nunique ≤ 1).
    """
    if series.nunique() <= 1:
        return pd.Series(False, index=series.index), pd.Series(
            False, index=series.index
        )

    rolling_max = series.rolling(window=window, min_periods=window).max()
    rolling_min = series.rolling(window=window, min_periods=window).min()

    local_high = (
        (series == rolling_max)
        & (series > series.shift(1))
        & (series > series.shift(2))
    )
    local_low = (
        (series == rolling_min)
        & (series < series.shift(1))
        & (series < series.shift(2))
    )

    local_high.iloc[:window] = False
    local_low.iloc[:window] = False

    return local_high, local_low


class RSIDivergenceSignal(SignalBase):
    """
    RSI背离信号

    检测价格与RSI之间的背离：
    - 顶背离：价格创新高，RSI未创新高 → 卖出信号
    - 底背离：价格创新低，RSI未创新低 → 买入信号

    使用示例:
        signal = RSIDivergenceSignal(window=14, lookback=30)
        result = signal.detect("000001.SZ")
    """

    name = "rsi_divergence"
    signal_type = "divergence"
    description = "RSI背离信号"

    def __init__(self, window: int = 14, lookback: int = 30, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.lookback = lookback

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        """检测RSI背离信号"""
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.lookback + self.window + 10
        )

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        if "close" not in df.columns:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        close = df["close"]
        rsi_value = rsi(close, self.window)

        # 找局部极值
        price_high, price_low = _find_local_extrema(close, window=5)
        _rsi_high, _rsi_low = _find_local_extrema(rsi_value, window=5)

        signals = []

        # 检测顶背离（遍历所有连续局部高点对，消除窗口末端选择偏差）
        high_indices = price_high[price_high].index
        for k in range(1, len(high_indices)):
            last_high_idx = high_indices[k]
            prev_high_idx = high_indices[k - 1]

            # 价格创新高但RSI未创新高
            if (
                close.loc[last_high_idx] > close.loc[prev_high_idx]
                and rsi_value.loc[last_high_idx] < rsi_value.loc[prev_high_idx]
            ):
                # 基于价格与 RSI 背离幅度动态计算信号强度
                _price_pct = close.loc[last_high_idx] / close.loc[prev_high_idx] - 1
                _rsi_pct = (
                    rsi_value.loc[last_high_idx] - rsi_value.loc[prev_high_idx]
                ) / 100
                _strength = min(abs(_price_pct - _rsi_pct) * 5, 1.0)
                signals.append(
                    {
                        "date": last_high_idx
                        if "date" not in df.columns
                        else df["date"].loc[last_high_idx],
                        "type": "rsi_top_divergence",
                        "direction": "sell",
                        "strength": _strength,
                        "metadata": {
                            "price_high_1": close.loc[prev_high_idx],
                            "price_high_2": close.loc[last_high_idx],
                            "rsi_high_1": rsi_value.loc[prev_high_idx],
                            "rsi_high_2": rsi_value.loc[last_high_idx],
                        },
                    }
                )

        # 检测底背离（遍历所有连续局部低点对，消除窗口末端选择偏差）
        low_indices = price_low[price_low].index
        for k in range(1, len(low_indices)):
            last_low_idx = low_indices[k]
            prev_low_idx = low_indices[k - 1]

            # 价格创新低但RSI未创新低
            if (
                close.loc[last_low_idx] < close.loc[prev_low_idx]
                and rsi_value.loc[last_low_idx] > rsi_value.loc[prev_low_idx]
            ):
                _price_pct = close.loc[last_low_idx] / close.loc[prev_low_idx] - 1
                _rsi_pct = (
                    rsi_value.loc[last_low_idx] - rsi_value.loc[prev_low_idx]
                ) / 100
                _strength = min(abs(_price_pct - _rsi_pct) * 5, 1.0)
                signals.append(
                    {
                        "date": last_low_idx
                        if "date" not in df.columns
                        else df["date"].loc[last_low_idx],
                        "type": "rsi_bottom_divergence",
                        "direction": "buy",
                        "strength": _strength,
                        "metadata": {
                            "price_low_1": close.loc[prev_low_idx],
                            "price_low_2": close.loc[last_low_idx],
                            "rsi_low_1": rsi_value.loc[prev_low_idx],
                            "rsi_low_2": rsi_value.loc[last_low_idx],
                        },
                    }
                )

        if signals:
            return pd.DataFrame(signals).sort_values("date").reset_index(drop=True)
        return pd.DataFrame(
            columns=["date", "type", "direction", "strength", "metadata"]
        )


class MACDDivergenceSignal(SignalBase):
    """
    MACD背离信号

    检测价格与MACD柱之间的背离

    使用示例:
        signal = MACDDivergenceSignal()
        result = signal.detect("000001.SZ")
    """

    name = "macd_divergence"
    signal_type = "divergence"
    description = "MACD背离信号"

    def __init__(self, lookback: int = 30, data_source=None):
        super().__init__(data_source)
        self.lookback = lookback

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        """检测MACD背离信号"""
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.lookback + 50
        )

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        if "close" not in df.columns:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        close = df["close"]
        _dif, _dea, hist = macd(close)

        # 找局部极值
        price_high, price_low = _find_local_extrema(close, window=5)
        _hist_high, _hist_low = _find_local_extrema(hist, window=5)

        signals = []

        # 检测顶背离（价格新高，MACD柱未新高；遍历所有连续局部高点对）
        high_indices = price_high[price_high].index
        for k in range(1, len(high_indices)):
            last_high_idx = high_indices[k]
            prev_high_idx = high_indices[k - 1]

            if (
                close.loc[last_high_idx] > close.loc[prev_high_idx]
                and hist.loc[last_high_idx] < hist.loc[prev_high_idx]
            ):
                _price_pct = close.loc[last_high_idx] / close.loc[prev_high_idx] - 1
                _hist_diff = (hist.loc[last_high_idx] - hist.loc[prev_high_idx]) / max(
                    abs(hist.loc[prev_high_idx]), 1e-8
                )
                _strength = min(abs(_price_pct - _hist_diff), 1.0)
                signals.append(
                    {
                        "date": last_high_idx
                        if "date" not in df.columns
                        else df["date"].loc[last_high_idx],
                        "type": "macd_top_divergence",
                        "direction": "sell",
                        "strength": _strength,
                        "metadata": {
                            "hist_1": hist.loc[prev_high_idx],
                            "hist_2": hist.loc[last_high_idx],
                        },
                    }
                )

        # 检测底背离（价格新低，MACD柱未新低；遍历所有连续局部低点对）
        low_indices = price_low[price_low].index
        for k in range(1, len(low_indices)):
            last_low_idx = low_indices[k]
            prev_low_idx = low_indices[k - 1]

            if (
                close.loc[last_low_idx] < close.loc[prev_low_idx]
                and hist.loc[last_low_idx] > hist.loc[prev_low_idx]
            ):
                _price_pct = close.loc[last_low_idx] / close.loc[prev_low_idx] - 1
                _hist_diff = (hist.loc[last_low_idx] - hist.loc[prev_low_idx]) / max(
                    abs(hist.loc[prev_low_idx]), 1e-8
                )
                _strength = min(abs(_price_pct - _hist_diff), 1.0)
                signals.append(
                    {
                        "date": last_low_idx
                        if "date" not in df.columns
                        else df["date"].loc[last_low_idx],
                        "type": "macd_bottom_divergence",
                        "direction": "buy",
                        "strength": _strength,
                        "metadata": {
                            "hist_1": hist.loc[prev_low_idx],
                            "hist_2": hist.loc[last_low_idx],
                        },
                    }
                )

        if signals:
            return pd.DataFrame(signals).sort_values("date").reset_index(drop=True)
        return pd.DataFrame(
            columns=["date", "type", "direction", "strength", "metadata"]
        )


def detect_divergence(
    price: pd.Series,
    indicator: pd.Series,
    direction: str = "both",
    window: int = 5,
) -> pd.Series:
    """检测价格与指标之间的背离，返回强度序列。

    Args:
        price: 价格序列
        indicator: 指标序列
        direction: "bull" (底背离), "bear" (顶背离), 或 "both"
        window: 局部极值判断窗口

    Returns:
        pd.Series 背离强度（正=看涨背离，负=看跌背离，0=无背离）
    """
    price_sorted = price.sort_index()
    indicator_sorted = indicator.reindex(price_sorted.index).sort_index()
    common = price_sorted.dropna().align(indicator_sorted.dropna(), join="inner")
    if len(common[0]) < window * 2:
        return pd.Series(0.0, index=common[0].index)

    price_high, price_low = _find_local_extrema(common[0], window)

    result = pd.Series(0.0, index=common[0].index)

    if direction in ("bear", "both"):
        high_idx = price_high[price_high].index
        for k in range(1, len(high_idx)):
            last, prev = high_idx[k], high_idx[k - 1]
            if (
                common[0].loc[last] > common[0].loc[prev]
                and common[1].loc[last] < common[1].loc[prev]
            ):
                strength = min(
                    abs(common[0].loc[last] / common[0].loc[prev] - 1) * 5, 1.0
                )
                result.loc[last] = -strength

    if direction in ("bull", "both"):
        low_idx = price_low[price_low].index
        for k in range(1, len(low_idx)):
            last, prev = low_idx[k], low_idx[k - 1]
            if (
                common[0].loc[last] < common[0].loc[prev]
                and common[1].loc[last] > common[1].loc[prev]
            ):
                strength = min(
                    abs(common[0].loc[last] / common[0].loc[prev] - 1) * 5, 1.0
                )
                result.loc[last] = strength

    return result
