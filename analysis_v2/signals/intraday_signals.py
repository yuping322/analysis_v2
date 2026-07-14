"""Minute-native intraday signals.

New signal classes designed specifically for 5-minute bar data.
Uses get_stock_minute() instead of get_stock_daily().
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import SignalBase


class IntradayVWAPSignal(SignalBase):
    name = "vwap"
    signal_type = "intraday"
    description = "VWAP + deviation bands signal (VWAP结合偏离通道信号)"
    timeframe = "intraday"

    def __init__(
        self, std_multiplier: float = 2.0, lookback: int = 20, data_source=None
    ):
        super().__init__(data_source)
        self.std_multiplier = std_multiplier
        self.lookback = lookback

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_minute(symbol, date=end_date, freq="5min")
        if df.empty or not all(
            c in df.columns for c in ["close", "volume", "high", "low"]
        ):
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        df = df.sort_index()
        tp = (df["high"] + df["low"] + df["close"]) / 3
        vol = df["volume"].astype(float)
        vwap_num = (
            (tp * vol).rolling(self.lookback, min_periods=min(self.lookback, 5)).sum()
        )
        vwap_den = vol.rolling(self.lookback, min_periods=min(self.lookback, 5)).sum()
        vwap = vwap_num / vwap_den.replace(0, np.nan)
        dev = (df["close"] - vwap).abs()
        rolling_std = dev.rolling(
            self.lookback, min_periods=min(self.lookback, 5)
        ).mean()
        upper = vwap + self.std_multiplier * rolling_std
        lower = vwap - self.std_multiplier * rolling_std
        prev_above = df["close"].shift(1) >= vwap.shift(1)
        prev_below = df["close"].shift(1) <= vwap.shift(1)
        now_above = df["close"] >= vwap
        now_below = df["close"] <= vwap
        cross_up = prev_below & now_above
        cross_down = prev_above & now_below
        signals = []
        for i in range(1, len(df)):
            if (
                pd.isna(vwap.iloc[i])
                or pd.isna(upper.iloc[i])
                or pd.isna(lower.iloc[i])
            ):
                continue
            if cross_up.iloc[i]:
                diff = abs(df["close"].iloc[i] - vwap.iloc[i])
                denom = max(abs(vwap.iloc[i]) * 0.01, 0.001)
                strength = min(diff / denom, 1.0)
                if np.isnan(strength):
                    strength = 0.3
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "vwap_cross_up",
                        "direction": "buy",
                        "strength": max(strength, 0.3),
                        "metadata": {
                            "vwap": float(vwap.iloc[i]),
                            "close": float(df["close"].iloc[i]),
                        },
                    }
                )
            elif cross_down.iloc[i]:
                diff = abs(df["close"].iloc[i] - vwap.iloc[i])
                denom = max(abs(vwap.iloc[i]) * 0.01, 0.001)
                strength = min(diff / denom, 1.0)
                if np.isnan(strength):
                    strength = 0.3
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "vwap_cross_down",
                        "direction": "sell",
                        "strength": max(strength, 0.3),
                        "metadata": {
                            "vwap": float(vwap.iloc[i]),
                            "close": float(df["close"].iloc[i]),
                        },
                    }
                )
            if df["close"].iloc[i] <= lower.iloc[i]:
                diff = abs(df["close"].iloc[i] - lower.iloc[i])
                denom = max(abs(lower.iloc[i]) * 0.005, 0.001)
                s = min(diff / denom, 1.0)
                if np.isnan(s):
                    s = 0.5
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "vwap_oversold",
                        "direction": "buy",
                        "strength": max(s, 0.5),
                        "metadata": {
                            "vwap": float(vwap.iloc[i]),
                            "lower": float(lower.iloc[i]),
                        },
                    }
                )
            elif df["close"].iloc[i] >= upper.iloc[i]:
                diff = abs(df["close"].iloc[i] - upper.iloc[i])
                denom = max(abs(upper.iloc[i]) * 0.005, 0.001)
                s = min(diff / denom, 1.0)
                if np.isnan(s):
                    s = 0.5
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "vwap_overbought",
                        "direction": "sell",
                        "strength": max(s, 0.5),
                        "metadata": {
                            "vwap": float(vwap.iloc[i]),
                            "upper": float(upper.iloc[i]),
                        },
                    }
                )
        return pd.DataFrame(signals)


class IntradayMomentumSignal(SignalBase):
    name = "intraday_momentum"
    signal_type = "intraday"
    description = "Intraday rate-of-change momentum signal (日内ROC动量信号)"
    timeframe = "intraday"

    def __init__(
        self,
        window: int = 12,
        overbought: float = 0.02,
        oversold: float = -0.02,
        data_source=None,
    ):
        super().__init__(data_source)
        self.window = window
        self.overbought = overbought
        self.oversold = oversold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_minute(symbol, date=end_date, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        df = df.sort_index()
        close = df["close"]
        roc = close.pct_change(periods=self.window, fill_method=None)
        prev_roc = roc.shift(1)
        cross_up_from_neg = (prev_roc < 0) & (roc >= 0)
        cross_down_from_pos = (prev_roc > 0) & (roc <= 0)
        signals = []
        for i in range(self.window, len(df)):
            r = roc.iloc[i]
            if pd.isna(r):
                continue
            if r <= self.oversold:
                denom = max(abs(self.oversold), 1e-10)
                s = min(abs(r) / denom, 1.0)
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "momentum_oversold",
                        "direction": "buy",
                        "strength": max(s, 0.3),
                        "metadata": {"roc": float(r)},
                    }
                )
            elif r >= self.overbought:
                denom = max(self.overbought, 1e-10)
                s = min(r / denom, 1.0)
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "momentum_overbought",
                        "direction": "sell",
                        "strength": max(s, 0.3),
                        "metadata": {"roc": float(r)},
                    }
                )
            if cross_up_from_neg.iloc[i]:
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "momentum_zero_cross",
                        "direction": "buy",
                        "strength": 0.5,
                        "metadata": {"roc": float(r)},
                    }
                )
            elif cross_down_from_pos.iloc[i]:
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "momentum_zero_cross",
                        "direction": "sell",
                        "strength": 0.5,
                        "metadata": {"roc": float(r)},
                    }
                )
        if len(df) > self.window * 2:
            recent_close = close.tail(self.window * 2)
            recent_roc = roc.tail(self.window * 2)
            price_high = recent_close.iloc[: -self.window].max()
            price_later = recent_close.iloc[-self.window :].max()
            roc_peak_before = recent_roc.iloc[: -self.window].max()
            roc_peak_now = recent_roc.iloc[-self.window :].max()
            if price_later > price_high and roc_peak_now < roc_peak_before:
                signals.append(
                    {
                        "date": df.index[-1],
                        "type": "momentum_divergence",
                        "direction": "sell",
                        "strength": 0.8,
                        "metadata": {
                            "price_high": float(price_high),
                            "roc_peak_before": float(roc_peak_before),
                            "roc_peak_now": float(roc_peak_now),
                        },
                    }
                )
        return pd.DataFrame(signals)


class VolumeProfileSignal(SignalBase):
    name = "volume_profile"
    signal_type = "intraday"
    description = "Volume profile POC shift signal (成交量分布POC偏移信号)"
    timeframe = "intraday"

    def __init__(
        self,
        bins: int = 15,
        value_area_pct: float = 0.70,
        lookback: int = 12,
        data_source=None,
    ):
        super().__init__(data_source)
        self.bins = bins
        self.value_area_pct = value_area_pct
        self.lookback = lookback

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_minute(symbol, date=end_date, freq="5min")
        if df.empty or not all(
            c in df.columns for c in ["close", "volume", "high", "low"]
        ):
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        df = df.sort_index()

        def _profile(bars):
            price_min, price_max = bars["low"].min(), bars["high"].max()
            if price_max <= price_min:
                return None, None, None
            bin_edges = np.linspace(price_min, price_max, self.bins + 1)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            vol_by_bin = np.zeros(self.bins)
            for _, bar in bars.iterrows():
                avg_price = (bar["high"] + bar["low"]) / 2
                bin_idx = max(
                    0, min(np.searchsorted(bin_edges, avg_price) - 1, self.bins - 1)
                )
                vol_by_bin[bin_idx] += bar["volume"]
            total_vol = vol_by_bin.sum()
            if total_vol == 0:
                return None, None, None
            poc_idx = np.argmax(vol_by_bin)
            poc_price = bin_centers[poc_idx]
            va_low_idx = va_high_idx = poc_idx
            cum_vol = vol_by_bin[poc_idx]
            target_vol = total_vol * self.value_area_pct
            while cum_vol < target_vol:
                left_vol = vol_by_bin[va_low_idx - 1] if va_low_idx > 0 else -1
                right_vol = (
                    vol_by_bin[va_high_idx + 1] if va_high_idx < self.bins - 1 else -1
                )
                if left_vol >= right_vol and left_vol >= 0:
                    va_low_idx -= 1
                    cum_vol += left_vol
                elif right_vol >= 0:
                    va_high_idx += 1
                    cum_vol += right_vol
                else:
                    break
            return poc_price, bin_edges[va_high_idx + 1], bin_edges[va_low_idx]

        signals = []
        if len(df) >= 10:
            poc, va_high, va_low = _profile(df)
            if poc is not None:
                last_close = df["close"].iloc[-1]
                mid_price = (df["high"].max() + df["low"].min()) / 2
                if last_close >= va_high:
                    diff = abs(last_close - va_high)
                    denom = max(abs(va_high) * 0.01, 0.001)
                    s = min(diff / denom, 1.0)
                    if np.isnan(s):
                        s = 0.3
                    signals.append(
                        {
                            "date": df.index[-1],
                            "type": "vp_above_va",
                            "direction": "buy",
                            "strength": max(s, 0.3),
                            "metadata": {
                                "poc": float(poc),
                                "va_high": float(va_high),
                                "close": float(last_close),
                            },
                        }
                    )
                elif last_close <= va_low:
                    diff = abs(last_close - va_low)
                    denom = max(abs(va_low) * 0.01, 0.001)
                    s = min(diff / denom, 1.0)
                    if np.isnan(s):
                        s = 0.3
                    signals.append(
                        {
                            "date": df.index[-1],
                            "type": "vp_below_va",
                            "direction": "sell",
                            "strength": max(s, 0.3),
                            "metadata": {
                                "poc": float(poc),
                                "va_low": float(va_low),
                                "close": float(last_close),
                            },
                        }
                    )
                if poc > mid_price * 1.003:
                    signals.append(
                        {
                            "date": df.index[-1],
                            "type": "vp_poc_high",
                            "direction": "sell",
                            "strength": 0.5,
                            "metadata": {"poc": float(poc), "mid": float(mid_price)},
                        }
                    )
                elif poc < mid_price * 0.997:
                    signals.append(
                        {
                            "date": df.index[-1],
                            "type": "vp_poc_low",
                            "direction": "buy",
                            "strength": 0.5,
                            "metadata": {"poc": float(poc), "mid": float(mid_price)},
                        }
                    )
        return pd.DataFrame(signals)


class IntradayBreakoutSignal(SignalBase):
    name = "intraday_breakout"
    signal_type = "intraday"
    description = "Donchian + ATR breakout signal (唐奇安通道+ATR突破信号)"
    timeframe = "intraday"

    def __init__(
        self,
        donchian_window: int = 20,
        atr_window: int = 14,
        atr_multiplier: float = 2.0,
        data_source=None,
    ):
        super().__init__(data_source)
        self.donchian_window = donchian_window
        self.atr_window = atr_window
        self.atr_multiplier = atr_multiplier

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_minute(symbol, date=end_date, freq="5min")
        if df.empty or not all(c in df.columns for c in ["close", "high", "low"]):
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        df = df.sort_index()
        high = df["high"]
        low = df["low"]
        close = df["close"]
        dc_u = high.rolling(
            self.donchian_window, min_periods=min(self.donchian_window, 5)
        ).max()
        dc_l = low.rolling(
            self.donchian_window, min_periods=min(self.donchian_window, 5)
        ).min()
        tr = pd.DataFrame(
            {
                "hl": high - low,
                "hc": (high - close.shift(1)).abs(),
                "lc": (low - close.shift(1)).abs(),
            }
        ).max(axis=1)
        atr = tr.rolling(self.atr_window, min_periods=min(self.atr_window, 5)).mean()
        atr_u = close + atr * self.atr_multiplier
        atr_l = close - atr * self.atr_multiplier
        signals = []
        for i in range(self.donchian_window, len(df)):
            s_buy = 0.0
            if close.iloc[i] > dc_u.iloc[i]:
                s_buy += 0.6
            if close.iloc[i] > atr_u.iloc[i]:
                s_buy += 0.4
            if (
                close.iloc[i] > dc_u.iloc[i] * 0.995
                and close.iloc[i] >= atr_u.iloc[i] * 0.995
            ):
                s_buy = max(s_buy, 0.3)
            if s_buy >= 0.3:
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "breakout_up",
                        "direction": "buy",
                        "strength": min(s_buy, 1.0),
                        "metadata": {
                            "dc_upper": float(dc_u.iloc[i]),
                            "atr_upper": float(atr_u.iloc[i]),
                            "close": float(close.iloc[i]),
                        },
                    }
                )
            s_sell = 0.0
            if close.iloc[i] < dc_l.iloc[i]:
                s_sell += 0.6
            if close.iloc[i] < atr_l.iloc[i]:
                s_sell += 0.4
            if (
                close.iloc[i] < dc_l.iloc[i] * 1.005
                and close.iloc[i] <= atr_l.iloc[i] * 1.005
            ):
                s_sell = max(s_sell, 0.3)
            if s_sell >= 0.3:
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "breakdown_down",
                        "direction": "sell",
                        "strength": min(s_sell, 1.0),
                        "metadata": {
                            "dc_lower": float(dc_l.iloc[i]),
                            "atr_lower": float(atr_l.iloc[i]),
                            "close": float(close.iloc[i]),
                        },
                    }
                )
        return pd.DataFrame(signals)


class IntradayMTFSignal(SignalBase):
    name = "intraday_mtf"
    signal_type = "intraday"
    description = "Multi-frequency RSI confirmation signal (多频RSI共振信号)"
    timeframe = "intraday"

    def __init__(
        self,
        rsi_window: int = 14,
        oversold: int = 30,
        overbought: int = 70,
        data_source=None,
    ):
        super().__init__(data_source)
        self.rsi_window = rsi_window
        self.oversold = oversold
        self.overbought = overbought

    def _rsi(self, series, window):
        delta = series.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)
        avg_g = gain.rolling(window, min_periods=window).mean()
        avg_l = loss.rolling(window, min_periods=window).mean()
        rs = avg_g / avg_l.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_minute(symbol, date=end_date, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        df = df.sort_index()
        close = df["close"]
        r15 = df.resample("15min").agg({"close": "last"}).dropna()
        r30 = df.resample("30min").agg({"close": "last"}).dropna()
        rsi5 = self._rsi(close, self.rsi_window)
        rsi15 = self._rsi(r15["close"], self.rsi_window)
        rsi30 = self._rsi(r30["close"], self.rsi_window)
        rsi15a = rsi15.reindex(rsi5.index, method="ffill", limit=3)
        rsi30a = rsi30.reindex(rsi5.index, method="ffill", limit=6)
        signals = []
        for i in range(self.rsi_window, len(rsi5)):
            r5 = rsi5.iloc[i]
            r15v = rsi15a.iloc[i] if i < len(rsi15a) else np.nan
            r30v = rsi30a.iloc[i] if i < len(rsi30a) else np.nan
            if pd.isna(r5):
                continue
            os = sum(1 for x in [r5, r15v, r30v] if pd.notna(x) and x <= self.oversold)
            ob = sum(
                1 for x in [r5, r15v, r30v] if pd.notna(x) and x >= self.overbought
            )
            if os >= 2 or ob >= 2:
                is_buy = os > ob
                strength = {3: 1.0, 2: 0.7}.get(max(os, ob), 0.4)
                signals.append(
                    {
                        "date": rsi5.index[i],
                        "type": "mtf_oversold" if is_buy else "mtf_overbought",
                        "direction": "buy" if is_buy else "sell",
                        "strength": strength,
                        "metadata": {
                            "rsi5": float(r5),
                            "rsi15": float(r15v) if pd.notna(r15v) else None,
                            "rsi30": float(r30v) if pd.notna(r30v) else None,
                            "agreement": max(os, ob),
                        },
                    }
                )
            elif (os == 1) != (ob == 1):
                signals.append(
                    {
                        "date": rsi5.index[i],
                        "type": "mtf_single_tf",
                        "direction": "buy" if os == 1 else "sell",
                        "strength": 0.4,
                        "metadata": {
                            "rsi5": float(r5),
                            "rsi15": float(r15v) if pd.notna(r15v) else None,
                            "rsi30": float(r30v) if pd.notna(r30v) else None,
                            "agreement": 1,
                        },
                    }
                )
        return pd.DataFrame(signals)


class IntradayOpeningGapSignal(SignalBase):
    name = "intraday_opening_gap"
    signal_type = "intraday"
    description = "Opening gap + non-fill confirmation signal (开盘缺口+未回补确认信号)"
    timeframe = "intraday"

    def __init__(
        self, gap_threshold: float = 0.003, confirm_bars: int = 2, data_source=None
    ):
        super().__init__(data_source)
        self.gap_threshold = gap_threshold
        self.confirm_bars = confirm_bars

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_minute(symbol, date=end_date, freq="5min")
        if df.empty or "open" not in df.columns:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        df = df.sort_index()
        first_open = float(df["open"].iloc[0])
        prev_close = self._get_prev_close(symbol, end_date)
        if (
            not np.isfinite(first_open)
            or not np.isfinite(prev_close)
            or abs(prev_close) < 1e-12
        ):
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        gap_pct = (first_open - prev_close) / prev_close
        if abs(gap_pct) < self.gap_threshold:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        direction = "buy" if gap_pct > 0 else "sell"
        n_check = min(self.confirm_bars, len(df) - 1)
        for i in range(1, n_check + 1):
            if direction == "buy" and df["low"].iloc[i] <= prev_close:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )
            if direction == "sell" and df["high"].iloc[i] >= prev_close:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )
        strength = min(abs(gap_pct) / max(self.gap_threshold, 1e-10), 1.0)
        signals = [
            {
                "date": df.index[0],
                "type": "opening_gap",
                "direction": direction,
                "strength": max(strength, 0.3),
                "metadata": {
                    "gap_pct": float(gap_pct),
                    "first_open": float(first_open),
                    "pre_close": float(prev_close),
                    "confirmed": True,
                },
            }
        ]
        return pd.DataFrame(signals)

    def _get_prev_close(self, symbol: str, date_str: str | None) -> float:
        try:
            prev_date = (
                pd.Timestamp(date_str) - pd.DateOffset(days=1)
                if date_str
                else pd.Timestamp.today() - pd.DateOffset(days=1)
            )
            while prev_date.dayofweek >= 5:
                prev_date = prev_date - pd.DateOffset(days=1)
            prev_df = self.data_source.get_stock_daily(
                symbol, end_date=prev_date.strftime("%Y-%m-%d"), count=1, adjust="qfq"
            )
            if not prev_df.empty:
                return float(prev_df["close"].iloc[-1])
        except Exception:
            pass
        return np.nan


class IntradayVolumeSpikeSignal(SignalBase):
    name = "intraday_volume_spike"
    signal_type = "intraday"
    description = "Volume spike detection with price direction confirmation (成交量突增+价格方向确认信号)"
    timeframe = "intraday"

    def __init__(self, lookback: int = 12, multiplier: float = 2.5, data_source=None):
        super().__init__(data_source)
        self.lookback = lookback
        self.multiplier = multiplier

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_minute(symbol, date=end_date, freq="5min")
        if (
            df.empty
            or "volume" not in df.columns
            or "close" not in df.columns
            or len(df) < self.lookback + 1
        ):
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        df = df.sort_index()
        vol = df["volume"].astype(float)
        avg_vol = vol.rolling(self.lookback, min_periods=min(self.lookback, 3)).mean()
        ratio = vol / avg_vol.replace(0, np.nan)
        signals = []
        for i in range(self.lookback, len(df)):
            r = ratio.iloc[i]
            if pd.isna(r) or r < self.multiplier:
                continue
            price_up = df["close"].iloc[i] > df["close"].iloc[i - 1]
            spike_type = "volume_spike_up" if price_up else "volume_spike_down"
            direction = "buy" if price_up else "sell"
            s = min((r - self.multiplier) / max(self.multiplier, 1e-10), 1.0)
            signals.append(
                {
                    "date": df.index[i],
                    "type": spike_type,
                    "direction": direction,
                    "strength": max(s, 0.3),
                    "metadata": {
                        "ratio": float(r),
                        "volume": float(vol.iloc[i]),
                        "avg_vol": float(avg_vol.iloc[i]),
                    },
                }
            )
        return pd.DataFrame(signals)


class IntradayTimePatternSignal(SignalBase):
    name = "intraday_time_pattern"
    signal_type = "intraday"
    description = "A-share session time effects signal (A股交易时段效应信号)"
    timeframe = "intraday"

    def __init__(self, data_source=None):
        super().__init__(data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_minute(symbol, date=end_date, freq="5min")
        if df.empty or "close" not in df.columns:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        df = df.sort_index()
        session_open = df["open"].iloc[0]
        signals = []

        for i in range(1, len(df)):
            now = df.index[i]
            hour, minute = now.hour, now.minute

            # Morning 9:30-10:30: opening momentum
            if (hour == 9 and minute >= 30) or (hour == 10 and minute <= 30):
                if i >= 3:
                    early_price = df["close"].iloc[i - 3]
                    momentum = (df["close"].iloc[i] - early_price) / early_price
                    if momentum > 0.003:
                        signals.append(
                            {
                                "date": now,
                                "type": "time_morning_momentum",
                                "direction": "buy",
                                "strength": 0.7,
                                "metadata": {
                                    "session": "morning",
                                    "morn_return": float(momentum),
                                },
                            }
                        )
                    elif momentum < -0.003:
                        signals.append(
                            {
                                "date": now,
                                "type": "time_morning_weakness",
                                "direction": "sell",
                                "strength": 0.6,
                                "metadata": {
                                    "session": "morning",
                                    "morn_return": float(momentum),
                                },
                            }
                        )

            # Pre-lunch 11:00-11:30: exhaustion
            if hour == 11 and minute >= 0:
                if df["close"].iloc[i] < session_open:
                    signals.append(
                        {
                            "date": now,
                            "type": "time_pre_lunch_exhaustion",
                            "direction": "sell",
                            "strength": 0.5,
                            "metadata": {
                                "session": "pre_lunch",
                                "vs_open": float(
                                    (df["close"].iloc[i] - session_open) / session_open
                                ),
                            },
                        }
                    )

            # Post-lunch 13:00-13:30: afternoon gap fill
            if hour == 13 and minute <= 30:
                lookback = df["low"].iloc[:i]
                lunch_low = lookback.min() if len(lookback) > 0 else 0
                if lunch_low > 0 and df["close"].iloc[i] > lunch_low * 1.002:
                    signals.append(
                        {
                            "date": now,
                            "type": "time_afternoon_recovery",
                            "direction": "buy",
                            "strength": 0.6,
                            "metadata": {
                                "session": "post_lunch",
                                "recovery_pct": float(
                                    (df["close"].iloc[i] - lunch_low) / lunch_low
                                ),
                            },
                        }
                    )

            # Late session 14:30-15:00: final push
            if (hour == 14 and minute >= 30) or hour == 15:
                lookback = df.iloc[:i]
                intraday_range = lookback["high"].max() - lookback["low"].min()
                if intraday_range > 0:
                    pos = (df["close"].iloc[i] - lookback["low"].min()) / intraday_range
                    if pos > 0.7:
                        signals.append(
                            {
                                "date": now,
                                "type": "time_late_session_rally",
                                "direction": "buy",
                                "strength": 0.8,
                                "metadata": {
                                    "session": "late",
                                    "position_in_range": float(pos),
                                },
                            }
                        )
                    elif pos < 0.3:
                        signals.append(
                            {
                                "date": now,
                                "type": "time_late_session_selloff",
                                "direction": "sell",
                                "strength": 0.7,
                                "metadata": {
                                    "session": "late",
                                    "position_in_range": float(pos),
                                },
                            }
                        )

        return pd.DataFrame(signals)


class IntradayPullbackSignal(SignalBase):
    name = "intraday_pullback"
    signal_type = "intraday"
    description = "Pullback after strong rise signal (强势拉升后回调信号)"
    timeframe = "intraday"

    def __init__(
        self,
        up_threshold: float = 0.005,
        pullback_pct: float = 0.002,
        min_bars: int = 3,
        cooldown: int = 5,
        data_source=None,
    ):
        super().__init__(data_source)
        self.up_threshold = up_threshold
        self.pullback_pct = pullback_pct
        self.min_bars = min_bars
        self.cooldown = cooldown

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_minute(symbol, date=end_date, freq="5min")
        if df.empty or "close" not in df.columns or len(df) < self.min_bars + 3:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        df = df.sort_index()
        close = df["close"].values
        session_high = np.maximum.accumulate(close)
        rise_pct = (session_high - close[0]) / max(abs(close[0]), 1e-10)
        pullback = (session_high - close) / np.maximum(np.abs(session_high), 1e-10)
        signals = []
        last_signal_idx = -self.cooldown
        for i in range(self.min_bars, len(df)):
            if (
                rise_pct[i] >= self.up_threshold
                and pullback[i] >= self.pullback_pct
                and i - last_signal_idx >= self.cooldown
            ):
                s = min(pullback[i] / max(self.pullback_pct, 1e-10) * 0.8, 1.0)
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "pullback_buy",
                        "direction": "buy",
                        "strength": max(s, 0.3),
                        "metadata": {
                            "rise_pct": float(rise_pct[i]),
                            "pullback_pct": float(pullback[i]),
                            "session_high": float(session_high[i]),
                            "close": float(close[i]),
                        },
                    }
                )
                last_signal_idx = i
        return pd.DataFrame(signals)


class IntradayAmihudLiquiditySignal(SignalBase):
    name = "intraday_liquidity"
    signal_type = "intraday"
    description = "Amihud illiquidity change with price confirmation (Amihud非流动性突变+价格确认信号)"
    timeframe = "intraday"

    def __init__(self, lookback: int = 6, data_source=None):
        super().__init__(data_source)
        self.lookback = lookback

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_minute(symbol, date=end_date, freq="5min")
        if (
            df.empty
            or "close" not in df.columns
            or "volume" not in df.columns
            or len(df) < self.lookback * 2
        ):
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        df = df.sort_index()
        returns = df["close"].pct_change(fill_method=None).dropna()
        volumes = df["volume"].loc[returns.index].astype(float)
        valid = volumes > 0
        amihud = (returns.abs() / volumes)[valid]
        if len(amihud) < self.lookback * 2:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        recent = amihud.tail(self.lookback).mean()
        prior = amihud.tail(self.lookback * 2).head(self.lookback).mean()
        if prior <= 0 or recent / prior < 1e-10:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        liq_change = (recent - prior) / prior
        last_close = df["close"].iloc[-1]
        mid_price = df["close"].iloc[-(self.lookback * 2)]
        price_direction = "up" if last_close > mid_price else "down"
        if liq_change > 0.3 and price_direction == "down":
            s = min(liq_change, 1.0)
            return pd.DataFrame(
                [
                    {
                        "date": df.index[-1],
                        "type": "liquidity_crisis",
                        "direction": "sell",
                        "strength": max(s, 0.3),
                        "metadata": {
                            "amihud_change": float(liq_change),
                            "recent_amihud": float(recent),
                            "prior_amihud": float(prior),
                            "price_direction": price_direction,
                        },
                    }
                ]
            )
        if liq_change < -0.3 and price_direction == "up":
            s = min(abs(liq_change), 1.0)
            return pd.DataFrame(
                [
                    {
                        "date": df.index[-1],
                        "type": "liquidity_improvement",
                        "direction": "buy",
                        "strength": max(s, 0.3),
                        "metadata": {
                            "amihud_change": float(liq_change),
                            "recent_amihud": float(recent),
                            "prior_amihud": float(prior),
                            "price_direction": price_direction,
                        },
                    }
                ]
            )
        return pd.DataFrame(
            columns=["date", "type", "direction", "strength", "metadata"]
        )


__all__ = [
    "IntradayAmihudLiquiditySignal",
    "IntradayBreakoutSignal",
    "IntradayMTFSignal",
    "IntradayMomentumSignal",
    "IntradayOpeningGapSignal",
    "IntradayPullbackSignal",
    "IntradayTimePatternSignal",
    "IntradayVWAPSignal",
    "IntradayVolumeSpikeSignal",
    "VolumeProfileSignal",
]
