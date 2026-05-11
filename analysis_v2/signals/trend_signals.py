"""
趋势/动量信号

包含 ADX、DMI、SAR、TRIX、Aroon、SuperTrend、Ichimoku、Donchian 等趋势跟踪信号
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import (
    adx,
    atr,
    cross_down,
    cross_up,
    dmi,
    ema,
    hhv,
    llv,
    sar,
)
from .base import SignalBase


class ADXTrendSignal(SignalBase):
    """
    ADX趋势信号

    当ADX>=25且+DI>-DI时买入，ADX>=25且-DI>+DI时卖出，ADX<20时为盘整

    使用示例:
        signal = ADXTrendSignal(window=14, trend_threshold=25)
        result = signal.detect("000001.SZ")
    """

    name = "adx_trend"
    signal_type = "trend"
    description = "ADX趋势信号"
    param_grid = {"window": [10, 14, 20], "trend_threshold": [20, 25, 30]}

    def __init__(self, window: int = 14, trend_threshold: int = 25, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.trend_threshold = trend_threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        need_count = self.window * 3 + 10
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count
        )

        if df.empty or len(df) < self.window * 2:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        high = df["high"]
        low = df["low"]
        close = df["close"]

        adx_val, plus_di, minus_di = adx(high, low, close, self.window)

        signals = []
        for i in range(len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            adx_i = adx_val.iloc[i]
            pdi = plus_di.iloc[i]
            mdi = minus_di.iloc[i]

            if pd.isna(adx_i) or pd.isna(pdi) or pd.isna(mdi):
                continue

            if adx_i >= self.trend_threshold:
                strength = min(
                    (adx_i - self.trend_threshold) / self.trend_threshold, 1.0
                )
                if pdi > mdi:
                    signals.append(
                        {
                            "date": date,
                            "type": "adx_trend_buy",
                            "direction": "buy",
                            "strength": strength,
                            "metadata": {"adx": adx_i, "plus_di": pdi, "minus_di": mdi},
                        }
                    )
                elif mdi > pdi:
                    signals.append(
                        {
                            "date": date,
                            "type": "adx_trend_sell",
                            "direction": "sell",
                            "strength": strength,
                            "metadata": {"adx": adx_i, "plus_di": pdi, "minus_di": mdi},
                        }
                    )
            elif adx_i < 20:
                signals.append(
                    {
                        "date": date,
                        "type": "adx_ranging",
                        "direction": "hold",
                        "strength": 1.0 - adx_i / 20.0,
                        "metadata": {"adx": adx_i, "plus_di": pdi, "minus_di": mdi},
                    }
                )

        return pd.DataFrame(signals)


class DMICrossSignal(SignalBase):
    """
    DMI交叉信号

    +DI上穿-DI买入，-DI上穿+DI卖出

    使用示例:
        signal = DMICrossSignal(window=14)
        result = signal.detect("000001.SZ")
    """

    name = "dmi_cross"
    signal_type = "trend"
    description = "DMI交叉信号"
    param_grid = {"window": [10, 14, 20]}

    def __init__(self, window: int = 14, data_source=None):
        super().__init__(data_source)
        self.window = window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        need_count = self.window * 3 + 10
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count
        )

        if df.empty or len(df) < self.window * 2:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        high = df["high"]
        low = df["low"]
        close = df["close"]

        plus_di, minus_di = dmi(high, low, close, self.window)

        buy_signals = cross_up(plus_di, minus_di)
        sell_signals = cross_down(plus_di, minus_di)

        signals = []
        for i in range(len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            pdi = plus_di.iloc[i]
            mdi = minus_di.iloc[i]

            if pd.isna(pdi) or pd.isna(mdi):
                continue

            if buy_signals.iloc[i]:
                strength = min(abs(pdi - mdi) / 100.0, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "dmi_cross_up",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {"plus_di": pdi, "minus_di": mdi},
                    }
                )
            elif sell_signals.iloc[i]:
                strength = min(abs(pdi - mdi) / 100.0, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "dmi_cross_down",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {"plus_di": pdi, "minus_di": mdi},
                    }
                )

        return pd.DataFrame(signals)


class SARReversalSignal(SignalBase):
    """
    SAR反转信号

    收盘价上穿SAR买入，下穿SAR卖出

    使用示例:
        signal = SARReversalSignal(af_start=0.02, af_increment=0.02, af_max=0.2)
        result = signal.detect("000001.SZ")
    """

    name = "sar_reversal"
    signal_type = "trend"
    description = "SAR反转信号"
    param_grid = {
        "af_start": [0.01, 0.02, 0.03],
        "af_increment": [0.01, 0.02, 0.03],
        "af_max": [0.15, 0.2, 0.25],
    }

    def __init__(
        self,
        af_start: float = 0.02,
        af_increment: float = 0.02,
        af_max: float = 0.2,
        data_source=None,
    ):
        super().__init__(data_source)
        self.af_start = af_start
        self.af_increment = af_increment
        self.af_max = af_max

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        need_count = 60
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count
        )

        if df.empty or len(df) < 30:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        high = df["high"]
        low = df["low"]
        close = df["close"]

        sar_val = sar(high, low, self.af_start, self.af_increment, self.af_max)

        buy_signals = cross_up(close, sar_val)
        sell_signals = cross_down(close, sar_val)

        signals = []
        for i in range(len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            s = sar_val.iloc[i]
            c = close.iloc[i]

            if pd.isna(s):
                continue

            if buy_signals.iloc[i]:
                strength = min(abs(c - s) / max(c, 1e-12), 1.0)
                if pd.isna(strength):
                    continue
                signals.append(
                    {
                        "date": date,
                        "type": "sar_buy",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {"sar": s, "close": c},
                    }
                )
            elif sell_signals.iloc[i]:
                strength = min(abs(c - s) / max(c, 1e-12), 1.0)
                if pd.isna(strength):
                    continue
                signals.append(
                    {
                        "date": date,
                        "type": "sar_sell",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {"sar": s, "close": c},
                    }
                )

        return pd.DataFrame(signals)


class TRIXSignal(SignalBase):
    """
    TRIX信号

    三重指数平滑平均线，TRIX上穿信号线买入，下穿卖出

    使用示例:
        signal = TRIXSignal(window=12, signal_period=9)
        result = signal.detect("000001.SZ")
    """

    name = "trix_signal"
    signal_type = "trend"
    description = "TRIX信号"
    param_grid = {"window": [9, 12, 18], "signal_period": [7, 9, 12]}

    def __init__(self, window: int = 12, signal_period: int = 9, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.signal_period = signal_period

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        need_count = self.window * 4 + self.signal_period + 10
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count
        )

        if df.empty or len(df) < self.window * 3:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        close = df["close"]

        ema1 = ema(close, self.window)
        ema2 = ema(ema1, self.window)
        ema3 = ema(ema2, self.window)
        trix_raw = ema3.pct_change() * 100
        signal_line = ema(trix_raw, self.signal_period)

        buy_signals = cross_up(trix_raw, signal_line)
        sell_signals = cross_down(trix_raw, signal_line)

        signals = []
        for i in range(len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            t = trix_raw.iloc[i]
            s = signal_line.iloc[i]

            if pd.isna(t) or pd.isna(s):
                continue

            if buy_signals.iloc[i]:
                strength = min(abs(t) / 100.0, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "trix_cross_up",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {"trix": t, "signal": s},
                    }
                )
            elif sell_signals.iloc[i]:
                strength = min(abs(t) / 100.0, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "trix_cross_down",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {"trix": t, "signal": s},
                    }
                )

        return pd.DataFrame(signals)


class AroonSignal(SignalBase):
    """
    Aroon信号

    Aroon上穿70且下穿30买入，Aroon下穿70且上穿30卖出

    使用示例:
        signal = AroonSignal(window=25, upper=70, lower=30)
        result = signal.detect("000001.SZ")
    """

    name = "aroon_signal"
    signal_type = "trend"
    description = "Aroon信号"
    param_grid = {"window": [14, 25, 30], "upper": [70, 80], "lower": [20, 30]}

    def __init__(
        self, window: int = 25, upper: float = 70, lower: float = 30, data_source=None
    ):
        super().__init__(data_source)
        self.window = window
        self.upper = upper
        self.lower = lower

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        need_count = self.window * 3 + 10
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count
        )

        if df.empty or len(df) < self.window * 2:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        high = df["high"]
        low = df["low"]

        def _aroon(series: pd.Series, window: int, is_high: bool) -> pd.Series:
            result = pd.Series(np.nan, index=series.index)
            for i in range(window - 1, len(series)):
                window_data = series.iloc[i - window + 1 : i + 1]
                if is_high:
                    idx = window_data.idxmax()
                else:
                    idx = window_data.idxmin()
                days_since = window - 1 - window_data.index.get_loc(idx)
                result.iloc[i] = (window - days_since) / window * 100
            return result

        aroon_up = _aroon(high, self.window, True)
        aroon_down = _aroon(low, self.window, False)

        signals = []
        for i in range(len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            au = aroon_up.iloc[i]
            ad = aroon_down.iloc[i]

            if pd.isna(au) or pd.isna(ad):
                continue

            if au > self.upper and ad < self.lower:
                au_span = max(100.0 - self.upper, 1e-9)
                strength = min((au - self.upper) / au_span, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "aroon_buy",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {"aroon_up": au, "aroon_down": ad},
                    }
                )
            elif ad > self.upper and au < self.lower:
                ad_span = max(100.0 - self.upper, 1e-9)
                strength = min((ad - self.upper) / ad_span, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "aroon_sell",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {"aroon_up": au, "aroon_down": ad},
                    }
                )

        return pd.DataFrame(signals)


class SuperTrendSignal(SignalBase):
    """
    SuperTrend信号

    基于ATR的超级趋势线，方向转换时发出信号

    使用示例:
        signal = SuperTrendSignal(atr_window=10, multiplier=3.0)
        result = signal.detect("000001.SZ")
    """

    name = "super_trend"
    signal_type = "trend"
    description = "SuperTrend信号"
    param_grid = {"atr_window": [7, 10, 14], "multiplier": [2.0, 3.0, 4.0]}

    def __init__(self, atr_window: int = 10, multiplier: float = 3.0, data_source=None):
        super().__init__(data_source)
        self.atr_window = atr_window
        self.multiplier = multiplier

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        need_count = self.atr_window * 3 + 30
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count
        )

        if df.empty or len(df) < self.atr_window * 2:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        high = df["high"]
        low = df["low"]
        close = df["close"]

        hl_avg = (high + low) / 2
        atr_val = atr(high, low, close, self.atr_window)
        upper_band = hl_avg + self.multiplier * atr_val
        lower_band = hl_avg - self.multiplier * atr_val

        direction = pd.Series(1, index=df.index)
        for i in range(1, len(df)):
            if close.iloc[i] > upper_band.iloc[i - 1]:
                direction.iloc[i] = 1
            elif close.iloc[i] < lower_band.iloc[i - 1]:
                direction.iloc[i] = -1
            else:
                direction.iloc[i] = direction.iloc[i - 1]
                if direction.iloc[i] == 1:
                    lower_band.iloc[i] = max(lower_band.iloc[i], lower_band.iloc[i - 1])
                else:
                    upper_band.iloc[i] = min(upper_band.iloc[i], upper_band.iloc[i - 1])

        signals = []
        for i in range(1, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            prev_dir = direction.iloc[i - 1]
            curr_dir = direction.iloc[i]

            if prev_dir == -1 and curr_dir == 1:
                strength = min(
                    abs(close.iloc[i] - upper_band.iloc[i])
                    / max(close.iloc[i], 1e-12)
                    * 10,
                    1.0,
                )
                if pd.isna(strength):
                    continue
                signals.append(
                    {
                        "date": date,
                        "type": "super_trend_buy",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {
                            "direction": int(curr_dir),
                            "upper_band": upper_band.iloc[i],
                            "lower_band": lower_band.iloc[i],
                            "atr": atr_val.iloc[i],
                        },
                    }
                )
            elif prev_dir == 1 and curr_dir == -1:
                strength = min(
                    abs(close.iloc[i] - lower_band.iloc[i])
                    / max(close.iloc[i], 1e-12)
                    * 10,
                    1.0,
                )
                if pd.isna(strength):
                    continue
                signals.append(
                    {
                        "date": date,
                        "type": "super_trend_sell",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {
                            "direction": int(curr_dir),
                            "upper_band": upper_band.iloc[i],
                            "lower_band": lower_band.iloc[i],
                            "atr": atr_val.iloc[i],
                        },
                    }
                )

        return pd.DataFrame(signals)


class IchimokuSignal(SignalBase):
    """
    Ichiomoku云图信号

    价格在云上方且转折线在基准线上方买入，价格在云下方且转折线在基准线下方卖出

    使用示例:
        signal = IchimokuSignal()
        result = signal.detect("000001.SZ")
    """

    name = "ichimoku"
    signal_type = "trend"
    description = "Ichimoku云图信号"
    param_grid = {"tenkan": [7, 9, 12], "kijun": [20, 26, 34], "senkou": [42, 52, 62]}

    def __init__(
        self,
        tenkan: int = 9,
        kijun: int = 26,
        senkou: int = 52,
        displacement: int = 26,
        data_source=None,
    ):
        super().__init__(data_source)
        self.tenkan = tenkan
        self.kijun = kijun
        self.senkou = senkou
        self.displacement = displacement

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        need_count = self.senkou + self.displacement + 20
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count
        )

        if df.empty or len(df) < self.senkou + self.displacement:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        high = df["high"]
        low = df["low"]
        close = df["close"]

        tenkan_sen = (hhv(high, self.tenkan) + llv(low, self.tenkan)) / 2
        kijun_sen = (hhv(high, self.kijun) + llv(low, self.kijun)) / 2
        senkou_a = ((tenkan_sen + kijun_sen) / 2).shift(self.displacement)
        senkou_b = ((hhv(high, self.senkou) + llv(low, self.senkou)) / 2).shift(
            self.displacement
        )
        chikou = close.shift(-self.displacement)

        signals = []
        for i in range(len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            c = close.iloc[i]
            ts = tenkan_sen.iloc[i]
            ks = kijun_sen.iloc[i]
            sa = senkou_a.iloc[i]
            sb = senkou_b.iloc[i]

            if pd.isna(sa) or pd.isna(sb):
                continue

            cloud_top = max(sa, sb)
            cloud_bottom = min(sa, sb)

            if c > cloud_top and ts > ks:
                strength = min((c - cloud_top) / c * 10, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "ichimoku_buy",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {
                            "tenkan_sen": ts,
                            "kijun_sen": ks,
                            "senkou_a": sa,
                            "senkou_b": sb,
                            "chikou": chikou.iloc[i]
                            if not pd.isna(chikou.iloc[i])
                            else None,
                        },
                    }
                )
            elif c < cloud_bottom and ts < ks:
                strength = min((cloud_bottom - c) / c * 10, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "ichimoku_sell",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {
                            "tenkan_sen": ts,
                            "kijun_sen": ks,
                            "senkou_a": sa,
                            "senkou_b": sb,
                            "chikou": chikou.iloc[i]
                            if not pd.isna(chikou.iloc[i])
                            else None,
                        },
                    }
                )

        return pd.DataFrame(signals)


class DonchianChannelSignal(SignalBase):
    """
    Donchian通道信号

    价格突破上轨买入，跌破下轨卖出，穿越中轨趋势反转

    使用示例:
        signal = DonchianChannelSignal(window=20)
        result = signal.detect("000001.SZ")
    """

    name = "donchian"
    signal_type = "trend"
    description = "Donchian通道信号"
    param_grid = {"window": [10, 20, 30]}

    def __init__(self, window: int = 20, data_source=None):
        super().__init__(data_source)
        self.window = window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        need_count = self.window * 3 + 10
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count
        )

        if df.empty or len(df) < self.window * 2:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        high = df["high"]
        low = df["low"]
        close = df["close"]

        upper = hhv(high, self.window)
        lower = llv(low, self.window)
        mid = (upper + lower) / 2

        buy_cross = cross_up(close, upper)
        sell_cross = cross_down(close, lower)
        mid_cross_up = cross_up(close, mid)
        mid_cross_down = cross_down(close, mid)

        signals = []
        for i in range(len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            u = upper.iloc[i]
            l = lower.iloc[i]
            m = mid.iloc[i]
            c = close.iloc[i]

            if pd.isna(u) or pd.isna(l):
                continue

            if buy_cross.iloc[i]:
                strength = min((c - u) / u * 10, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "donchian_breakout_up",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {"upper": u, "lower": l, "mid": m, "close": c},
                    }
                )
            elif sell_cross.iloc[i]:
                strength = min((l - c) / l * 10, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "donchian_breakout_down",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {"upper": u, "lower": l, "mid": m, "close": c},
                    }
                )
            elif mid_cross_up.iloc[i]:
                strength = min(abs(c - m) / m * 10, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "donchian_mid_cross_up",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {"upper": u, "lower": l, "mid": m, "close": c},
                    }
                )
            elif mid_cross_down.iloc[i]:
                strength = min(abs(c - m) / m * 10, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "donchian_mid_cross_down",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {"upper": u, "lower": l, "mid": m, "close": c},
                    }
                )

        return pd.DataFrame(signals)


__all__ = [
    "ADXTrendSignal",
    "AroonSignal",
    "DMICrossSignal",
    "DonchianChannelSignal",
    "IchimokuSignal",
    "SARReversalSignal",
    "SuperTrendSignal",
    "TRIXSignal",
]
