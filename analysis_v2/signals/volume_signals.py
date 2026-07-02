from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import cross_down, cross_up, ema, mfi, obv
from .base import SignalBase


def _find_local_extrema(
    series: pd.Series, window: int = 5
) -> tuple[pd.Series, pd.Series]:
    if series.nunique() <= 1:
        return pd.Series(False, index=series.index), pd.Series(
            False, index=series.index
        )

    rolling_max = series.rolling(window=window, min_periods=window).max()
    rolling_min = series.rolling(window=window, min_periods=window).min()

    local_high = (
        (series == rolling_max)
        & (series > series.shift(1))
        & (series >= series.shift(-1))
    )
    local_low = (
        (series == rolling_min)
        & (series < series.shift(1))
        & (series <= series.shift(-1))
    )

    local_high.iloc[:window] = False
    local_low.iloc[:window] = False

    return local_high, local_low


class OBVDivergenceSignal(SignalBase):
    name = "obv_divergence"
    signal_type = "volume_flow"
    description = "OBV背离信号"

    def __init__(self, window: int = 14, lookback: int = 30, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.lookback = lookback

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.lookback + self.window + 10
        )

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "volume"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        close = df["close"]
        volume = df["volume"]
        obv_value = obv(close, volume)

        price_high, price_low = _find_local_extrema(close, window=5)
        obv_high, obv_low = _find_local_extrema(obv_value, window=5)

        signals = []

        high_indices = price_high[price_high].index
        if len(high_indices) >= 2:
            last_high_idx = high_indices[-1]
            prev_high_idx = high_indices[-2]
            if (
                close.loc[last_high_idx] > close.loc[prev_high_idx]
                and obv_value.loc[last_high_idx] <= obv_value.loc[prev_high_idx]
            ):
                _price_pct = close.loc[last_high_idx] / close.loc[prev_high_idx] - 1
                _obv_pct = (
                    obv_value.loc[last_high_idx] - obv_value.loc[prev_high_idx]
                ) / max(abs(obv_value.loc[prev_high_idx]), 1e-8)
                _strength = min(abs(_price_pct - _obv_pct) * 5, 1.0)
                date = (
                    last_high_idx
                    if "date" not in df.columns
                    else df["date"].loc[last_high_idx]
                )
                signals.append(
                    {
                        "date": date,
                        "type": "obv_top_divergence",
                        "direction": "sell",
                        "strength": _strength,
                        "metadata": {
                            "price_high_1": close.loc[prev_high_idx],
                            "price_high_2": close.loc[last_high_idx],
                            "obv_high_1": obv_value.loc[prev_high_idx],
                            "obv_high_2": obv_value.loc[last_high_idx],
                        },
                    }
                )

        low_indices = price_low[price_low].index
        if len(low_indices) >= 2:
            last_low_idx = low_indices[-1]
            prev_low_idx = low_indices[-2]
            if (
                close.loc[last_low_idx] < close.loc[prev_low_idx]
                and obv_value.loc[last_low_idx] >= obv_value.loc[prev_low_idx]
            ):
                _price_pct = close.loc[last_low_idx] / close.loc[prev_low_idx] - 1
                _obv_pct = (
                    obv_value.loc[last_low_idx] - obv_value.loc[prev_low_idx]
                ) / max(abs(obv_value.loc[prev_low_idx]), 1e-8)
                _strength = min(abs(_price_pct - _obv_pct) * 5, 1.0)
                date = (
                    last_low_idx
                    if "date" not in df.columns
                    else df["date"].loc[last_low_idx]
                )
                signals.append(
                    {
                        "date": date,
                        "type": "obv_bottom_divergence",
                        "direction": "buy",
                        "strength": _strength,
                        "metadata": {
                            "price_low_1": close.loc[prev_low_idx],
                            "price_low_2": close.loc[last_low_idx],
                            "obv_low_1": obv_value.loc[prev_low_idx],
                            "obv_low_2": obv_value.loc[last_low_idx],
                        },
                    }
                )

        if signals:
            result = pd.DataFrame(signals)
            return result.sort_values("date").reset_index(drop=True)
        return pd.DataFrame(signals)


class MFIExtremeSignal(SignalBase):
    name = "mfi_extreme"
    signal_type = "volume_flow"
    description = "MFI超买超卖信号"

    def __init__(
        self,
        window: int = 14,
        overbought: float = 80,
        oversold: float = 20,
        data_source=None,
    ):
        super().__init__(data_source)
        self.window = window
        self.overbought = overbought
        self.oversold = oversold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.window + 10
        )

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "volume", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        mfi_value = mfi(df["high"], df["low"], df["close"], df["volume"], self.window)

        signals = []
        for i in range(self.window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            mfi_val = mfi_value.iloc[i]

            if pd.isna(mfi_val):
                continue

            if mfi_val >= self.overbought:
                strength = min(
                    (mfi_val - self.overbought) / (100 - self.overbought), 1.0
                )
                signals.append(
                    {
                        "date": date,
                        "type": "mfi_overbought",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {"mfi": mfi_val},
                    }
                )
            elif mfi_val <= self.oversold:
                strength = min((self.oversold - mfi_val) / self.oversold, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "mfi_oversold",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {"mfi": mfi_val},
                    }
                )

        if signals:
            result = pd.DataFrame(signals)
            return result.sort_values("date").reset_index(drop=True)
        return pd.DataFrame(signals)


class CMFSignal(SignalBase):
    name = "chaikin_mf"
    signal_type = "volume_flow"
    description = "Chaikin Money Flow信号"

    def __init__(self, window: int = 20, threshold: float = 0.2, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.threshold = threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.window + 10
        )

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "volume", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        high = df["high"]
        low = df["low"]
        close = df["close"]
        volume = df["volume"]

        hl = high - low
        mfm = np.where(hl != 0, ((close - low) - (high - close)) / hl, 0)
        mfm = pd.Series(mfm, index=close.index)
        mfv = mfm * volume
        cmf = (
            mfv.rolling(window=self.window).sum()
            / volume.rolling(window=self.window).sum()
        )

        zero = pd.Series(0.0, index=cmf.index)
        buy_cross = cross_up(cmf, zero)
        sell_cross = cross_down(cmf, zero)

        prev_cmf = cmf.shift(1)

        signals = []
        for i in range(self.window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            cmf_val = cmf.iloc[i]

            if pd.isna(cmf_val):
                continue

            if buy_cross.iloc[i]:
                signals.append(
                    {
                        "date": date,
                        "type": "cmf_cross_above_zero",
                        "direction": "buy",
                        "strength": 1.0,
                        "metadata": {"cmf": cmf_val, "window": self.window},
                    }
                )
            elif sell_cross.iloc[i]:
                signals.append(
                    {
                        "date": date,
                        "type": "cmf_cross_below_zero",
                        "direction": "sell",
                        "strength": 1.0,
                        "metadata": {"cmf": cmf_val, "window": self.window},
                    }
                )
            elif cmf_val > self.threshold and prev_cmf.iloc[i] <= self.threshold:
                signals.append(
                    {
                        "date": date,
                        "type": "cmf_above_threshold",
                        "direction": "buy",
                        "strength": min(cmf_val / (self.threshold * 2), 1.0),
                        "metadata": {"cmf": cmf_val, "window": self.window},
                    }
                )
            elif cmf_val < -self.threshold and prev_cmf.iloc[i] >= -self.threshold:
                signals.append(
                    {
                        "date": date,
                        "type": "cmf_below_threshold",
                        "direction": "sell",
                        "strength": min(abs(cmf_val) / (self.threshold * 2), 1.0),
                        "metadata": {"cmf": cmf_val, "window": self.window},
                    }
                )

        if signals:
            result = pd.DataFrame(signals)
            return result.sort_values("date").reset_index(drop=True)
        return pd.DataFrame(signals)


class VolumePriceTrendSignal(SignalBase):
    name = "vpt_signal"
    signal_type = "volume_flow"
    description = "量价趋势信号"

    def __init__(self, ma_window: int = 6, data_source=None):
        super().__init__(data_source)
        self.ma_window = ma_window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.ma_window + 30
        )

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "volume"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        close = df["close"]
        volume = df["volume"]

        pct_change = close.pct_change().fillna(0)
        vpt = (volume * pct_change).cumsum()
        vpt_ma = ema(vpt, self.ma_window)

        buy_signals = cross_up(vpt, vpt_ma)
        sell_signals = cross_down(vpt, vpt_ma)

        price_high, price_low = _find_local_extrema(close, window=5)
        vpt_high, vpt_low = _find_local_extrema(vpt, window=5)

        signals = []

        for i in range(self.ma_window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]

            if buy_signals.iloc[i]:
                signals.append(
                    {
                        "date": date,
                        "type": "vpt_cross_up",
                        "direction": "buy",
                        "strength": 1.0,
                        "metadata": {"vpt": vpt.iloc[i], "vpt_ma": vpt_ma.iloc[i]},
                    }
                )
            elif sell_signals.iloc[i]:
                signals.append(
                    {
                        "date": date,
                        "type": "vpt_cross_down",
                        "direction": "sell",
                        "strength": 1.0,
                        "metadata": {"vpt": vpt.iloc[i], "vpt_ma": vpt_ma.iloc[i]},
                    }
                )

        high_indices = price_high[price_high].index
        if len(high_indices) >= 2:
            last_high_idx = high_indices[-1]
            prev_high_idx = high_indices[-2]
            if (
                close.loc[last_high_idx] > close.loc[prev_high_idx]
                and vpt.loc[last_high_idx] <= vpt.loc[prev_high_idx]
            ):
                _strength = 0.8
                date = (
                    last_high_idx
                    if "date" not in df.columns
                    else df["date"].loc[last_high_idx]
                )
                signals.append(
                    {
                        "date": date,
                        "type": "vpt_top_divergence",
                        "direction": "sell",
                        "strength": _strength,
                        "metadata": {
                            "price_high_1": close.loc[prev_high_idx],
                            "price_high_2": close.loc[last_high_idx],
                            "vpt_high_1": vpt.loc[prev_high_idx],
                            "vpt_high_2": vpt.loc[last_high_idx],
                        },
                    }
                )

        low_indices = price_low[price_low].index
        if len(low_indices) >= 2:
            last_low_idx = low_indices[-1]
            prev_low_idx = low_indices[-2]
            if (
                close.loc[last_low_idx] < close.loc[prev_low_idx]
                and vpt.loc[last_low_idx] >= vpt.loc[prev_low_idx]
            ):
                _strength = 0.8
                date = (
                    last_low_idx
                    if "date" not in df.columns
                    else df["date"].loc[last_low_idx]
                )
                signals.append(
                    {
                        "date": date,
                        "type": "vpt_bottom_divergence",
                        "direction": "buy",
                        "strength": _strength,
                        "metadata": {
                            "price_low_1": close.loc[prev_low_idx],
                            "price_low_2": close.loc[last_low_idx],
                            "vpt_low_1": vpt.loc[prev_low_idx],
                            "vpt_low_2": vpt.loc[last_low_idx],
                        },
                    }
                )

        if signals:
            result = pd.DataFrame(signals)
            return result.sort_values("date").reset_index(drop=True)
        return pd.DataFrame(signals)


class AccumDistSignal(SignalBase):
    name = "acc_dist"
    signal_type = "volume_flow"
    description = "累积/派发信号"

    def __init__(self, lookback: int = 30, data_source=None):
        super().__init__(data_source)
        self.lookback = lookback

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.lookback + 10
        )

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "volume", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        high = df["high"]
        low = df["low"]
        close = df["close"]
        volume = df["volume"]

        hl = high - low
        mfm = np.where(hl != 0, ((close - low) - (high - close)) / hl, 0)
        mfm = pd.Series(mfm, index=close.index)
        ad = (mfm * volume).cumsum()

        price_high, price_low = _find_local_extrema(close, window=5)
        ad_high, ad_low = _find_local_extrema(ad, window=5)

        signals = []

        high_indices = price_high[price_high].index
        if len(high_indices) >= 2:
            last_high_idx = high_indices[-1]
            prev_high_idx = high_indices[-2]
            if (
                close.loc[last_high_idx] > close.loc[prev_high_idx]
                and ad.loc[last_high_idx] <= ad.loc[prev_high_idx]
            ):
                _price_pct = close.loc[last_high_idx] / close.loc[prev_high_idx] - 1
                _ad_diff = (ad.loc[last_high_idx] - ad.loc[prev_high_idx]) / max(
                    abs(ad.loc[prev_high_idx]), 1e-8
                )
                _strength = min(abs(_price_pct - _ad_diff) * 5, 1.0)
                date = (
                    last_high_idx
                    if "date" not in df.columns
                    else df["date"].loc[last_high_idx]
                )
                signals.append(
                    {
                        "date": date,
                        "type": "acc_dist_top_divergence",
                        "direction": "sell",
                        "strength": _strength,
                        "metadata": {
                            "price_high_1": close.loc[prev_high_idx],
                            "price_high_2": close.loc[last_high_idx],
                            "ad_high_1": ad.loc[prev_high_idx],
                            "ad_high_2": ad.loc[last_high_idx],
                        },
                    }
                )

        low_indices = price_low[price_low].index
        if len(low_indices) >= 2:
            last_low_idx = low_indices[-1]
            prev_low_idx = low_indices[-2]
            if (
                close.loc[last_low_idx] < close.loc[prev_low_idx]
                and ad.loc[last_low_idx] >= ad.loc[prev_low_idx]
            ):
                _price_pct = close.loc[last_low_idx] / close.loc[prev_low_idx] - 1
                _ad_diff = (ad.loc[last_low_idx] - ad.loc[prev_low_idx]) / max(
                    abs(ad.loc[prev_low_idx]), 1e-8
                )
                _strength = min(abs(_price_pct - _ad_diff) * 5, 1.0)
                date = (
                    last_low_idx
                    if "date" not in df.columns
                    else df["date"].loc[last_low_idx]
                )
                signals.append(
                    {
                        "date": date,
                        "type": "acc_dist_bottom_divergence",
                        "direction": "buy",
                        "strength": _strength,
                        "metadata": {
                            "price_low_1": close.loc[prev_low_idx],
                            "price_low_2": close.loc[last_low_idx],
                            "ad_low_1": ad.loc[prev_low_idx],
                            "ad_low_2": ad.loc[last_low_idx],
                        },
                    }
                )

        if signals:
            result = pd.DataFrame(signals)
            return result.sort_values("date").reset_index(drop=True)
        return pd.DataFrame(signals)


class VolumeClimaxSignal(SignalBase):
    name = "volume_climax"
    signal_type = "volume_flow"
    description = "成交量高潮信号"

    def __init__(self, window: int = 20, vol_mult: float = 2.0, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.vol_mult = vol_mult

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.window + 10
        )

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "volume", "open"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        volume = df["volume"]
        close = df["close"]
        open_p = df["open"]

        avg_volume = volume.rolling(window=self.window).mean()
        vol_ratio = volume / avg_volume

        signals = []
        for i in range(self.window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            ratio = vol_ratio.iloc[i]

            if pd.isna(ratio):
                continue

            if ratio > self.vol_mult:
                strength = min((ratio - 1) / self.vol_mult, 1.0)
                if close.iloc[i] > open_p.iloc[i]:
                    signals.append(
                        {
                            "date": date,
                            "type": "volume_climax_buy",
                            "direction": "buy",
                            "strength": strength,
                            "metadata": {
                                "vol_ratio": ratio,
                                "volume": int(volume.iloc[i]),
                                "avg_volume": float(avg_volume.iloc[i]),
                            },
                        }
                    )
                else:
                    signals.append(
                        {
                            "date": date,
                            "type": "volume_climax_sell",
                            "direction": "sell",
                            "strength": strength,
                            "metadata": {
                                "vol_ratio": ratio,
                                "volume": int(volume.iloc[i]),
                                "avg_volume": float(avg_volume.iloc[i]),
                            },
                        }
                    )

        if signals:
            result = pd.DataFrame(signals)
            return result.sort_values("date").reset_index(drop=True)
        return pd.DataFrame(signals)


class VolumeRatioSignal(SignalBase):
    name = "volume_ratio"
    signal_type = "volume_flow"
    description = "成交量比率信号"

    def __init__(
        self,
        ma_window: int = 5,
        upper: float = 3.0,
        lower: float = 0.5,
        data_source=None,
    ):
        super().__init__(data_source)
        self.ma_window = ma_window
        self.upper = upper
        self.lower = lower

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.ma_window + 10
        )

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "volume"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        volume = df["volume"]
        vol_ma = volume.rolling(window=self.ma_window).mean()
        ratio = volume / vol_ma

        signals = []
        for i in range(self.ma_window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            ratio_val = ratio.iloc[i]

            if pd.isna(ratio_val):
                continue

            if ratio_val > self.upper:
                signals.append(
                    {
                        "date": date,
                        "type": "volume_surge",
                        "direction": "sell",
                        "strength": min((ratio_val - self.upper) / self.upper, 1.0),
                        "metadata": {
                            "ratio": float(ratio_val),
                            "volume": int(volume.iloc[i]),
                            "vol_ma": float(vol_ma.iloc[i]),
                        },
                    }
                )
            elif ratio_val < self.lower:
                signals.append(
                    {
                        "date": date,
                        "type": "volume_shrink",
                        "direction": "buy",
                        "strength": min((self.lower - ratio_val) / self.lower, 1.0),
                        "metadata": {
                            "ratio": float(ratio_val),
                            "volume": int(volume.iloc[i]),
                            "vol_ma": float(vol_ma.iloc[i]),
                        },
                    }
                )

        if signals:
            result = pd.DataFrame(signals)
            return result.sort_values("date").reset_index(drop=True)
        return pd.DataFrame(signals)


class TurnoverAnomalySignal(SignalBase):
    name = "turnover_burst"
    signal_type = "volume_flow"
    description = "换手率异动信号"

    def __init__(self, window: int = 20, factor: float = 2.0, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.factor = factor

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.window + 10
        )

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "open", "volume"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        volume = df["volume"]
        close = df["close"]
        open_p = df["open"]

        if "shares_float" in df.columns:
            turnover = volume / df["shares_float"]
        else:
            turnover = volume / volume.rolling(window=self.window).mean()
            turnover = turnover / turnover.mean()

        turnover_ma = turnover.rolling(window=self.window).mean()

        signals = []
        for i in range(self.window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            t_val = turnover.iloc[i]
            t_ma_val = turnover_ma.iloc[i]

            if pd.isna(t_val) or pd.isna(t_ma_val) or t_ma_val == 0:
                continue

            if t_val > self.factor * t_ma_val:
                ratio = t_val / t_ma_val
                strength = min((ratio - self.factor) / self.factor, 1.0)
                if close.iloc[i] > open_p.iloc[i]:
                    signals.append(
                        {
                            "date": date,
                            "type": "turnover_burst_buy",
                            "direction": "buy",
                            "strength": strength,
                            "metadata": {
                                "turnover": t_val,
                                "turnover_ma": t_ma_val,
                                "burst_factor": ratio,
                            },
                        }
                    )
                else:
                    signals.append(
                        {
                            "date": date,
                            "type": "turnover_burst_sell",
                            "direction": "sell",
                            "strength": strength,
                            "metadata": {
                                "turnover": t_val,
                                "turnover_ma": t_ma_val,
                                "burst_factor": ratio,
                            },
                        }
                    )

        if signals:
            result = pd.DataFrame(signals)
            return result.sort_values("date").reset_index(drop=True)
        return pd.DataFrame(signals)


__all__ = [
    "AccumDistSignal",
    "CMFSignal",
    "MFIExtremeSignal",
    "OBVDivergenceSignal",
    "TurnoverAnomalySignal",
    "VolumeClimaxSignal",
    "VolumePriceTrendSignal",
    "VolumeRatioSignal",
]
