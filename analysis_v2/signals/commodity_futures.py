"""
商品期货信号检测器（8信号类）

自动注册到 SignalRegistry。
"""

from __future__ import annotations

import logging
from typing import ClassVar

import numpy as np
import pandas as pd

from .base import SignalBase

logger = logging.getLogger(__name__)

EMPTY = pd.DataFrame(columns=["date", "type", "direction", "strength", "metadata"])


class CommodityTrendSignal(SignalBase):
    """均线金叉死叉 + 突破 + 趋势强度"""

    name = "commodity_trend"
    signal_type = "trend"
    description = "商品期货趋势信号"
    tags: ClassVar[list[str]] = ["futures", "trend", "momentum"]
    param_grid: ClassVar[dict[str, list]] = {
        "fast_ma": [5, 10],
        "slow_ma": [20, 30],
        "breakout_window": [20, 40],
        "trend_strength_threshold": [1.0, 1.5, 2.0],
    }

    def __init__(
        self,
        fast_ma: int = 5,
        slow_ma: int = 20,
        breakout_window: int = 20,
        trend_strength_threshold: float = 1.5,
        data_source=None,
    ):
        super().__init__(data_source)
        self.fast_ma = fast_ma
        self.slow_ma = slow_ma
        self.breakout_window = breakout_window
        self.trend_strength_threshold = trend_strength_threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_commodity_futures_daily(symbol, end_date=end_date)
        if df is None or df.empty or len(df) < self.slow_ma + 10:
            return EMPTY
        close = df["close"].squeeze()
        high = df["high"].squeeze()
        f = close.rolling(self.fast_ma).mean()
        s = close.rolling(self.slow_ma).mean()
        ret = close.pct_change()
        hv = ret.rolling(20).std()
        ts = ret.rolling(20).sum() / (hv + 1e-10)
        rh = high.rolling(self.breakout_window).max().shift(1)
        signals = []
        for i in range(1, len(df)):
            d = str(df.index[i].date())
            if (
                pd.notna(f.iloc[i])
                and pd.notna(s.iloc[i])
                and pd.notna(f.iloc[i - 1])
                and pd.notna(s.iloc[i - 1])
            ):
                if f.iloc[i] > s.iloc[i] and f.iloc[i - 1] <= s.iloc[i - 1]:
                    signals.append(
                        {
                            "date": d,
                            "type": "gold_cross",
                            "direction": "buy",
                            "strength": 0.8,
                            "metadata": {},
                        }
                    )
                elif f.iloc[i] < s.iloc[i] and f.iloc[i - 1] >= s.iloc[i - 1]:
                    signals.append(
                        {
                            "date": d,
                            "type": "death_cross",
                            "direction": "sell",
                            "strength": 0.8,
                            "metadata": {},
                        }
                    )
            if (
                i >= self.breakout_window
                and pd.notna(rh.iloc[i])
                and close.iloc[i] > rh.iloc[i]
            ):
                signals.append(
                    {
                        "date": d,
                        "type": "trend_breakout",
                        "direction": "buy",
                        "strength": 1.0,
                        "metadata": {"price": float(close.iloc[i])},
                    }
                )
            if pd.notna(ts.iloc[i]) and ts.iloc[i] > self.trend_strength_threshold:
                signals.append(
                    {
                        "date": d,
                        "type": "trend_strength_high",
                        "direction": "buy",
                        "strength": min(ts.iloc[i] / 3.0, 1.0),
                        "metadata": {"ts": float(ts.iloc[i])},
                    }
                )
        return pd.DataFrame(signals) if signals else EMPTY


class CommodityReversalSignal(SignalBase):
    """布林带触及 + 极值反转 + 量价背离"""

    name = "commodity_reversal"
    signal_type = "reversal"
    description = "商品期货反转信号"
    tags: ClassVar[list[str]] = ["futures", "reversal"]
    param_grid: ClassVar[dict[str, list]] = {
        "bb_std": [2.0, 2.5],
        "extreme_ret": [-0.05, -0.08],
    }

    def __init__(
        self, bb_std: float = 2.0, extreme_ret: float = -0.08, data_source=None
    ):
        super().__init__(data_source)
        self.bb_std = bb_std
        self.extreme_ret = extreme_ret

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_commodity_futures_daily(symbol, end_date=end_date)
        if df is None or df.empty or len(df) < 50:
            return EMPTY
        close = df["close"].squeeze()
        oi = df["open_interest"].squeeze()
        ret = close.pct_change()
        ma20 = close.rolling(20).mean()
        std = close.rolling(20).std()
        bp = (close - ma20) / (2 * std + 1e-10)
        hv = ret.rolling(10).std()
        mhv = hv.rolling(50).median()
        oc5 = oi.pct_change(5).replace([np.inf, -np.inf], np.nan)
        signals = []
        for i in range(20, len(df)):
            d = str(df.index[i].date())
            if pd.notna(bp.iloc[i]):
                if bp.iloc[i] < -1.0:
                    signals.append(
                        {
                            "date": d,
                            "type": "bb_lower_touch",
                            "direction": "buy",
                            "strength": min(abs(bp.iloc[i]) / 2.0, 1.0),
                            "metadata": {"bb": float(bp.iloc[i])},
                        }
                    )
                elif bp.iloc[i] > 1.0:
                    signals.append(
                        {
                            "date": d,
                            "type": "bb_upper_touch",
                            "direction": "sell",
                            "strength": min(abs(bp.iloc[i]) / 2.0, 1.0),
                            "metadata": {"bb": float(bp.iloc[i])},
                        }
                    )
            if (
                pd.notna(ret.iloc[i])
                and ret.iloc[i] < self.extreme_ret
                and pd.notna(hv.iloc[i])
                and hv.iloc[i] < mhv.iloc[i] * 1.2
            ):
                signals.append(
                    {
                        "date": d,
                        "type": "mom_reversal_extreme",
                        "direction": "buy",
                        "strength": 0.7,
                        "metadata": {"ret": float(ret.iloc[i])},
                    }
                )
            if (
                i >= 5
                and pd.notna(oc5.iloc[i])
                and (
                    (ret.iloc[i] > 0 and oc5.iloc[i] < 0)
                    or (ret.iloc[i] < 0 and oc5.iloc[i] > 0)
                )
            ):
                dir_ = "buy" if ret.iloc[i] < 0 else "sell"
                signals.append(
                    {
                        "date": d,
                        "type": "oi_divergence",
                        "direction": dir_,
                        "strength": 0.6,
                        "metadata": {
                            "ret": float(ret.iloc[i]),
                            "oi": float(oc5.iloc[i]),
                        },
                    }
                )
        return pd.DataFrame(signals) if signals else EMPTY


class CommodityCapitalFlowSignal(SignalBase):
    """持仓量突破 + 聪明钱 + 量仓异动"""

    name = "commodity_capital_flow"
    signal_type = "capital_flow"
    description = "商品期货资金流向信号"
    tags: ClassVar[list[str]] = ["futures", "capital_flow"]
    param_grid: ClassVar[dict[str, list]] = {"oi_ratio_threshold": [2.0, 3.0]}

    def __init__(self, oi_ratio_threshold: float = 2.0, data_source=None):
        super().__init__(data_source)
        self.oi_ratio_threshold = oi_ratio_threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_commodity_futures_daily(symbol, end_date=end_date)
        if df is None or df.empty or len(df) < 100:
            return EMPTY
        close = df["close"].squeeze()
        vol = df["volume"].squeeze()
        oi = df["open_interest"].squeeze()
        ret = close.pct_change()
        vr = vol / (oi + 1)
        oi20 = oi.pct_change(20).replace([np.inf, -np.inf], np.nan)
        m20 = close.pct_change(20)
        hv20 = ret.rolling(20).std()
        sm = (oi20 * m20) / (hv20 + 1e-10)
        vrm = vr.rolling(20).mean()
        vrs = vr.rolling(20).std()
        coi = oi.diff(20)
        signals = []
        for i in range(40, len(df)):
            d = str(df.index[i].date())
            if (
                pd.notna(coi.iloc[i])
                and coi.iloc[i] > 0
                and (
                    i >= 60
                    and pd.notna(coi.iloc[i - 20])
                    and coi.iloc[i] > coi.iloc[i - 20] * 0.9
                )
            ):
                signals.append(
                    {
                        "date": d,
                        "type": "cum_oi_breakout",
                        "direction": "buy",
                        "strength": 0.8,
                        "metadata": {"coi": float(coi.iloc[i])},
                    }
                )
            if pd.notna(sm.iloc[i]):
                if sm.iloc[i] > 2.0:
                    signals.append(
                        {
                            "date": d,
                            "type": "smart_money_long",
                            "direction": "buy",
                            "strength": min(sm.iloc[i] / 4.0, 1.0),
                            "metadata": {"sm": float(sm.iloc[i])},
                        }
                    )
                elif sm.iloc[i] < -2.0:
                    signals.append(
                        {
                            "date": d,
                            "type": "smart_money_short",
                            "direction": "sell",
                            "strength": min(abs(sm.iloc[i]) / 4.0, 1.0),
                            "metadata": {"sm": float(sm.iloc[i])},
                        }
                    )
            if pd.notna(vr.iloc[i]) and pd.notna(vrm.iloc[i]) and pd.notna(vrs.iloc[i]):
                z = (vr.iloc[i] - vrm.iloc[i]) / (vrs.iloc[i] + 1e-10)
                if (
                    z > self.oi_ratio_threshold
                    and pd.notna(ret.iloc[i])
                    and ret.iloc[i] > 0
                ):
                    signals.append(
                        {
                            "date": d,
                            "type": "vol_oi_ratio_spike",
                            "direction": "buy",
                            "strength": min(z / 5.0, 1.0),
                            "metadata": {"z": float(z)},
                        }
                    )
        return pd.DataFrame(signals) if signals else EMPTY


class CommodityBreakoutSignal(SignalBase):
    """价格突破信号"""

    name = "commodity_breakout"
    signal_type = "breakthrough"
    description = "商品期货突破信号"
    tags: ClassVar[list[str]] = ["futures", "breakthrough"]

    def __init__(self, window: int = 10, vol_confirm: float = 1.2, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.vol_confirm = vol_confirm

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_commodity_futures_daily(symbol, end_date=end_date)
        if df is None or df.empty or len(df) < self.window * 2 + 10:
            return EMPTY
        close = df["close"].squeeze()
        vol = df["volume"].squeeze()
        rh = close.rolling(self.window).max().shift(1)
        rl = close.rolling(self.window).min().shift(1)
        vm = vol.rolling(self.window).mean()
        signals = []
        for i in range(self.window, len(df)):
            d = str(df.index[i].date())
            if pd.notna(rh.iloc[i]) and close.iloc[i] > rh.iloc[i]:
                vs = (
                    pd.notna(vm.iloc[i]) and vol.iloc[i] > vm.iloc[i] * self.vol_confirm
                )
                signals.append(
                    {
                        "date": d,
                        "type": "bullish_breakout",
                        "direction": "buy",
                        "strength": 0.9 if vs else 0.6,
                        "metadata": {
                            "price": float(close.iloc[i]),
                            "vol_confirm": bool(vs),
                        },
                    }
                )
            elif pd.notna(rl.iloc[i]) and close.iloc[i] < rl.iloc[i]:
                signals.append(
                    {
                        "date": d,
                        "type": "bearish_breakout",
                        "direction": "sell",
                        "strength": 0.9,
                        "metadata": {"price": float(close.iloc[i])},
                    }
                )
        return pd.DataFrame(signals) if signals else EMPTY


class CommodityMACDSignal(SignalBase):
    """MACD 金叉死叉"""

    name = "commodity_macd"
    signal_type = "cross"
    description = "商品期货MACD交叉信号"
    tags: ClassVar[list[str]] = ["futures", "macd"]
    param_grid: ClassVar[dict[str, list]] = {"fast": [12], "slow": [26], "signal": [9]}

    def __init__(
        self, fast: int = 12, slow: int = 26, signal: int = 9, data_source=None
    ):
        super().__init__(data_source)
        self.fast = fast
        self.slow = slow
        self.signal = signal

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_commodity_futures_daily(symbol, end_date=end_date)
        if df is None or df.empty or len(df) < self.slow + 10:
            return EMPTY
        close = df["close"].squeeze()
        ef = close.ewm(span=self.fast).mean()
        es = close.ewm(span=self.slow).mean()
        hist = (ef - es) - (ef - es).ewm(span=self.signal).mean()
        signals = []
        for i in range(2, len(df)):
            d = str(df.index[i].date())
            if pd.notna(hist.iloc[i]) and pd.notna(hist.iloc[i - 1]):
                if hist.iloc[i] > 0 and hist.iloc[i - 1] <= 0:
                    signals.append(
                        {
                            "date": d,
                            "type": "macd_bullish_cross",
                            "direction": "buy",
                            "strength": 0.7,
                            "metadata": {"hist": float(hist.iloc[i])},
                        }
                    )
                elif hist.iloc[i] < 0 and hist.iloc[i - 1] >= 0:
                    signals.append(
                        {
                            "date": d,
                            "type": "macd_bearish_cross",
                            "direction": "sell",
                            "strength": 0.7,
                            "metadata": {"hist": float(hist.iloc[i])},
                        }
                    )
        return pd.DataFrame(signals) if signals else EMPTY


class CommodityDivergenceSignal(SignalBase):
    """MACD/RSI 背离"""

    name = "commodity_divergence"
    signal_type = "divergence"
    description = "商品期货背离信号"
    tags: ClassVar[list[str]] = ["futures", "divergence"]

    def __init__(self, window: int = 20, data_source=None):
        super().__init__(data_source)
        self.window = window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_commodity_futures_daily(symbol, end_date=end_date)
        if df is None or df.empty or len(df) < self.window * 2 + 10:
            return EMPTY
        close = df["close"].squeeze()
        ef = close.ewm(span=12).mean()
        es = close.ewm(span=26).mean()
        hist = (ef - es) - (ef - es).ewm(span=9).mean()
        ret = close.pct_change()
        g = ret.where(ret > 0, 0).rolling(14).mean()
        l = (-ret.where(ret < 0, 0)).rolling(14).mean()
        rsi = 100 - 100 / (1 + g / (l + 1e-10))
        signals = []
        for i in range(self.window, len(df)):
            d = str(df.index[i].date())
            j = i - self.window
            if (
                pd.notna(close.iloc[j])
                and pd.notna(hist.iloc[j])
                and pd.notna(close.iloc[i])
                and pd.notna(hist.iloc[i])
            ):
                if close.iloc[i] < close.iloc[j] and hist.iloc[i] > hist.iloc[j]:
                    signals.append(
                        {
                            "date": d,
                            "type": "macd_bullish_div",
                            "direction": "buy",
                            "strength": 0.8,
                            "metadata": {},
                        }
                    )
            if (
                pd.notna(rsi.iloc[j])
                and pd.notna(rsi.iloc[i])
                and pd.notna(close.iloc[j])
                and pd.notna(close.iloc[i])
            ):
                if close.iloc[i] < close.iloc[j] and rsi.iloc[i] > rsi.iloc[j]:
                    signals.append(
                        {
                            "date": d,
                            "type": "rsi_bullish_div",
                            "direction": "buy",
                            "strength": 0.7,
                            "metadata": {},
                        }
                    )
        return pd.DataFrame(signals) if signals else EMPTY
