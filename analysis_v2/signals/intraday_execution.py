"""
实盘级分钟线执行与日内结构信号模块 (Intraday Execution & T+0 Structure Signals)

摒弃“把日线均线/RSI照搬到5分钟线”的噪声做法，将分钟线重新定位为两类真实可用场景：
1. IntradayVWAPExecutor      — A股 T+1 盘中择优执行器（规避开盘情绪脉冲，回踩 VWAP 企稳成交，降低滑点）
2. IntradayORBSignal         — 开盘区间突破 (Opening Range Breakout 30m) + 同日收盘平仓（适配 T+0 ETF/期货）
3. IntradayVWAPReversionSignal — 日内 VWAP Z-Score 偏离回归（适配 T+0 ETF / 底仓做 T）
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import SignalBase, SignalRegistry


@dataclass
class ExecutionComparison:
    """单次日内择优执行 vs 开盘市价成交的对比结果。"""

    trade_date: str
    side: str
    open_price: float
    exec_price: float
    exec_time: str
    close_price: float
    saved_bps: float  # 正值表示优于开盘价成交（买入更便宜 / 卖出更高）
    triggered_by: str


class IntradayVWAPExecutor:
    """A股 T+1 盘中择优执行器。

    买入逻辑（规避 09:30-09:45 情绪冲高）：
      1. 跳过开盘前 skip_bars 根 5 分钟 K 线（默认 3 根 = 15 分钟）；
      2. 追踪日内累计 VWAP；
      3. 当价格回踩至 VWAP 下方（close <= vwap * (1 + vwap_tol)）且出现止跌企稳
         （阳线 close >= open 或下影线长于实体），触发成交；
      4. 若全天未触发回踩，则在尾盘 fallback_idx（14:45）按市价完成执行。

    卖出逻辑（对称）：
      1. 跳过前 skip_bars 根 5 分钟 K 线；
      2. 当价格反抽至 VWAP 上方（close >= vwap * (1 - vwap_tol)）且出现滞涨阴线，触发卖出；
      3. 否则在尾盘 fallback_idx 成交。
    """

    def __init__(
        self,
        skip_bars: int = 3,
        vwap_tol: float = 0.001,
        fallback_bar_offset: int = 3,
    ):
        self.skip_bars = skip_bars
        self.vwap_tol = vwap_tol
        self.fallback_bar_offset = fallback_bar_offset

    def execute_day(
        self, day_df: pd.DataFrame, side: str = "buy", trade_date: str = ""
    ) -> ExecutionComparison | None:
        if day_df.empty or len(day_df) < self.skip_bars + 5:
            return None

        df = day_df.reset_index(drop=True)
        opens = df["open"].astype(float).to_numpy()
        highs = df["high"].astype(float).to_numpy()
        lows = df["low"].astype(float).to_numpy()
        closes = df["close"].astype(float).to_numpy()
        vols = df["volume"].astype(float).fillna(0.0).to_numpy()

        open_px = float(opens[0])
        close_px = float(closes[-1])
        if open_px <= 0:
            return None

        typical = (highs + lows + closes) / 3.0
        cum_pv = np.cumsum(typical * vols)
        cum_v = np.cumsum(vols)
        vwap = np.where(cum_v > 0, cum_pv / cum_v, closes)

        fallback_idx = max(self.skip_bars, len(df) - self.fallback_bar_offset)
        exec_idx = fallback_idx
        reason = "fallback_twap_close"

        for i in range(self.skip_bars, fallback_idx):
            body = abs(closes[i] - opens[i])
            lower_wick = min(opens[i], closes[i]) - lows[i]
            upper_wick = highs[i] - max(opens[i], closes[i])

            if side == "buy":
                stabilizing = (closes[i] >= opens[i]) or (lower_wick > body * 1.2)
                if closes[i] <= vwap[i] * (1.0 + self.vwap_tol) and stabilizing:
                    exec_idx = i
                    reason = "vwap_pullback_stabilize"
                    break
            else:
                stalling = (closes[i] <= opens[i]) or (upper_wick > body * 1.2)
                if closes[i] >= vwap[i] * (1.0 - self.vwap_tol) and stalling:
                    exec_idx = i
                    reason = "vwap_rebound_stall"
                    break

        exec_px = float(closes[exec_idx])
        exec_time = str(df["day"].iloc[exec_idx]) if "day" in df.columns else str(exec_idx)
        if side == "buy":
            saved_bps = (open_px - exec_px) / open_px * 10000.0
        else:
            saved_bps = (exec_px - open_px) / open_px * 10000.0

        return ExecutionComparison(
            trade_date=trade_date,
            side=side,
            open_price=open_px,
            exec_price=exec_px,
            exec_time=exec_time,
            close_price=close_px,
            saved_bps=float(saved_bps),
            triggered_by=reason,
        )


@SignalRegistry.register
class IntradayORBSignal(SignalBase):
    """日内开盘区间突破信号 (Opening Range Breakout, 30分钟)。

    适配 T+0 ETF / 期货 / 底仓做 T：
    - 计算每日开盘前 range_bars 根 5 分钟线（默认 6 根 = 30 分钟）的高低区间 [OR_low, OR_high]；
    - 之后在收盘前 30 分钟以前，价格放量突破 OR_high（>= 1.2x 当日均量）→ buy；
    - 放量跌破 OR_low → sell；每日最多触发一次，避免反复刷单。
    """

    name = "minute_orb_breakout"
    signal_type = "intraday_structure"
    description = "日内30分钟开盘区间放量突破信号(ORB)"
    timeframe = "minute"

    def __init__(
        self,
        range_bars: int = 6,
        min_vol_ratio: float = 1.2,
        min_range_pct: float = 0.002,
        data_source=None,
    ):
        super().__init__(data_source)
        self.range_bars = range_bars
        self.min_vol_ratio = min_vol_ratio
        self.min_range_pct = min_range_pct

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_minute(symbol, date=end_date, freq="5min")
        return self.detect_from_df(df)

    def detect_from_df(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = ["date", "type", "direction", "strength", "metadata"]
        if df.empty or len(df) < self.range_bars + 4:
            return pd.DataFrame(columns=cols)

        work = df.copy()
        if "day" in work.columns:
            work["_ts"] = pd.to_datetime(work["day"])
        else:
            work["_ts"] = pd.to_datetime(work.index)
        work["_d"] = work["_ts"].dt.date

        signals = []
        for _, grp in work.groupby("_d", sort=True):
            grp = grp.sort_values("_ts").reset_index(drop=True)
            if len(grp) < self.range_bars + 6:
                continue
            or_high = float(grp["high"].iloc[: self.range_bars].astype(float).max())
            or_low = float(grp["low"].iloc[: self.range_bars].astype(float).min())
            if or_low <= 0 or (or_high - or_low) / or_low < self.min_range_pct:
                continue

            vols = grp["volume"].astype(float)
            # 只在 14:30 之前开仓（留出至少 6 根 5min bar 兑现并同日平仓）
            for i in range(self.range_bars, len(grp) - 6):
                avg_v = float(vols.iloc[:i].mean())
                if avg_v <= 0:
                    continue
                vr = float(vols.iloc[i]) / avg_v
                cl = float(grp["close"].iloc[i])
                if cl > or_high and vr >= self.min_vol_ratio:
                    strength = float(np.clip((cl / or_high - 1.0) * 100.0 + 0.4, 0.4, 1.0))
                    signals.append(
                        {
                            "date": grp["_ts"].iloc[i],
                            "type": "orb_bullish_breakout",
                            "direction": "buy",
                            "strength": strength,
                            "metadata": {"or_high": or_high, "or_low": or_low, "vol_ratio": vr},
                        }
                    )
                    break
                if cl < or_low and vr >= self.min_vol_ratio:
                    strength = float(np.clip((1.0 - cl / or_low) * 100.0 + 0.4, 0.4, 1.0))
                    signals.append(
                        {
                            "date": grp["_ts"].iloc[i],
                            "type": "orb_bearish_breakdown",
                            "direction": "sell",
                            "strength": strength,
                            "metadata": {"or_high": or_high, "or_low": or_low, "vol_ratio": vr},
                        }
                    )
                    break

        return pd.DataFrame(signals, columns=cols) if signals else pd.DataFrame(columns=cols)


@SignalRegistry.register
class IntradayVWAPReversionSignal(SignalBase):
    """日内 VWAP 偏离 Z-Score 均值回归信号（适配 T+0 ETF / 底仓做 T）。"""

    name = "minute_vwap_reversion"
    signal_type = "intraday_structure"
    description = "日内VWAP偏离Z-Score均值回归信号"
    timeframe = "minute"

    def __init__(
        self,
        z_threshold: float = 2.0,
        min_bars: int = 12,
        data_source=None,
    ):
        super().__init__(data_source)
        self.z_threshold = z_threshold
        self.min_bars = min_bars

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_minute(symbol, date=end_date, freq="5min")
        return self.detect_from_df(df)

    def detect_from_df(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = ["date", "type", "direction", "strength", "metadata"]
        if df.empty or len(df) < self.min_bars + 4:
            return pd.DataFrame(columns=cols)

        work = df.copy()
        if "day" in work.columns:
            work["_ts"] = pd.to_datetime(work["day"])
        else:
            work["_ts"] = pd.to_datetime(work.index)
        work["_d"] = work["_ts"].dt.date

        signals = []
        for _, grp in work.groupby("_d", sort=True):
            grp = grp.sort_values("_ts").reset_index(drop=True)
            if len(grp) < self.min_bars + 6:
                continue
            closes = grp["close"].astype(float).to_numpy()
            highs = grp["high"].astype(float).to_numpy()
            lows = grp["low"].astype(float).to_numpy()
            vols = grp["volume"].astype(float).fillna(0.0).to_numpy()
            typical = (highs + lows + closes) / 3.0
            cum_v = np.cumsum(vols)
            vwap = np.where(cum_v > 0, np.cumsum(typical * vols) / cum_v, closes)
            dev = (closes - vwap) / np.where(vwap > 0, vwap, 1.0)

            for i in range(self.min_bars, len(grp) - 6):
                std = float(np.std(dev[: i + 1]))
                if std <= 1e-6:
                    continue
                z = float(dev[i] / std)
                if z <= -self.z_threshold:
                    signals.append(
                        {
                            "date": grp["_ts"].iloc[i],
                            "type": "vwap_oversold_reversion",
                            "direction": "buy",
                            "strength": float(np.clip(abs(z) / 3.0, 0.4, 1.0)),
                            "metadata": {"z_score": z, "vwap": float(vwap[i])},
                        }
                    )
                    break
                if z >= self.z_threshold:
                    signals.append(
                        {
                            "date": grp["_ts"].iloc[i],
                            "type": "vwap_overbought_reversion",
                            "direction": "sell",
                            "strength": float(np.clip(abs(z) / 3.0, 0.4, 1.0)),
                            "metadata": {"z_score": z, "vwap": float(vwap[i])},
                        }
                    )
                    break

        return pd.DataFrame(signals, columns=cols) if signals else pd.DataFrame(columns=cols)
