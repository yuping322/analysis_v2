from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from ..indicators import ema, ma
from .base import SignalBase

logger = logging.getLogger(__name__)

_index_components_cache: dict[tuple[str, str], tuple[float, list[str]]] = {}
_INDEX_CACHE_TTL = 300.0


def _get_index_components_cached(
    data_source, index_symbol: str, date: str
) -> list[str]:
    cache_key = (index_symbol, date)
    now = time.time()
    entry = _index_components_cache.get(cache_key)
    if entry is not None:
        ts, result = entry
        if now - ts < _INDEX_CACHE_TTL:
            return result
        del _index_components_cache[cache_key]
    result = data_source.get_index_components(index_symbol, date=date)
    _index_components_cache[cache_key] = (now, result)
    return result


class AdvanceDeclineSignal(SignalBase):
    name = "adl_divergence"
    signal_type = "market_breadth"
    description = "ADL与指数背离信号"

    def __init__(self, lookback: int = 60, data_source=None):
        super().__init__(data_source)
        self.lookback = lookback

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        calendar = self.data_source.get_trading_calendar(
            start_date=None, end_date=end_date
        )
        if calendar is None or calendar.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        if isinstance(calendar, pd.DatetimeIndex):
            calendar = pd.DataFrame({"date": calendar})
        calendar = calendar.sort_index()
        recent_dates = calendar.iloc[-self.lookback :]
        if isinstance(recent_dates.index, pd.DatetimeIndex):
            date_list = [d.strftime("%Y-%m-%d") for d in recent_dates.index]
        else:
            date_list = recent_dates.iloc[:, 0].tolist()

        adv_dec = []
        for d in date_list:
            try:
                spot = self.data_source.get_market_spot(d)
            except Exception:
                continue
            if spot is None or spot.empty or "change_pct" not in spot.columns:
                continue
            advances = int((spot["change_pct"] > 0).sum())
            declines = int((spot["change_pct"] < 0).sum())
            adv_dec.append({"date": d, "advances": advances, "declines": declines})

        if not adv_dec:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        adl_df = pd.DataFrame(adv_dec).sort_values("date")
        adl_df["net_adv"] = adl_df["advances"] - adl_df["declines"]
        adl_df["adl"] = adl_df["net_adv"].cumsum()

        index_df = self.data_source.get_index_daily(
            symbol="000300",
            start_date=adl_df["date"].iloc[0],
            end_date=adl_df["date"].iloc[-1],
        )
        if index_df is None or index_df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        if "date" in index_df.columns:
            index_df = index_df.set_index("date")
        index_df = index_df.sort_index()
        index_df.index = pd.to_datetime(index_df.index)
        adl_df["date_dt"] = pd.to_datetime(adl_df["date"])

        merged = pd.merge(
            adl_df,
            index_df[["close"]],
            left_on="date_dt",
            right_index=True,
            how="inner",
        )

        if len(merged) < 10:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        signals = []
        for i in range(5, len(merged)):
            recent = merged.iloc[: i + 1]
            idx_high = recent["close"].max()
            idx_low = recent["close"].min()
            curr_idx = recent["close"].iloc[-1]
            curr_adl = recent["adl"].iloc[-1]
            prev_adl_max = recent["adl"].iloc[:-1].max()
            prev_adl_min = recent["adl"].iloc[:-1].min()

            if curr_idx >= idx_high and curr_adl < prev_adl_max:
                strength = min(
                    (curr_idx - recent["close"].iloc[-2])
                    / recent["close"].iloc[-2]
                    * 10,
                    1.0,
                )
                signals.append(
                    {
                        "date": recent["date"].iloc[-1],
                        "type": "bearish_divergence",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {
                            "index_close": curr_idx,
                            "adl": curr_adl,
                            "prev_adl_max": prev_adl_max,
                        },
                    }
                )
            elif curr_idx <= idx_low and curr_adl > prev_adl_min:
                strength = min(
                    (recent["close"].iloc[-2] - curr_idx)
                    / recent["close"].iloc[-2]
                    * 10,
                    1.0,
                )
                signals.append(
                    {
                        "date": recent["date"].iloc[-1],
                        "type": "bullish_divergence",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {
                            "index_close": curr_idx,
                            "adl": curr_adl,
                            "prev_adl_min": prev_adl_min,
                        },
                    }
                )

        return pd.DataFrame(signals)


class McClellanOscSignal(SignalBase):
    name = "mcclellan"
    signal_type = "market_breadth"
    description = "McClellan振荡器"

    def __init__(self, ema_fast: int = 19, ema_slow: int = 39, data_source=None):
        super().__init__(data_source)
        self.ema_fast = ema_fast
        self.ema_slow = ema_slow

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        calendar = self.data_source.get_trading_calendar(
            start_date=None, end_date=end_date
        )
        if calendar is None or calendar.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        if isinstance(calendar, pd.DatetimeIndex):
            calendar = pd.DataFrame({"date": calendar})
        calendar = calendar.sort_index()
        need = self.ema_slow * 3 + 10
        recent_dates = calendar.iloc[-need:]
        if isinstance(recent_dates.index, pd.DatetimeIndex):
            date_list = [d.strftime("%Y-%m-%d") for d in recent_dates.index]
        else:
            date_list = recent_dates.iloc[:, 0].tolist()

        adv_dec = []
        for d in date_list:
            try:
                spot = self.data_source.get_market_spot(d)
            except Exception:
                continue
            if spot is None or spot.empty or "change_pct" not in spot.columns:
                continue
            advances = int((spot["change_pct"] > 0).sum())
            declines = int((spot["change_pct"] < 0).sum())
            adv_dec.append({"date": d, "net_adv": advances - declines})

        if not adv_dec:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        df = pd.DataFrame(adv_dec).sort_values("date")
        net_adv = df["net_adv"]
        osc = ema(net_adv, self.ema_fast) - ema(net_adv, self.ema_slow)

        signals = []
        for i in range(self.ema_slow, len(df)):
            date = df["date"].iloc[i]
            val = osc.iloc[i]
            prev_val = osc.iloc[i - 1]
            if pd.isna(val):
                continue

            if val > 100:
                strength = min((val - 100) / 100, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "overbought_buffer",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {"mcclellan_osc": val},
                    }
                )
            elif val < -100:
                strength = min((-val - 100) / 100, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "oversold_buffer",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {"mcclellan_osc": val},
                    }
                )

            if val > 0 and prev_val <= 0:
                signals.append(
                    {
                        "date": date,
                        "type": "cross_above_zero",
                        "direction": "buy",
                        "strength": min(val / 100, 1.0),
                        "metadata": {"mcclellan_osc": val},
                    }
                )
            elif val < 0 and prev_val >= 0:
                signals.append(
                    {
                        "date": date,
                        "type": "cross_below_zero",
                        "direction": "sell",
                        "strength": min(-val / 100, 1.0),
                        "metadata": {"mcclellan_osc": val},
                    }
                )

        return pd.DataFrame(signals)


class StocksAboveMASignal(SignalBase):
    name = "above_ma_ratio"
    signal_type = "market_breadth"
    description = "均线上方股票占比"

    def __init__(self, ma_list=None, sample_pct: float = 0.3, data_source=None):
        super().__init__(data_source)
        self.ma_list = ma_list if ma_list is not None else [20, 50, 200]
        self.sample_pct = sample_pct

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        components = _get_index_components_cached(self.data_source, "000300", end_date)
        if not components:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        sample_size = max(1, int(len(components) * self.sample_pct))
        rng = np.random.default_rng(42)
        sampled = rng.choice(components, size=sample_size, replace=False).tolist()

        above_counts = dict.fromkeys(self.ma_list, 0)
        total_valid = 0

        for sym in sampled:
            try:
                df = self.data_source.get_stock_daily(
                    sym, end_date=end_date, count=max(self.ma_list) + 10
                )
            except Exception:
                continue
            if df is None or df.empty or len(df) < max(self.ma_list):
                continue
            close = df["close"]
            total_valid += 1
            for ma_period in self.ma_list:
                ma_val = ma(close, ma_period)
                if not pd.isna(ma_val.iloc[-1]) and close.iloc[-1] > ma_val.iloc[-1]:
                    above_counts[ma_period] += 1

        if total_valid == 0:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        signals = []
        for ma_period in self.ma_list:
            pct = above_counts[ma_period] / total_valid * 100
            weight = ma_period / 200.0
            if pct > 80:
                strength = min((pct - 80) / 20 * weight, 1.0)
                signals.append(
                    {
                        "date": end_date,
                        "type": "overextended",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {
                            "ma_period": ma_period,
                            "pct_above": pct,
                            "total": total_valid,
                        },
                    }
                )
            elif pct < 20:
                strength = min((20 - pct) / 20 * weight, 1.0)
                signals.append(
                    {
                        "date": end_date,
                        "type": "oversold",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {
                            "ma_period": ma_period,
                            "pct_above": pct,
                            "total": total_valid,
                        },
                    }
                )

        return pd.DataFrame(signals)


class NewHighLowRatioSignal(SignalBase):
    name = "nhl_ratio"
    signal_type = "market_breadth"
    description = "创新高新低比率"

    def __init__(self, window: int = 50, data_source=None):
        super().__init__(data_source)
        self.window = window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        components = _get_index_components_cached(self.data_source, "000300", end_date)
        if not components:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        sample_size = max(1, min(len(components), 100))
        rng = np.random.default_rng(42)
        sampled = rng.choice(components, size=sample_size, replace=False).tolist()

        new_high_count = 0
        new_low_count = 0
        total_valid = 0

        for sym in sampled:
            try:
                df = self.data_source.get_stock_daily(
                    sym, end_date=end_date, count=self.window + 5
                )
            except Exception:
                continue
            if df is None or df.empty or len(df) < self.window:
                continue
            close = df["close"]
            total_valid += 1
            max_except_last = close.iloc[:-1].max()
            min_except_last = close.iloc[:-1].min()
            if close.iloc[-1] >= max_except_last:
                new_high_count += 1
            if close.iloc[-1] <= min_except_last:
                new_low_count += 1

        if total_valid == 0:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        signals = []
        ratio_high = new_high_count / max(new_low_count, 1)
        ratio_low = new_low_count / max(new_high_count, 1)

        if ratio_high > 5:
            strength = min(ratio_high / 10, 1.0)
            signals.append(
                {
                    "date": end_date,
                    "type": "breadth_thrust",
                    "direction": "buy",
                    "strength": strength,
                    "metadata": {
                        "new_high": new_high_count,
                        "new_low": new_low_count,
                        "ratio": ratio_high,
                        "total": total_valid,
                    },
                }
            )
        if ratio_low > 5:
            strength = min(ratio_low / 10, 1.0)
            signals.append(
                {
                    "date": end_date,
                    "type": "breadth_collapse",
                    "direction": "sell",
                    "strength": strength,
                    "metadata": {
                        "new_high": new_high_count,
                        "new_low": new_low_count,
                        "ratio": ratio_low,
                        "total": total_valid,
                    },
                }
            )

        return pd.DataFrame(signals)


class MarketBreadthThrust(SignalBase):
    name = "breadth_thrust"
    signal_type = "market_breadth"
    description = "市场宽度推力信号"

    def __init__(
        self,
        window: int = 10,
        from_pct: float = 40,
        to_pct: float = 60,
        data_source=None,
    ):
        super().__init__(data_source)
        self.window = window
        self.from_pct = from_pct
        self.to_pct = to_pct

    def _calc_pct_above_ma50(self, date: str) -> float:
        components = _get_index_components_cached(self.data_source, "000300", date)
        if not components:
            return 50.0
        sample_size = max(1, int(len(components) * 0.3))
        rng = np.random.default_rng(42)
        sampled = rng.choice(components, size=sample_size, replace=False).tolist()
        above = 0
        total = 0
        for sym in sampled:
            try:
                df = self.data_source.get_stock_daily(sym, end_date=date, count=60)
            except Exception:
                continue
            if df is None or df.empty or len(df) < 50:
                continue
            close = df["close"]
            ma50 = ma(close, 50)
            if not pd.isna(ma50.iloc[-1]):
                total += 1
                if close.iloc[-1] > ma50.iloc[-1]:
                    above += 1
        if total == 0:
            return 50.0
        return above / total * 100

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        calendar = self.data_source.get_trading_calendar(
            start_date=None, end_date=end_date
        )
        if calendar is None or calendar.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        calendar = calendar.sort_index()
        lookback = self.window * 3
        recent_dates = calendar.iloc[-lookback:]
        if isinstance(recent_dates.index, pd.DatetimeIndex):
            date_list = [d.strftime("%Y-%m-%d") for d in recent_dates.index]
        else:
            date_list = recent_dates.iloc[:, 0].tolist()

        ratios = []
        for d in date_list:
            pct = self._calc_pct_above_ma50(d)
            ratios.append({"date": d, "pct_above_ma50": pct})

        if not ratios:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        df = pd.DataFrame(ratios).sort_values("date")
        signals = []
        for i in range(self.window, len(df)):
            window_start = df["pct_above_ma50"].iloc[i - self.window]
            window_current = df["pct_above_ma50"].iloc[i]
            if window_start < self.from_pct and window_current > self.to_pct:
                strength = min(
                    (window_current - self.to_pct) / (100 - self.to_pct), 1.0
                )
                signals.append(
                    {
                        "date": df["date"].iloc[i],
                        "type": "thrust",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {
                            "pct_before": window_start,
                            "pct_after": window_current,
                            "window": self.window,
                        },
                    }
                )

        return pd.DataFrame(signals)


class TRINSignal(SignalBase):
    name = "trin_arms"
    signal_type = "market_breadth"
    description = "TRIN阿姆斯指标"

    def __init__(self, lookback: int = 30, data_source=None):
        super().__init__(data_source)
        self.lookback = lookback

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        calendar = self.data_source.get_trading_calendar(
            start_date=None, end_date=end_date
        )
        if calendar is None or calendar.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        calendar = calendar.sort_index()
        recent_dates = calendar.iloc[-self.lookback :]
        if isinstance(recent_dates.index, pd.DatetimeIndex):
            date_list = [d.strftime("%Y-%m-%d") for d in recent_dates.index]
        else:
            date_list = recent_dates.iloc[:, 0].tolist()

        signals = []
        for d in date_list:
            try:
                spot = self.data_source.get_market_spot(d)
            except Exception:
                continue
            if spot is None or spot.empty:
                continue
            if "change_pct" not in spot.columns or "volume" not in spot.columns:
                continue

            advancing = spot[spot["change_pct"] > 0]
            declining = spot[spot["change_pct"] < 0]
            advances = len(advancing)
            declines = len(declining)
            adv_volume = advancing["volume"].sum()
            dec_volume = declining["volume"].sum()

            if advances == 0 or declines == 0 or adv_volume == 0 or dec_volume == 0:
                continue

            adv_dec_ratio = advances / declines
            vol_ratio = adv_volume / dec_volume
            if vol_ratio == 0:
                continue
            trin = adv_dec_ratio / vol_ratio

            if trin < 0.5:
                strength = min((0.5 - trin) / 0.5, 1.0)
                signals.append(
                    {
                        "date": d,
                        "type": "extreme_bullish",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {
                            "trin": trin,
                            "advances": advances,
                            "declines": declines,
                        },
                    }
                )
            elif trin < 0.7:
                strength = min((0.7 - trin) / 0.7, 0.5)
                signals.append(
                    {
                        "date": d,
                        "type": "bullish",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {
                            "trin": trin,
                            "advances": advances,
                            "declines": declines,
                        },
                    }
                )
            elif trin > 1.5:
                strength = min((trin - 1.5) / 1.5, 1.0)
                signals.append(
                    {
                        "date": d,
                        "type": "extreme_bearish",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {
                            "trin": trin,
                            "advances": advances,
                            "declines": declines,
                        },
                    }
                )
            elif trin > 1.3:
                strength = min((trin - 1.3) / 1.3, 0.5)
                signals.append(
                    {
                        "date": d,
                        "type": "bearish",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {
                            "trin": trin,
                            "advances": advances,
                            "declines": declines,
                        },
                    }
                )

        return pd.DataFrame(signals)


__all__ = [
    "AdvanceDeclineSignal",
    "MarketBreadthThrust",
    "McClellanOscSignal",
    "NewHighLowRatioSignal",
    "StocksAboveMASignal",
    "TRINSignal",
    "IndustryNewHighLowSignal",
]


class IndustryNewHighLowSignal(SignalBase):
    name = "industry_new_high_low"
    signal_type = "market_breadth"
    description = "行业新高新低统计信号"
    timeframe = "daily"

    def __init__(self, window: int = 20, data_source=None):
        super().__init__(data_source)
        self.window = window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            stat = self.data_source.get_new_high_low_stat()
            if stat is None or stat.empty:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            signals = []
            for _, row in stat.iterrows():
                high_count = int(row.get("high_count", 0))
                low_count = int(row.get("low_count", 0))
                total_stocks = int(row.get("total_stocks", 0))
                if total_stocks == 0:
                    continue

                net_ratio = float((high_count - low_count) / total_stocks)
                strength = min(abs(net_ratio) * 5.0, 1.0)
                date_str = str(row.get("date", ""))

                if net_ratio > 0.1:
                    signals.append(
                        {
                            "date": date_str,
                            "type": "broad_market_high",
                            "direction": "buy",
                            "strength": strength,
                            "metadata": {
                                "high_count": high_count,
                                "low_count": low_count,
                                "total": total_stocks,
                                "net_ratio": net_ratio,
                            },
                        }
                    )
                elif net_ratio < -0.1:
                    signals.append(
                        {
                            "date": date_str,
                            "type": "broad_market_low",
                            "direction": "sell",
                            "strength": strength,
                            "metadata": {
                                "high_count": high_count,
                                "low_count": low_count,
                                "total": total_stocks,
                                "net_ratio": net_ratio,
                            },
                        }
                    )

            if symbol and (
                symbol.endswith(".SH")
                or symbol.endswith(".SZ")
                or symbol.endswith(".BJ")
            ):
                try:
                    components = self.data_source.get_index_components(
                        symbol, date=end_date
                    )
                    if components:
                        comp_high = 0
                        comp_low = 0
                        comp_total = 0
                        for comp in components:
                            try:
                                df = self.data_source.get_stock_daily(
                                    comp, end_date=end_date, count=self.window + 5
                                )
                            except Exception:
                                continue
                            if df is None or df.empty or len(df) < self.window:
                                continue
                            close = df["close"]
                            comp_total += 1
                            max_except_last = close.iloc[:-1].max()
                            min_except_last = close.iloc[:-1].min()
                            if close.iloc[-1] >= max_except_last:
                                comp_high += 1
                            if close.iloc[-1] <= min_except_last:
                                comp_low += 1

                        if comp_total > 0:
                            comp_net_ratio = float(
                                (comp_high - comp_low) / comp_total
                            )
                            comp_strength = min(abs(comp_net_ratio) * 5.0, 1.0)
                            date_str = str(end_date) if end_date else ""

                            if comp_net_ratio > 0.1:
                                signals.append(
                                    {
                                        "date": date_str,
                                        "type": "industry_new_high",
                                        "direction": "buy",
                                        "strength": comp_strength,
                                        "metadata": {
                                            "high_count": comp_high,
                                            "low_count": comp_low,
                                            "total": comp_total,
                                            "net_ratio": comp_net_ratio,
                                        },
                                    }
                                )
                            elif comp_net_ratio < -0.1:
                                signals.append(
                                    {
                                        "date": date_str,
                                        "type": "industry_new_low",
                                        "direction": "sell",
                                        "strength": comp_strength,
                                        "metadata": {
                                            "high_count": comp_high,
                                            "low_count": comp_low,
                                            "total": comp_total,
                                            "net_ratio": comp_net_ratio,
                                        },
                                    }
                                )
                except Exception:
                    pass

            return pd.DataFrame(signals)
        except Exception:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
