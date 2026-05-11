from __future__ import annotations

import pandas as pd

from .base import SignalBase


class MonthEffectSignal(SignalBase):
    name = "month_effect"
    signal_type = "calendar"
    description = "月历效应信号"

    def __init__(self, strength: float = 0.6, data_source=None):
        super().__init__(data_source)
        self._strength = strength

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        end = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
        month_start = end.replace(day=1)
        month_end = month_start + pd.offsets.MonthEnd(0)
        cal_start = (month_start - pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d")
        cal_end = (month_end + pd.offsets.MonthEnd(1)).strftime("%Y-%m-%d")
        cal = self.data_source.get_trading_calendar(
            start_date=cal_start, end_date=cal_end
        )
        if cal is None or len(cal) == 0:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        cal = pd.DatetimeIndex(cal)
        current_month_days = cal[
            (cal >= pd.Timestamp(month_start)) & (cal <= pd.Timestamp(month_end))
        ]
        if len(current_month_days) == 0:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        first_3 = current_month_days[:3]
        last_3 = current_month_days[-3:]
        signals = []
        for d in first_3:
            signals.append(
                {
                    "date": d,
                    "type": "month_start_inflow",
                    "direction": "buy",
                    "strength": self._strength,
                    "metadata": {
                        "effect": "month_start",
                        "trading_day": d.strftime("%Y-%m-%d"),
                    },
                }
            )
        for d in last_3:
            signals.append(
                {
                    "date": d,
                    "type": "month_end_window_dressing",
                    "direction": "buy",
                    "strength": self._strength,
                    "metadata": {
                        "effect": "month_end",
                        "trading_day": d.strftime("%Y-%m-%d"),
                    },
                }
            )
        return pd.DataFrame(signals)


class WeekdayEffectSignal(SignalBase):
    name = "weekday_effect"
    signal_type = "calendar"
    description = "周历效应信号"

    def __init__(self, strength: float = 0.4, data_source=None):
        super().__init__(data_source)
        self._strength = strength

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        end = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
        weekday = end.weekday()
        if weekday == 0:
            return pd.DataFrame(
                [
                    {
                        "date": end,
                        "type": "monday_sell_off",
                        "direction": "sell",
                        "strength": self._strength,
                        "metadata": {"weekday": "Monday"},
                    }
                ]
            )
        if weekday == 4:
            return pd.DataFrame(
                [
                    {
                        "date": end,
                        "type": "friday_speculation",
                        "direction": "buy",
                        "strength": self._strength,
                        "metadata": {"weekday": "Friday"},
                    }
                ]
            )
        if weekday == 2:
            return pd.DataFrame(
                [
                    {
                        "date": end,
                        "type": "wednesday_neutral",
                        "direction": "hold",
                        "strength": self._strength,
                        "metadata": {"weekday": "Wednesday"},
                    }
                ]
            )
        return pd.DataFrame(
            columns=["date", "type", "direction", "strength", "metadata"]
        )


class PreHolidaySignal(SignalBase):
    name = "pre_holiday"
    signal_type = "calendar"
    description = "节前效应信号"

    def __init__(self, days_before: int = 3, strength: float = 0.5, data_source=None):
        super().__init__(data_source)
        self.days_before = days_before
        self._strength = strength

    @staticmethod
    def _get_holiday_clusters(year: int) -> list:
        pd.Timestamp(f"{year}-01-01")
        pd.Timestamp(f"{year}-02-28")
        return [
            (
                pd.Timestamp(f"{year}-01-25"),
                pd.Timestamp(f"{year}-02-05"),
                "spring_festival",
            ),
            (
                pd.Timestamp(f"{year}-09-25"),
                pd.Timestamp(f"{year}-09-30"),
                "national_day",
            ),
            (pd.Timestamp(f"{year}-04-28"), pd.Timestamp(f"{year}-04-30"), "labor_day"),
            (pd.Timestamp(f"{year}-04-01"), pd.Timestamp(f"{year}-04-05"), "qingming"),
            (
                pd.Timestamp(f"{year}-05-28"),
                pd.Timestamp(f"{year}-06-05"),
                "dragon_boat",
            ),
            (
                pd.Timestamp(f"{year}-09-10"),
                pd.Timestamp(f"{year}-09-20"),
                "mid_autumn",
            ),
        ]

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        end = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
        year = end.year
        clusters = self._get_holiday_clusters(year)
        cal = self.data_source.get_trading_calendar(
            start_date=f"{year}-01-01", end_date=f"{year}-12-31"
        )
        if cal is None or len(cal) == 0:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        cal = pd.DatetimeIndex(cal)
        signals = []
        for cluster_start, cluster_end, holiday_name in clusters:
            cluster_days = cal[(cal >= cluster_start) & (cal <= cluster_end)]
            if len(cluster_days) == 0:
                continue
            first_day = cluster_days[0]
            idx = cal.get_loc(first_day)
            pre_days = cal[max(0, idx - self.days_before) : idx]
            for d in pre_days:
                signals.append(
                    {
                        "date": d,
                        "type": f"pre_{holiday_name}",
                        "direction": "sell",
                        "strength": self._strength,
                        "metadata": {
                            "holiday": holiday_name,
                            "cluster_start": cluster_start.strftime("%Y-%m-%d"),
                        },
                    }
                )
        if not signals:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        return pd.DataFrame(signals)


class ExpirationDaySignal(SignalBase):
    name = "expiration"
    signal_type = "calendar"
    description = "期权到期日信号"

    def __init__(self, strength: float = 0.5, data_source=None):
        super().__init__(data_source)
        self._strength = strength

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        end = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
        signals = []
        first_day = end.replace(day=1)
        third_friday = None
        for d in range(1, 32):
            try:
                day = first_day + pd.Timedelta(days=d - 1)
            except (ValueError, OverflowError):
                break
            if day.month != end.month:
                break
            if day.weekday() == 4 and (day.day - 1) // 7 == 2:
                third_friday = day
                break
        if third_friday is not None:
            if end.date() == third_friday.date():
                signals.append(
                    {
                        "date": end,
                        "type": "expiration_volatility",
                        "direction": "sell",
                        "strength": self._strength,
                        "metadata": {
                            "expiration_date": third_friday.strftime("%Y-%m-%d"),
                            "event": "options_expiration",
                        },
                    }
                )
            elif end.date() == (third_friday - pd.Timedelta(days=1)).date():
                signals.append(
                    {
                        "date": end,
                        "type": "pre_expiration",
                        "direction": "hold",
                        "strength": self._strength,
                        "metadata": {
                            "expiration_date": third_friday.strftime("%Y-%m-%d"),
                            "event": "day_before_expiration",
                        },
                    }
                )
        if not signals:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        return pd.DataFrame(signals)


class SeasonalPatternSignal(SignalBase):
    name = "seasonal"
    signal_type = "calendar"
    description = "季节效应信号"

    def __init__(
        self,
        years_lookback: int = 5,
        lookback_window: int = 10,
        win_rate: float = 0.70,
        data_source=None,
    ):
        super().__init__(data_source)
        self.years_lookback = years_lookback
        self.lookback_window = lookback_window
        self.win_rate = win_rate

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        end = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
        forward_returns = []
        for y in range(1, self.years_lookback + 1):
            hist_date = end - pd.DateOffset(years=y)
            try:
                hist_target = hist_date.replace(year=end.year - y)
            except ValueError:
                continue
            lookback_start = (
                hist_target - pd.Timedelta(days=self.lookback_window)
            ).strftime("%Y-%m-%d")
            lookback_end = (hist_target + pd.Timedelta(days=5)).strftime("%Y-%m-%d")
            try:
                df = self.data_source.get_index_daily(
                    "000300", start_date=lookback_start, end_date=lookback_end
                )
            except Exception:
                try:
                    df = self.data_source.get_stock_daily(
                        symbol, start_date=lookback_start, end_date=lookback_end
                    )
                except Exception:
                    continue
            if df is None or df.empty:
                continue
            close = df["close"] if "close" in df.columns else df.iloc[:, 0]
            if len(close) < 2:
                continue
            fwd_ret = close.iloc[-1] / close.iloc[0] - 1
            forward_returns.append(fwd_ret)
        if len(forward_returns) < 3:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        positive_ratio = sum(1 for r in forward_returns if r > 0) / len(forward_returns)
        negative_ratio = sum(1 for r in forward_returns if r < 0) / len(forward_returns)
        strength = min(abs(positive_ratio - 0.5) * 2, 1.0)
        if positive_ratio >= self.win_rate:
            return pd.DataFrame(
                [
                    {
                        "date": end,
                        "type": "seasonal_bullish",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {
                            "win_rate": positive_ratio,
                            "years_analyzed": len(forward_returns),
                        },
                    }
                ]
            )
        if negative_ratio >= self.win_rate:
            return pd.DataFrame(
                [
                    {
                        "date": end,
                        "type": "seasonal_bearish",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {
                            "win_rate": negative_ratio,
                            "years_analyzed": len(forward_returns),
                        },
                    }
                ]
            )
        return pd.DataFrame(
            columns=["date", "type", "direction", "strength", "metadata"]
        )


__all__ = [
    "ExpirationDaySignal",
    "MonthEffectSignal",
    "PreHolidaySignal",
    "SeasonalPatternSignal",
    "WeekdayEffectSignal",
]
