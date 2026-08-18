from __future__ import annotations

import pandas as pd
from scipy.stats import linregress

from ..indicators import ma
from .base import SignalBase


class PairsCointegrationSignal(SignalBase):
    name = "pairs_coint"
    signal_type = "hedging"
    description = "配对协整信号"

    def __init__(
        self,
        leg2_symbol: str | None = None,
        window: int = 60,
        entry_z: float = 2.0,
        data_source=None,
    ):
        super().__init__(data_source)
        self.leg2_symbol = leg2_symbol
        self.window = window
        self.entry_z = entry_z

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        if self.leg2_symbol is None:
            logger = __import__("logging").getLogger(__name__)
            logger.warning(
                "PairsCointegrationSignal requires leg2_symbol — skipping detection"
            )
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        df1 = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.window + 20
        )
        df2 = self.data_source.get_stock_daily(
            self.leg2_symbol, end_date=end_date, count=self.window + 20
        )
        if df1.empty or df2.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        p1 = df1["close"].rename("p1")
        p2 = df2["close"].rename("p2")
        merged = pd.concat([p1, p2], axis=1).dropna()
        if len(merged) < self.window:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        signals = []
        for i in range(self.window, len(merged)):
            window_data = merged.iloc[i - self.window : i]
            x = window_data["p2"].values
            y = window_data["p1"].values
            slope, _, _, _, _ = linregress(x, y)
            hedge_ratio = slope
            spread_i = merged["p1"].iloc[i] - hedge_ratio * merged["p2"].iloc[i]
            spread_window = (
                merged["p1"].iloc[i - self.window : i]
                - hedge_ratio * merged["p2"].iloc[i - self.window : i]
            )
            spread_mean = spread_window.mean()
            spread_std = spread_window.std()
            if spread_std == 0:
                continue
            z = (spread_i - spread_mean) / spread_std
            if pd.isna(z):
                continue
            if z > self.entry_z:
                signals.append(
                    {
                        "date": merged.index[i],
                        "type": "pairs_coint_sell",
                        "direction": "sell",
                        "strength": min(abs(z) / (self.entry_z * 2), 1.0),
                        "metadata": {
                            "z_score": z,
                            "hedge_ratio": hedge_ratio,
                            "leg2_symbol": self.leg2_symbol,
                        },
                    }
                )
            elif z < -self.entry_z:
                signals.append(
                    {
                        "date": merged.index[i],
                        "type": "pairs_coint_buy",
                        "direction": "buy",
                        "strength": min(abs(z) / (self.entry_z * 2), 1.0),
                        "metadata": {
                            "z_score": z,
                            "hedge_ratio": hedge_ratio,
                            "leg2_symbol": self.leg2_symbol,
                        },
                    }
                )
        if not signals:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        return pd.DataFrame(signals)


class SpreadMeanReversionSignal(SignalBase):
    name = "spread_mr"
    signal_type = "hedging"
    description = "价差均值回复信号"

    def __init__(
        self,
        leg2_symbol: str | None = None,
        window: int = 60,
        entry_z: float = 2.0,
        data_source=None,
    ):
        super().__init__(data_source)
        self.leg2_symbol = leg2_symbol
        self.window = window
        self.entry_z = entry_z

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        if self.leg2_symbol is None:
            logger = __import__("logging").getLogger(__name__)
            logger.warning(
                "SpreadMeanReversionSignal requires leg2_symbol — skipping detection"
            )
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        df1 = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.window + 20
        )
        df2 = self.data_source.get_stock_daily(
            self.leg2_symbol, end_date=end_date, count=self.window + 20
        )
        if df1.empty or df2.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        p1 = df1["close"].rename("p1")
        p2 = df2["close"].rename("p2")
        merged = pd.concat([p1, p2], axis=1).dropna()
        if len(merged) < self.window:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        ratio = merged["p1"] / merged["p2"]
        ratio_mean = ratio.rolling(self.window).mean()
        ratio_std = ratio.rolling(self.window).std()
        z_score = (ratio - ratio_mean) / ratio_std
        signals = []
        for i in range(len(z_score)):
            z = z_score.iloc[i]
            if pd.isna(z):
                continue
            if z > self.entry_z:
                signals.append(
                    {
                        "date": z_score.index[i]
                        if "date" not in df1.columns
                        else df1.index[i],
                        "type": "ratio_extended",
                        "direction": "sell",
                        "strength": min(abs(z) / (self.entry_z * 2), 1.0),
                        "metadata": {
                            "z_score": z,
                            "ratio": ratio.iloc[i],
                            "leg2_symbol": self.leg2_symbol,
                        },
                    }
                )
            elif z < -self.entry_z:
                signals.append(
                    {
                        "date": z_score.index[i]
                        if "date" not in df1.columns
                        else df1.index[i],
                        "type": "ratio_compressed",
                        "direction": "buy",
                        "strength": min(abs(z) / (self.entry_z * 2), 1.0),
                        "metadata": {
                            "z_score": z,
                            "ratio": ratio.iloc[i],
                            "leg2_symbol": self.leg2_symbol,
                        },
                    }
                )
        if not signals:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        return pd.DataFrame(signals)


class RatioSpreadSignal(SignalBase):
    name = "ratio_spread"
    signal_type = "hedging"
    description = "比率价差信号"

    def __init__(
        self,
        leg2_symbol: str | None = None,
        window: int = 60,
        entry_z: float = 2.0,
        data_source=None,
    ):
        super().__init__(data_source)
        self.leg2_symbol = leg2_symbol
        self.window = window
        self.entry_z = entry_z

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        if self.leg2_symbol is None:
            logger = __import__("logging").getLogger(__name__)
            logger.warning(
                "RatioSpreadSignal requires leg2_symbol — skipping detection"
            )
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        df1 = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.window + 20
        )
        df2 = self.data_source.get_stock_daily(
            self.leg2_symbol, end_date=end_date, count=self.window + 20
        )
        if df1.empty or df2.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        p1 = df1["close"].rename("p1")
        p2 = df2["close"].rename("p2")
        merged = pd.concat([p1, p2], axis=1).dropna()
        if len(merged) < self.window:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        ratio = merged["p1"] / merged["p2"]
        ratio_mean = ratio.rolling(self.window).mean()
        ratio_std = ratio.rolling(self.window).std()
        upper = ratio_mean + self.entry_z * ratio_std
        lower = ratio_mean - self.entry_z * ratio_std
        signals = []
        for i in range(len(ratio)):
            r = ratio.iloc[i]
            u = upper.iloc[i]
            l = lower.iloc[i]
            if pd.isna(r) or pd.isna(u) or pd.isna(l):
                continue
            if r > u:
                signals.append(
                    {
                        "date": ratio.index[i]
                        if "date" not in df1.columns
                        else df1.index[i],
                        "type": "ratio_upper_break",
                        "direction": "sell",
                        "strength": min((r - u) / u, 1.0),
                        "metadata": {
                            "ratio": r,
                            "upper": u,
                            "lower": l,
                            "leg2_symbol": self.leg2_symbol,
                        },
                    }
                )
            elif r < l:
                signals.append(
                    {
                        "date": ratio.index[i]
                        if "date" not in df1.columns
                        else df1.index[i],
                        "type": "ratio_lower_break",
                        "direction": "buy",
                        "strength": min((l - r) / l, 1.0),
                        "metadata": {
                            "ratio": r,
                            "upper": u,
                            "lower": l,
                            "leg2_symbol": self.leg2_symbol,
                        },
                    }
                )
        if not signals:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        return pd.DataFrame(signals)


class SectorHedgeSignal(SignalBase):
    name = "sector_hedge"
    signal_type = "hedging"
    description = "行业对冲信号"

    def __init__(self, window: int = 20, data_source=None):
        super().__init__(data_source)
        self.window = window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            info = self.data_source.get_stock_info(symbol)
        except Exception:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        if not isinstance(info, dict):
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        industry = info.get("industry")
        if not industry:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        df_stock = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.window + 10
        )
        if df_stock.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        try:
            df_ind = self.data_source.get_industry_daily(industry, end_date=end_date)
        except Exception:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        if df_ind.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        s_close = df_stock["close"]
        s_ret = s_close.pct_change().dropna()
        i_close = df_ind["close"]
        i_ret = i_close.pct_change().dropna()
        merged = pd.concat([s_ret.rename("s"), i_ret.rename("i")], axis=1).dropna()
        if len(merged) < self.window:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        recent = merged.tail(self.window)
        cov = recent["s"].cov(recent["i"])
        var_i = recent["i"].var()
        if var_i == 0:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        beta = cov / var_i
        ma5 = ma(i_close, 5)
        ma20 = ma(i_close, 20)
        market_weak = (
            ma5.iloc[-1] < ma20.iloc[-1] if len(ma5) > 0 and len(ma20) > 0 else False
        )
        if beta > 1.5 and market_weak:
            return pd.DataFrame(
                [
                    {
                        "date": merged.index[-1]
                        if "date" not in df_stock.columns
                        else df_stock.index[-1],
                        "type": "sector_hedge",
                        "direction": "sell",
                        "strength": min((beta - 1.5) / 2.0, 1.0),
                        "metadata": {
                            "beta": beta,
                            "industry": industry,
                            "market_weak": bool(market_weak),
                        },
                    }
                ]
            )
        return pd.DataFrame(
            columns=["date", "type", "direction", "strength", "metadata"]
        )


class BetaHedgeSignal(SignalBase):
    name = "beta_hedge"
    signal_type = "hedging"
    description = "Beta对冲信号"

    def __init__(self, window: int = 60, beta_threshold: float = 1.5, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.beta_threshold = beta_threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.window + 20
        )
        df_mkt = self.data_source.get_index_daily(
            "000300", end_date=end_date, count=self.window + 20
        )
        if df.empty or df_mkt.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        s_close = df["close"]
        s_ret = s_close.pct_change().dropna()
        m_close = df_mkt["close"]
        m_ret = m_close.pct_change().dropna()
        merged = pd.concat([s_ret.rename("s"), m_ret.rename("m")], axis=1).dropna()
        if len(merged) < self.window:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        recent = merged.tail(self.window)
        cov = recent["s"].cov(recent["m"])
        var_m = recent["m"].var()
        if var_m == 0:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        beta = cov / var_m
        m_ma5 = ma(m_close, 5)
        m_ma20 = ma(m_close, 20)
        market_down = (
            m_ma5.iloc[-1] < m_ma20.iloc[-1]
            if len(m_ma5) > 0 and len(m_ma20) > 0
            else False
        )
        market_up = (
            m_ma5.iloc[-1] > m_ma20.iloc[-1]
            if len(m_ma5) > 0 and len(m_ma20) > 0
            else False
        )
        if beta > self.beta_threshold and market_down:
            return pd.DataFrame(
                [
                    {
                        "date": merged.index[-1]
                        if "date" not in df.columns
                        else df.index[-1],
                        "type": "hedge_high_beta",
                        "direction": "sell",
                        "strength": min(
                            (beta - self.beta_threshold) / self.beta_threshold, 1.0
                        ),
                        "metadata": {"beta": beta, "market_trend": "down"},
                    }
                ]
            )
        if beta < 1.0 / self.beta_threshold and market_up:
            return pd.DataFrame(
                [
                    {
                        "date": merged.index[-1]
                        if "date" not in df.columns
                        else df.index[-1],
                        "type": "high_alpha_opportunity",
                        "direction": "buy",
                        "strength": min(
                            (1.0 / self.beta_threshold - beta)
                            / (1.0 / self.beta_threshold),
                            1.0,
                        ),
                        "metadata": {"beta": beta, "market_trend": "up"},
                    }
                ]
            )
        return pd.DataFrame(
            columns=["date", "type", "direction", "strength", "metadata"]
        )


__all__ = [
    "BetaHedgeSignal",
    "PairsCointegrationSignal",
    "RatioSpreadSignal",
    "SectorHedgeSignal",
    "SpreadMeanReversionSignal",
]
