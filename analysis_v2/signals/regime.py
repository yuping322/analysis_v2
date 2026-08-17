"""
市场状态信号

检测市场处于高波动/低波动、趋势市/震荡市等状态
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache

from ..indicators import ma
from .base import SignalBase, SignalRegistry


class RegimeVolatilitySignal(SignalBase):
    """
    波动率状态信号

    检测当前是否处于高波动状态
    基于短期波动率与长期波动率的比率判断

    使用示例:
        signal = RegimeVolatilitySignal(short_window=20, long_window=60, threshold=1.2)
        result = signal.detect("000001.SZ")
    """

    name = "regime_volatility"
    signal_type = "regime"
    description = "波动率状态（高波动/低波动）"

    def __init__(
        self,
        short_window: int = 20,
        long_window: int = 60,
        threshold: float = 1.2,
        data_source=None,
    ):
        super().__init__(data_source)
        if threshold <= 0 or threshold == 1.0:
            raise ValueError(
                f"RegimeVolatilitySignal: threshold must be >0 and !=1.0, got {threshold}"
            )
        self.short_window = short_window
        self.long_window = long_window
        self.threshold = threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.long_window + 10
        )

        if df.empty or len(df) < self.long_window:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        if "close" not in df.columns:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        returns = df["close"].pct_change(fill_method=None)
        short_vol = returns.rolling(window=self.short_window).std() * np.sqrt(252)
        long_vol = returns.rolling(window=self.long_window).std() * np.sqrt(252)

        vol_ratio = short_vol / long_vol.replace(0, np.nan)

        signals = []
        for i in range(self.long_window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]

            if pd.isna(vol_ratio.iloc[i]):
                continue

            if vol_ratio.iloc[i] >= self.threshold:
                signals.append(
                    {
                        "date": date,
                        "type": "high_volatility_regime",
                        "direction": "sell",
                        "strength": np.clip(
                            (vol_ratio.iloc[i] - self.threshold) / (self.threshold - 1),
                            0.0,
                            1.0,
                        ),
                        "metadata": {
                            "short_vol": short_vol.iloc[i],
                            "long_vol": long_vol.iloc[i],
                            "vol_ratio": vol_ratio.iloc[i],
                            "threshold": self.threshold,
                        },
                    }
                )
            elif vol_ratio.iloc[i] <= 1 / self.threshold:
                signals.append(
                    {
                        "date": date,
                        "type": "low_volatility_regime",
                        "direction": "buy",
                        "strength": np.clip(
                            (1 / self.threshold - vol_ratio.iloc[i])
                            / (1 / self.threshold - 0.5),
                            0.0,
                            1.0,
                        ),
                        "metadata": {
                            "short_vol": short_vol.iloc[i],
                            "long_vol": long_vol.iloc[i],
                            "vol_ratio": vol_ratio.iloc[i],
                            "threshold": self.threshold,
                        },
                    }
                )

        return pd.DataFrame(signals)


class RegimeTrendSignal(SignalBase):
    """
    趋势状态信号

    检测当前市场处于趋势市还是震荡市
    基于均线排列和ADX判断

    使用示例:
        signal = RegimeTrendSignal(window=20, adx_threshold=25)
        result = signal.detect("000001.SZ")
    """

    name = "regime_trend"
    signal_type = "regime"
    description = "趋势状态（趋势市/震荡市）"

    def __init__(self, window: int = 20, adx_threshold: float = 25, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.adx_threshold = adx_threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        from ..indicators import adx

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.window + 30
        )

        if df.empty or len(df) < self.window + 14:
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
        ma_short = ma(close, self.window)
        ma_long = ma(close, self.window * 3)

        adx_val, _, _ = adx(df["high"], df["low"], df["close"], 14)

        signals = []
        for i in range(self.window + 14, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]

            if (
                pd.isna(adx_val.iloc[i])
                or pd.isna(ma_short.iloc[i])
                or pd.isna(ma_long.iloc[i])
            ):
                continue

            is_trend = adx_val.iloc[i] >= self.adx_threshold
            is_uptrend = ma_short.iloc[i] > ma_long.iloc[i]

            if is_trend:
                signals.append(
                    {
                        "date": date,
                        "type": "trending_regime",
                        "direction": "buy" if is_uptrend else "sell",
                        "strength": min(
                            (adx_val.iloc[i] - self.adx_threshold)
                            / (50 - self.adx_threshold),
                            1.0,
                        ),
                        "metadata": {
                            "adx": adx_val.iloc[i],
                            "ma_short": ma_short.iloc[i],
                            "ma_long": ma_long.iloc[i],
                            "is_uptrend": is_uptrend,
                            "window": self.window,
                        },
                    }
                )
            else:
                signals.append(
                    {
                        "date": date,
                        "type": "ranging_regime",
                        "direction": "hold",
                        "strength": 1.0
                        - min(adx_val.iloc[i] / self.adx_threshold, 1.0),
                        "metadata": {
                            "adx": adx_val.iloc[i],
                            "ma_short": ma_short.iloc[i],
                            "ma_long": ma_long.iloc[i],
                            "window": self.window,
                        },
                    }
                )

        return pd.DataFrame(signals)


# ═══════════════════════════════════════════════════════════════
# Sentiment Cycle — Regime Classification Signal
# ═══════════════════════════════════════════════════════════════


@SignalRegistry.register
class SentimentCycleRegimeSignal(SignalBase):
    """情绪周期状态分类信号.

    基于 limit_count(涨停家数) + premium_rate(溢价率)的63日滚动z-score,
    将市场情绪分为5个状态: ice / cold / neutral / hot / overheat.

    用法:
        signal = SentimentCycleRegimeSignal()
        result = signal.detect()
    """

    name = "sentiment_cycle_regime"
    signal_type = "regime"
    timeframe = "daily"
    description = "情绪周期状态 — 基于涨停家数+溢价率双维度"
    tags = ["sentiment_cycle", "regime", "state_machine"]

    def __init__(
        self,
        window: int = 63,
        ice_threshold: float = -1.0,
        cold_threshold: float = -0.3,
        hot_threshold: float = 0.3,
        overheat_threshold: float = 1.0,
        data_source=None,
    ):
        super().__init__(data_source)
        self.window = window
        self.ice_threshold = ice_threshold
        self.cold_threshold = cold_threshold
        self.hot_threshold = hot_threshold
        self.overheat_threshold = overheat_threshold

    def _classify(self, z_limit: float, z_prem: float) -> str:
        if pd.isna(z_limit) or pd.isna(z_prem):
            return "unknown"
        avg = (z_limit + z_prem) / 2
        if avg <= self.ice_threshold:
            return "ice"
        if avg <= self.cold_threshold:
            return "cold"
        if avg <= self.hot_threshold:
            return "neutral"
        if avg <= self.overheat_threshold:
            return "hot"
        return "overheat"

    def detect(self, symbol: str = "", end_date: str | None = None) -> pd.DataFrame:
        # 加载全期 change_pct + adjust 面板（adjust 用于去重 qfq/none/hfq）
        # 注：start 取一个足够早的日期保证覆盖；end_date 可选
        if end_date is None:
            from datetime import datetime

            end_date = datetime.now().strftime("%Y-%m-%d")
        panels = FactorCache().load_market_panel(
            "2015-01-01",
            end_date,
            columns=["change_pct", "adjust"],
        )
        change_pct = panels.get("change_pct")
        adjust = panels.get("adjust")
        if change_pct is None or change_pct.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        long = change_pct.stack().rename("change_pct").reset_index()
        long = long[long["change_pct"].notna()]
        if adjust is not None and not adjust.empty:
            long_adj = adjust.stack().rename("adjust").reset_index()
            long = long.merge(long_adj, on=["date", "symbol"], how="left")
            # 去重：按 (symbol, date) 保留 qfq 优先 (qfq=1, none=2, hfq=3, 其他=4)
            order = {"qfq": 1, "none": 2, "hfq": 3}
            long["_adj_rank"] = long["adjust"].map(order).fillna(4)
            long = (
                long.sort_values(["symbol", "date", "_adj_rank"])
                .drop_duplicates(subset=["symbol", "date"], keep="first")
                .drop(columns=["_adj_rank"])
            )
        long["change_pct"] = long["change_pct"].clip(-11.0, 11.0)
        long = long[long["date"] <= pd.Timestamp(end_date)]

        # 每日涨停数
        lup = long[long["change_pct"] >= 9.5]
        limit_counts = lup.groupby("date").size().rename("limit_count")

        # 次日溢价率：每只涨停股次日 change_pct 的均值
        sorted_lup = lup.sort_values(["symbol", "date"]).reset_index(drop=True)
        sorted_lup["next_date"] = sorted_lup.groupby("symbol")["date"].shift(-1)
        sorted_lup["next_return"] = sorted_lup.groupby("symbol")["change_pct"].shift(-1)
        with_next = sorted_lup.dropna(subset=["next_date", "next_return"])
        premium = with_next.groupby("next_date").agg(
            premium_rate=("next_return", "mean"),
            n_stocks=("next_return", "count"),
        )

        df = (
            limit_counts.to_frame()
            .join(premium, how="left")
            .fillna({"premium_rate": 0.0, "n_stocks": 0})
            .reset_index()
            .rename(columns={"index": "date"})
        )
        df = df.sort_values("date").reset_index(drop=True)

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        # Compute z-scores
        w = self.window
        df["limit_z"] = (df["limit_count"] - df["limit_count"].rolling(w).mean()) / df[
            "limit_count"
        ].rolling(w).std()
        df["prem_z"] = (df["premium_rate"] - df["premium_rate"].rolling(w).mean()) / df[
            "premium_rate"
        ].rolling(w).std()

        signals = []
        for _, row in df.iterrows():
            regime = self._classify(row["limit_z"], row["prem_z"])
            direction_map = {
                "ice": "buy",
                "cold": "buy",
                "neutral": "hold",
                "hot": "sell",
                "overheat": "sell",
                "unknown": "hold",
            }
            strength_map = {
                "ice": 1.0,
                "cold": 0.6,
                "neutral": 0.0,
                "hot": 0.6,
                "overheat": 1.0,
                "unknown": 0.0,
            }

            signals.append(
                {
                    "date": str(row["date"])[:10],
                    "type": self.name,
                    "direction": direction_map.get(regime, "hold"),
                    "strength": strength_map.get(regime, 0.0),
                    "metadata": {
                        "regime": regime,
                        "premium_rate": round(float(row["premium_rate"]), 4),
                        "limit_count": int(row["limit_count"]),
                        "limit_z": round(
                            float(row["limit_z"]) if pd.notna(row["limit_z"]) else 0, 4
                        ),
                        "prem_z": round(
                            float(row["prem_z"]) if pd.notna(row["prem_z"]) else 0, 4
                        ),
                    },
                }
            )

        return pd.DataFrame(signals)
