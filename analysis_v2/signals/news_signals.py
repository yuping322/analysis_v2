"""
新闻与事件驱动信号模块

包含:
- 新闻量信号: NewsBurstSignal, NewsDroughtSignal
- 情感突变信号: SentimentSurgeSignal, SentimentCrashSignal, SentimentReversalSignal
- 热度信号: HotStockEntrySignal, HotStockExitSignal
- 分析师信号: AnalystUpgradeSignal, AnalystDowngradeSignal, AnalystCoverInitSignal
- 内部交易信号: InsiderClusterBuySignal, InsiderLargeSellSignal
- 公告/合同信号: MajorContractSignal, PerformanceWarningSignal, AnnouncementBurstSignal
- 政策信号: PolicyBenefitSignal, PolicyRiskSignal
- 实时信号: RealtimeNewsSpikeSignal

所有信号遵循 SignalBase 模式: detect(symbol, end_date) -> DataFrame[type, direction, strength, date, metadata]
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .base import SignalBase

logger = logging.getLogger(__name__)

_EMPTY = pd.DataFrame(columns=["date", "type", "direction", "strength", "metadata"])


# ═══════════════════════════════════════════════════════════════
# 新闻量信号
# ═══════════════════════════════════════════════════════════════


class NewsBurstSignal(SignalBase):
    name = "news_burst"
    signal_type = "news"
    description = "新闻量爆发信号: 当日量 > 20日均量 × threshold"
    tags = ["news", "volume"]

    def __init__(self, threshold: float = 2.0, data_source=None):
        super().__init__(data_source)
        self.threshold = threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        signals = []
        try:
            df = self.data_source.get_news_sentiment_daily(
                symbol=symbol, end_date=end_date
            )
            if df is None or df.empty or "news_volume" not in df.columns:
                return _EMPTY

            if "date" in df.columns:
                df = df.set_index("date")
            vol = df["news_volume"].sort_index().astype(float)
            ma20 = vol.rolling(20, min_periods=5).mean().replace(0, np.nan)
            ratio = vol / ma20
            burst_dates = ratio[ratio > self.threshold]
            for dt in burst_dates.index:
                sent_row = df.loc[dt] if dt in df.index else None
                sent = (
                    float(sent_row.get("sentiment_zscore", 0))
                    if sent_row is not None
                    else 0
                )
                direction = "buy" if sent > 0 else "sell"
                signals.append(
                    {
                        "date": str(dt.date()),
                        "type": "news_burst",
                        "direction": direction,
                        "strength": min(1.0, float(ratio[dt] / 5.0)),
                        "metadata": {
                            "burst_ratio": float(ratio[dt]),
                            "sentiment_zscore": float(sent),
                        },
                    }
                )
        except Exception as e:
            logger.warning("NewsBurstSignal detect failed for %s: %s", symbol, e)
        return pd.DataFrame(signals)


class NewsDroughtSignal(SignalBase):
    name = "news_drought"
    signal_type = "news"
    description = "新闻真空信号: 连续 N 日无相关新闻"
    tags = ["news", "volume"]

    def __init__(self, drought_days: int = 5, data_source=None):
        super().__init__(data_source)
        self.drought_days = drought_days

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        signals = []
        try:
            df = self.data_source.get_news_sentiment_daily(
                symbol=symbol, end_date=end_date
            )
            if df is None or df.empty:
                return _EMPTY

            if "date" in df.columns:
                df = df.set_index("date")
            vol = df["news_volume"].sort_index().astype(float)
            zero_days = (vol == 0).astype(int)
            streaks = zero_days * (
                zero_days.groupby((zero_days != zero_days.shift()).cumsum()).cumsum()
                + 1
            )
            drought = streaks[streaks >= self.drought_days]
            for dt in drought.index:
                signals.append(
                    {
                        "date": str(dt.date()),
                        "type": "news_drought",
                        "direction": "hold",
                        "strength": min(1.0, float(drought[dt]) / 10.0),
                        "metadata": {"drought_days": int(drought[dt])},
                    }
                )
        except Exception as e:
            logger.warning("NewsDroughtSignal detect failed for %s: %s", symbol, e)
        return pd.DataFrame(signals)


# ═══════════════════════════════════════════════════════════════
# 情感突变信号
# ═══════════════════════════════════════════════════════════════


class SentimentSurgeSignal(SignalBase):
    name = "sentiment_surge"
    signal_type = "news"
    description = "正向情感突增: 情感z-score > 2"
    tags = ["news", "sentiment"]

    def __init__(self, threshold: float = 2.0, data_source=None):
        super().__init__(data_source)
        self.threshold = threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        signals = []
        try:
            df = self.data_source.get_news_sentiment_daily(
                symbol=symbol, end_date=end_date
            )
            if df is None or df.empty:
                return _EMPTY

            if "date" in df.columns:
                df = df.set_index("date")
            zscores = df["sentiment_zscore"].sort_index()
            spikes = zscores[zscores > self.threshold]
            for dt in spikes.index:
                signals.append(
                    {
                        "date": str(dt.date()),
                        "type": "sentiment_surge",
                        "direction": "buy",
                        "strength": min(1.0, float(spikes[dt]) / 3.0),
                        "metadata": {"zscore": float(spikes[dt])},
                    }
                )
        except Exception as e:
            logger.warning("SentimentSurgeSignal detect failed for %s: %s", symbol, e)
        return pd.DataFrame(signals)


class SentimentCrashSignal(SignalBase):
    name = "sentiment_crash"
    signal_type = "news"
    description = "负向情感暴跌: 情感z-score < -2"
    tags = ["news", "sentiment"]

    def __init__(self, threshold: float = -2.0, data_source=None):
        super().__init__(data_source)
        self.threshold = threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        signals = []
        try:
            df = self.data_source.get_news_sentiment_daily(
                symbol=symbol, end_date=end_date
            )
            if df is None or df.empty:
                return _EMPTY

            if "date" in df.columns:
                df = df.set_index("date")
            zscores = df["sentiment_zscore"].sort_index()
            crashes = zscores[zscores < self.threshold]
            for dt in crashes.index:
                signals.append(
                    {
                        "date": str(dt.date()),
                        "type": "sentiment_crash",
                        "direction": "sell",
                        "strength": min(1.0, abs(float(crashes[dt])) / 3.0),
                        "metadata": {"zscore": float(crashes[dt])},
                    }
                )
        except Exception as e:
            logger.warning("SentimentCrashSignal detect failed for %s: %s", symbol, e)
        return pd.DataFrame(signals)


class SentimentReversalSignal(SignalBase):
    name = "sentiment_reversal"
    signal_type = "news"
    description = "情感反转信号: 5日均值与20日均值方向相反"
    tags = ["news", "sentiment"]

    def __init__(self, short_window: int = 5, long_window: int = 20, data_source=None):
        super().__init__(data_source)
        self.short_window = short_window
        self.long_window = long_window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        signals = []
        try:
            df = self.data_source.get_news_sentiment_daily(
                symbol=symbol, end_date=end_date
            )
            if df is None or df.empty or "sentiment_mean" not in df.columns:
                return _EMPTY

            if "date" in df.columns:
                df = df.set_index("date")
            raw = df["sentiment_mean"].sort_index()
            ma_short = raw.rolling(self.short_window, min_periods=3).mean()
            ma_long = raw.rolling(self.long_window, min_periods=10).mean()
            diff = ma_short - ma_long
            reversals = diff[diff.abs() > raw.std() * 0.5]
            for dt in reversals.index:
                d = "buy" if reversals[dt] > 0 else "sell"
                signals.append(
                    {
                        "date": str(dt.date()),
                        "type": "sentiment_reversal",
                        "direction": d,
                        "strength": min(1.0, abs(float(reversals[dt]))),
                        "metadata": {
                            "diff": float(reversals[dt]),
                            "ma_short": float(ma_short[dt]),
                            "ma_long": float(ma_long[dt]),
                        },
                    }
                )
        except Exception as e:
            logger.warning(
                "SentimentReversalSignal detect failed for %s: %s", symbol, e
            )
        return pd.DataFrame(signals)


# ═══════════════════════════════════════════════════════════════
# 热度信号
# ═══════════════════════════════════════════════════════════════


class HotStockEntrySignal(SignalBase):
    name = "hot_stock_entry"
    signal_type = "news"
    description = "进入热度榜 TopN 信号"
    tags = ["news", "heat"]

    def __init__(self, top_n: int = 20, data_source=None):
        super().__init__(data_source)
        self.top_n = top_n

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        signals = []
        try:
            df = self.data_source.get_stock_hot_rank(date=end_date)
            if df is None or df.empty or "hot_rank" not in df.columns:
                return _EMPTY
            row = df[df["symbol"] == symbol]
            if row.empty:
                return _EMPTY
            rank = int(row["hot_rank"].iloc[0])
            if rank <= self.top_n:
                signals.append(
                    {
                        "date": end_date[:10]
                        if end_date
                        else pd.Timestamp.today().strftime("%Y-%m-%d"),
                        "type": "hot_stock_entry",
                        "direction": "buy",
                        "strength": min(1.0, (self.top_n - rank + 1) / self.top_n),
                        "metadata": {"rank": rank, "top_n": self.top_n},
                    }
                )
        except Exception as e:
            logger.warning("HotStockEntrySignal detect failed for %s: %s", symbol, e)
        return pd.DataFrame(signals)


class HotStockExitSignal(SignalBase):
    name = "hot_stock_exit"
    signal_type = "news"
    description = "退出热度榜 TopN 信号"
    tags = ["news", "heat"]

    def __init__(self, top_n: int = 30, data_source=None):
        super().__init__(data_source)
        self.top_n = top_n

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        signals = []
        try:
            df = self.data_source.get_stock_hot_rank(date=end_date)
            if df is None or df.empty:
                return _EMPTY
            row = df[df["symbol"] == symbol]
            if row.empty:
                return _EMPTY
            rank = int(row["hot_rank"].iloc[0])
            if rank > self.top_n:
                signals.append(
                    {
                        "date": end_date[:10]
                        if end_date
                        else pd.Timestamp.today().strftime("%Y-%m-%d"),
                        "type": "hot_stock_exit",
                        "direction": "sell",
                        "strength": min(1.0, rank / (self.top_n * 2)),
                        "metadata": {"rank": rank, "top_n": self.top_n},
                    }
                )
        except Exception as e:
            logger.warning("HotStockExitSignal detect failed for %s: %s", symbol, e)
        return pd.DataFrame(signals)


# ═══════════════════════════════════════════════════════════════
# 分析师信号
# ═══════════════════════════════════════════════════════════════

_RATING_MAP = {
    "买入": 1.0,
    "买": 1.0,
    "强烈推荐": 1.0,
    "推荐": 1.0,
    "增持": 0.5,
    "优于大市": 0.5,
    "跑赢行业": 0.5,
    "中性": 0.0,
    "持有": 0.0,
    "同步大市": 0.0,
    "减持": -0.5,
    "弱于大市": -0.5,
    "卖出": -1.0,
    "卖": -1.0,
    "回避": -1.0,
}


def _rating_score(r: str) -> float:
    return _RATING_MAP.get(str(r).strip(), 0.0)


class AnalystUpgradeSignal(SignalBase):
    name = "analyst_upgrade"
    signal_type = "news"
    description = "研报评级上调信号"
    tags = ["news", "analyst"]

    def __init__(self, min_change: float = 0.5, data_source=None):
        super().__init__(data_source)
        self.min_change = min_change

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        signals = []
        try:
            df = self.data_source.get_analyst_report(symbol=symbol, end_date=end_date)
            # Fix: reset index when it shadows column names (pandas 2.x ambiguity)
            if (
                df is not None
                and df.index.names != [None]
                and any(n in df.columns for n in df.index.names if n is not None)
            ):
                df = df.reset_index(drop=True)
            if df is None or df.empty or "rating" not in df.columns:
                return _EMPTY

            df["_score"] = df["rating"].apply(_rating_score)
            if "pub_date" in df.columns:
                df = df.sort_values("pub_date")
                df["_prev_score"] = (
                    df.groupby("broker")["_score"].shift(1)
                    if "broker" in df.columns
                    else df["_score"].shift(1)
                )
                df["_change"] = df["_score"] - df["_prev_score"].fillna(0)
                upgrades = df[df["_change"] >= self.min_change]
                for _, row in upgrades.iterrows():
                    signals.append(
                        {
                            "date": str(row["pub_date"])[:10],
                            "type": "analyst_upgrade",
                            "direction": "buy",
                            "strength": min(1.0, float(row["_change"])),
                            "metadata": {
                                "broker": str(row.get("broker", "")),
                                "rating": str(row.get("rating", "")),
                                "change": float(row["_change"]),
                            },
                        }
                    )
        except Exception as e:
            logger.warning("AnalystUpgradeSignal detect failed for %s: %s", symbol, e)
        return pd.DataFrame(signals)


class AnalystDowngradeSignal(SignalBase):
    name = "analyst_downgrade"
    signal_type = "news"
    description = "研报评级下调信号"
    tags = ["news", "analyst"]

    def __init__(self, min_change: float = -0.5, data_source=None):
        super().__init__(data_source)
        self.min_change = min_change

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        signals = []
        try:
            df = self.data_source.get_analyst_report(symbol=symbol, end_date=end_date)
            # Fix: reset index when it shadows column names (pandas 2.x ambiguity)
            if (
                df is not None
                and df.index.names != [None]
                and any(n in df.columns for n in df.index.names if n is not None)
            ):
                df = df.reset_index(drop=True)
            if df is None or df.empty or "rating" not in df.columns:
                return _EMPTY

            df["_score"] = df["rating"].apply(_rating_score)
            if "pub_date" in df.columns:
                df = df.sort_values("pub_date")
                df["_prev_score"] = (
                    df.groupby("broker")["_score"].shift(1)
                    if "broker" in df.columns
                    else df["_score"].shift(1)
                )
                df["_change"] = df["_score"] - df["_prev_score"].fillna(0)
                downgrades = df[df["_change"] <= self.min_change]
                for _, row in downgrades.iterrows():
                    signals.append(
                        {
                            "date": str(row["pub_date"])[:10],
                            "type": "analyst_downgrade",
                            "direction": "sell",
                            "strength": min(1.0, abs(float(row["_change"]))),
                            "metadata": {
                                "broker": str(row.get("broker", "")),
                                "rating": str(row.get("rating", "")),
                                "change": float(row["_change"]),
                            },
                        }
                    )
        except Exception as e:
            logger.warning("AnalystDowngradeSignal detect failed for %s: %s", symbol, e)
        return pd.DataFrame(signals)


class AnalystCoverInitSignal(SignalBase):
    name = "analyst_cover_init"
    signal_type = "news"
    description = "首次获得研报覆盖信号"
    tags = ["news", "analyst"]

    def __init__(self, data_source=None):
        super().__init__(data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        signals = []
        try:
            df = self.data_source.get_analyst_report(symbol=symbol, end_date=end_date)
            # Fix: reset index when it shadows column names (pandas 2.x ambiguity)
            if (
                df is not None
                and df.index.names != [None]
                and any(n in df.columns for n in df.index.names if n is not None)
            ):
                df = df.reset_index(drop=True)
            if df is None or df.empty or "broker" not in df.columns:
                return _EMPTY

            df = df.sort_values("pub_date")
            brokers_seen = set()
            for _, row in df.iterrows():
                broker = str(row.get("broker", ""))
                if broker and broker not in brokers_seen:
                    brokers_seen.add(broker)
                    signals.append(
                        {
                            "date": str(row["pub_date"])[:10],
                            "type": "analyst_cover_init",
                            "direction": "buy",
                            "strength": 0.5,
                            "metadata": {"broker": broker},
                        }
                    )
        except Exception as e:
            logger.warning("AnalystCoverInitSignal detect failed for %s: %s", symbol, e)
        return pd.DataFrame(signals)


# ═══════════════════════════════════════════════════════════════
# 内部交易信号
# ═══════════════════════════════════════════════════════════════


class InsiderClusterBuySignal(SignalBase):
    name = "insider_cluster_buy"
    signal_type = "news"
    description = "内部人集中增持信号: N日内多名内部人增持"
    tags = ["news", "insider"]

    def __init__(self, window: int = 30, min_persons: int = 3, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.min_persons = min_persons

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        signals = []
        try:
            df = self.data_source.get_insider_trade(symbol=symbol, end_date=end_date)
            if df is None or df.empty:
                return _EMPTY

            buys = df[df["change_shares"] > 0].copy()
            if buys.empty or "trade_date" not in buys.columns:
                return _EMPTY
            buys["trade_date"] = pd.to_datetime(buys["trade_date"])
            buys = buys.sort_values("trade_date")
            buys["_cluster"] = (
                buys["trade_date"].diff().dt.days.fillna(999).gt(self.window).cumsum()
            )
            for _cid, grp in buys.groupby("_cluster"):
                persons = (
                    grp["trader_name"].nunique()
                    if "trader_name" in grp.columns
                    else len(grp)
                )
                if persons >= self.min_persons:
                    cluster_end = grp["trade_date"].max()
                    total_shares = grp["change_shares"].sum()
                    signals.append(
                        {
                            "date": str(cluster_end.date()),
                            "type": "insider_cluster_buy",
                            "direction": "buy",
                            "strength": min(1.0, persons / 5.0),
                            "metadata": {
                                "persons": int(persons),
                                "total_shares": float(total_shares),
                                "window_days": self.window,
                            },
                        }
                    )
        except Exception as e:
            logger.warning(
                "InsiderClusterBuySignal detect failed for %s: %s", symbol, e
            )
        return pd.DataFrame(signals)


class InsiderLargeSellSignal(SignalBase):
    name = "insider_large_sell"
    signal_type = "news"
    description = "内部人大额减持信号"
    tags = ["news", "insider"]

    def __init__(self, min_shares: float = 1_000_000, data_source=None):
        super().__init__(data_source)
        self.min_shares = min_shares

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        signals = []
        try:
            df = self.data_source.get_insider_trade(symbol=symbol, end_date=end_date)
            if df is None or df.empty:
                return _EMPTY

            sells = df[df["change_shares"] < 0].copy()
            if sells.empty or "change_shares" not in sells.columns:
                return _EMPTY
            sells["_shares"] = sells["change_shares"].abs()
            large = sells[sells["_shares"] >= self.min_shares]
            for _, row in large.iterrows():
                signals.append(
                    {
                        "date": str(row.get("trade_date", ""))[:10],
                        "type": "insider_large_sell",
                        "direction": "sell",
                        "strength": min(1.0, float(row["_shares"]) / self.min_shares),
                        "metadata": {
                            "trader": str(row.get("trader_name", "")),
                            "shares": float(row["_shares"]),
                        },
                    }
                )
        except Exception as e:
            logger.warning("InsiderLargeSellSignal detect failed for %s: %s", symbol, e)
        return pd.DataFrame(signals)


# ═══════════════════════════════════════════════════════════════
# 公告/合同信号
# ═══════════════════════════════════════════════════════════════


class MajorContractSignal(SignalBase):
    name = "major_contract"
    signal_type = "news"
    description = "重大合同公告信号: 合同金额 > 营收 × threshold"
    tags = ["news", "announcement"]

    def __init__(self, threshold: float = 0.1, data_source=None):
        super().__init__(data_source)
        self.threshold = threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        signals = []
        try:
            df = self.data_source.get_major_contract(end_date=end_date)
            if df is None or df.empty or "symbol" not in df.columns:
                return _EMPTY
            sym = symbol
            rows = df[df["symbol"] == sym]
            if rows.empty or "revenue_ratio" not in rows.columns:
                return _EMPTY
            for _, row in rows.iterrows():
                ratio = (
                    float(row.get("revenue_ratio", 0) or 0) / 100.0
                    if float(row.get("revenue_ratio", 0) or 0) > 1
                    else float(row.get("revenue_ratio", 0) or 0)
                )
                if ratio >= self.threshold:
                    signals.append(
                        {
                            "date": str(row.get("announce_date", end_date or ""))[:10],
                            "type": "major_contract",
                            "direction": "buy",
                            "strength": min(1.0, ratio / 0.5),
                            "metadata": {
                                "contract_name": str(row.get("contract_name", "")),
                                "ratio": float(ratio),
                            },
                        }
                    )
        except Exception as e:
            logger.warning("MajorContractSignal detect failed for %s: %s", symbol, e)
        return pd.DataFrame(signals)


class PerformanceWarningSignal(SignalBase):
    name = "performance_warning"
    signal_type = "news"
    description = "业绩预告信号: 预增/预减/预亏"
    tags = ["news", "announcement", "event"]

    def __init__(self, data_source=None):
        super().__init__(data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        signals = []
        try:
            df = self.data_source.get_performance_forecast(symbol)
            if df is None or df.empty:
                return _EMPTY

            if "forecast_type" in df.columns:
                for _, row in df.iterrows():
                    ftype = str(row.get("forecast_type", ""))
                    direction = "hold"
                    strength = 0.5
                    if any(k in ftype for k in ["预增", "扭亏", "大幅上升"]):
                        direction = "buy"
                        strength = 0.7
                    elif any(k in ftype for k in ["预减", "预亏", "大幅下降", "首亏"]):
                        direction = "sell"
                        strength = 0.7
                    signals.append(
                        {
                            "date": str(row.get("announce_date", end_date or ""))[:10],
                            "type": "performance_warning",
                            "direction": direction,
                            "strength": strength,
                            "metadata": {
                                "forecast_type": ftype,
                                "period": str(row.get("period", "")),
                            },
                        }
                    )
        except Exception as e:
            logger.warning(
                "PerformanceWarningSignal detect failed for %s: %s", symbol, e
            )
        return pd.DataFrame(signals)


class AnnouncementBurstSignal(SignalBase):
    name = "announcement_burst"
    signal_type = "news"
    description = "公告数量异常信号: 单日公告数 > 20日均量 × threshold"
    tags = ["news", "announcement"]

    def __init__(self, threshold: float = 2.0, data_source=None):
        super().__init__(data_source)
        self.threshold = threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        signals = []
        try:
            df = self.data_source.get_stock_announcement(
                symbol=symbol, end_date=end_date
            )
            if df is None or df.empty:
                return _EMPTY

            if "announce_date" not in df.columns:
                return _EMPTY
            df["announce_date"] = pd.to_datetime(df["announce_date"]).dt.normalize()
            daily = df.groupby("announce_date").size()
            daily = daily.sort_index()
            ma20 = daily.rolling(20, min_periods=5).mean().replace(0, np.nan)
            ratio = daily / ma20
            bursts = ratio[ratio > self.threshold]
            for dt in bursts.index:
                signals.append(
                    {
                        "date": str(dt.date()),
                        "type": "announcement_burst",
                        "direction": "hold",
                        "strength": min(1.0, float(bursts[dt]) / 5.0),
                        "metadata": {
                            "count": int(daily[dt]),
                            "ratio": float(bursts[dt]),
                        },
                    }
                )
        except Exception as e:
            logger.warning(
                "AnnouncementBurstSignal detect failed for %s: %s", symbol, e
            )
        return pd.DataFrame(signals)


# ═══════════════════════════════════════════════════════════════
# 政策信号
# ═══════════════════════════════════════════════════════════════


class PolicyBenefitSignal(SignalBase):
    name = "policy_benefit"
    signal_type = "news"
    description = "政策利好信号"
    tags = ["news", "policy"]

    _BENEFIT_KEYWORDS = {
        "降准",
        "降息",
        "减税",
        "降费",
        "补贴",
        "扶持",
        "利好",
        "宽松",
        "放水",
        "逆回购",
    }

    def __init__(self, data_source=None):
        super().__init__(data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        signals = []
        try:
            df = self.data_source.get_policy_news(end_date=end_date)
            if df is None or df.empty:
                return _EMPTY
            if "title" in df.columns:
                for _, row in df.iterrows():
                    title = str(row.get("title", ""))
                    matched = [k for k in self._BENEFIT_KEYWORDS if k in title]
                    if matched:
                        signals.append(
                            {
                                "date": str(row.get("pub_date", end_date or ""))[:10],
                                "type": "policy_benefit",
                                "direction": "buy",
                                "strength": min(1.0, len(matched) / 3.0),
                                "metadata": {
                                    "keywords": ",".join(matched),
                                    "title": title[:60],
                                },
                            }
                        )
        except Exception as e:
            logger.warning("PolicyBenefitSignal detect failed for %s: %s", symbol, e)
        return pd.DataFrame(signals)


class PolicyRiskSignal(SignalBase):
    name = "policy_risk"
    signal_type = "news"
    description = "政策风险信号"
    tags = ["news", "policy"]

    _RISK_KEYWORDS = {
        "加息",
        "缩表",
        "收紧",
        "紧缩",
        "去杠杆",
        "制裁",
        "关税",
        "监管风暴",
        "行业整顿",
    }

    def __init__(self, data_source=None):
        super().__init__(data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        signals = []
        try:
            df = self.data_source.get_policy_news(end_date=end_date)
            if df is None or df.empty:
                return _EMPTY
            if "title" in df.columns:
                for _, row in df.iterrows():
                    title = str(row.get("title", ""))
                    matched = [k for k in self._RISK_KEYWORDS if k in title]
                    if matched:
                        signals.append(
                            {
                                "date": str(row.get("pub_date", end_date or ""))[:10],
                                "type": "policy_risk",
                                "direction": "sell",
                                "strength": min(1.0, len(matched) / 3.0),
                                "metadata": {
                                    "keywords": ",".join(matched),
                                    "title": title[:60],
                                },
                            }
                        )
        except Exception as e:
            logger.warning("PolicyRiskSignal detect failed for %s: %s", symbol, e)
        return pd.DataFrame(signals)


# ═══════════════════════════════════════════════════════════════
# 实时信号
# ═══════════════════════════════════════════════════════════════


class RealtimeNewsSpikeSignal(SignalBase):
    name = "realtime_news_spike"
    signal_type = "news"
    description = "盘中实时新闻突增信号"
    tags = ["news", "realtime"]

    def __init__(self, spike_window: int = 10, data_source=None):
        super().__init__(data_source)
        self.spike_window = spike_window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        signals = []
        try:
            df = self.data_source.get_realtime_news(limit_per_source=20)
            if df is None or df.empty:
                return _EMPTY
            if "symbols" in df.columns:
                symbols_series = df["symbols"]
            elif "matched_symbols" in df.columns:
                symbols_series = df["matched_symbols"]
            else:
                return _EMPTY
            matching = df[
                symbols_series.apply(
                    lambda x: symbol in x if isinstance(x, list) else False
                )
            ]
            if len(matching) > self.spike_window:
                signals.append(
                    {
                        "date": pd.Timestamp.now().strftime("%Y-%m-%d"),
                        "type": "realtime_news_spike",
                        "direction": "hold",
                        "strength": min(1.0, len(matching) / 30.0),
                        "metadata": {"realtime_count": len(matching)},
                    }
                )
        except Exception as e:
            logger.warning(
                "RealtimeNewsSpikeSignal detect failed for %s: %s", symbol, e
            )
        return pd.DataFrame(signals)


__all__ = [
    "AnalystCoverInitSignal",
    "AnalystDowngradeSignal",
    "AnalystUpgradeSignal",
    "AnnouncementBurstSignal",
    "HotStockEntrySignal",
    "HotStockExitSignal",
    "InsiderClusterBuySignal",
    "InsiderLargeSellSignal",
    "MajorContractSignal",
    "NewsBurstSignal",
    "NewsDroughtSignal",
    "PerformanceWarningSignal",
    "PolicyBenefitSignal",
    "PolicyRiskSignal",
    "RealtimeNewsSpikeSignal",
    "SentimentCrashSignal",
    "SentimentReversalSignal",
    "SentimentSurgeSignal",
]
