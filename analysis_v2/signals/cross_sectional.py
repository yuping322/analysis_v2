"""
截面/行业信号模块

功能:
- 行业动量信号
- 行业相对强度信号
- 涨跌停信号
- 北向资金信号
- 机构调研信号
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from ..core.utils import normalize_date_str, safe_divide
from .base import SignalBase

logger = logging.getLogger(__name__)


_EMPTY_SIGNAL = pd.DataFrame(
    columns=["date", "type", "direction", "strength", "metadata"]
)


class IndustryMomentumSignal(SignalBase):
    name = "ind_momentum"
    signal_type = "cross_sectional"
    description = "行业动量信号"

    def __init__(
        self,
        window: int = 20,
        top_pct: float = 0.2,
        data_source=None,
    ):
        super().__init__(data_source)
        self.window = window
        self.top_pct = top_pct

    def detect(
        self,
        symbol: str,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        end_date = normalize_date_str(end_date) or datetime.now().strftime("%Y-%m-%d")
        try:
            end_dt = datetime.strptime(end_date, "%Y-%m-%d")
            start_dt = end_dt - timedelta(days=int(self.window * 1.5))
            start_date = start_dt.strftime("%Y-%m-%d")

            industries = self.data_source.get_industry_list(level="sw_l1")
            if not industries:
                return _EMPTY_SIGNAL

            returns = {}
            for industry in industries:
                try:
                    df = self.data_source.get_industry_daily(
                        industry_name=industry,
                        start_date=start_date,
                        end_date=end_date,
                    )
                    if df is not None and len(df) >= self.window:
                        ret = (
                            df["close"].iloc[-1] / df["close"].iloc[-self.window - 1]
                            - 1
                        )
                        returns[industry] = ret
                except Exception:
                    continue

            if len(returns) < 5:
                return _EMPTY_SIGNAL

            ret_series = pd.Series(returns)
            median_ret = ret_series.median()
            max_ret = ret_series.max()
            min_ret = ret_series.min()
            max_abs = max(abs(max_ret), abs(min_ret))

            threshold = ret_series.quantile(1 - self.top_pct)
            low_threshold = ret_series.quantile(self.top_pct)

            signals = []
            for industry, ret in ret_series.items():
                if ret >= threshold:
                    strength = safe_divide(ret - median_ret, max_ret, fill_value=0.0)
                    signals.append(
                        {
                            "date": end_date,
                            "type": "momentum_leader",
                            "direction": "buy",
                            "strength": min(1.0, abs(strength)),
                            "metadata": {"industry": industry, "return": ret},
                        }
                    )
                elif ret <= low_threshold:
                    strength = safe_divide(median_ret - ret, max_abs, fill_value=0.0)
                    signals.append(
                        {
                            "date": end_date,
                            "type": "momentum_laggard",
                            "direction": "sell",
                            "strength": min(1.0, abs(strength)),
                            "metadata": {"industry": industry, "return": ret},
                        }
                    )

            return pd.DataFrame(signals)

        except Exception as e:
            logger.debug("IndustryMomentumSignal failed: %s", e)
            return _EMPTY_SIGNAL


class SectorRelativeSignal(SignalBase):
    name = "sector_relative"
    signal_type = "cross_sectional"
    description = "行业相对强度信号"

    def __init__(
        self,
        window: int = 60,
        data_source=None,
    ):
        super().__init__(data_source)
        self.window = window

    def detect(
        self,
        symbol: str,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        end_date = normalize_date_str(end_date) or datetime.now().strftime("%Y-%m-%d")
        try:
            end_dt = datetime.strptime(end_date, "%Y-%m-%d")
            start_dt = end_dt - timedelta(days=int(self.window * 1.5))
            start_date = start_dt.strftime("%Y-%m-%d")

            stock_info = self.data_source.get_stock_info(symbol)
            industry = stock_info.get("industry") if stock_info else None
            if not industry:
                return _EMPTY_SIGNAL

            stock_df = self.data_source.get_stock_daily(
                symbol=symbol,
                end_date=end_date,
                count=self.window + 5,
            )
            ind_df = self.data_source.get_industry_daily(
                industry_name=industry,
                start_date=start_date,
                end_date=end_date,
            )

            if (
                stock_df is None
                or ind_df is None
                or len(stock_df) < self.window
                or len(ind_df) < self.window
            ):
                return _EMPTY_SIGNAL

            stock_ret = stock_df["close"].iloc[-1] / stock_df["close"].iloc[0] - 1
            ind_ret = ind_df["close"].iloc[-1] / ind_df["close"].iloc[0] - 1
            alpha = stock_ret - ind_ret

            signals = []
            if alpha > 0.1:
                signals.append(
                    {
                        "date": end_date,
                        "type": "stock_alpha",
                        "direction": "buy",
                        "strength": min(1.0, safe_divide(alpha, 0.3, fill_value=0.0)),
                        "metadata": {
                            "stock_return": stock_ret,
                            "industry_return": ind_ret,
                            "alpha": alpha,
                            "industry": industry,
                        },
                    }
                )
            elif alpha < -0.1:
                signals.append(
                    {
                        "date": end_date,
                        "type": "stock_alpha",
                        "direction": "sell",
                        "strength": min(1.0, safe_divide(-alpha, 0.3, fill_value=0.0)),
                        "metadata": {
                            "stock_return": stock_ret,
                            "industry_return": ind_ret,
                            "alpha": alpha,
                            "industry": industry,
                        },
                    }
                )

            return pd.DataFrame(signals)

        except Exception as e:
            logger.debug("SectorRelativeSignal failed: %s", e)
            return _EMPTY_SIGNAL


class LimitUpDownSignal(SignalBase):
    name = "limit_signals"
    signal_type = "cross_sectional"
    description = "涨跌停信号"

    def __init__(
        self,
        consecutive_limit: int = 3,
        data_source=None,
    ):
        super().__init__(data_source)
        self.consecutive_limit = consecutive_limit

    def detect(
        self,
        symbol: str,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        end_date = normalize_date_str(end_date) or datetime.now().strftime("%Y-%m-%d")
        try:
            up_pool_df = self.data_source.get_limit_up_pool(end_date)
            down_pool_df = self.data_source.get_limit_down_pool(end_date)

            in_up_pool = False
            in_down_pool = False
            if up_pool_df is not None and not up_pool_df.empty:
                if "code" in up_pool_df.columns:
                    in_up_pool = symbol in up_pool_df["code"].values
                else:
                    in_up_pool = symbol in up_pool_df.index

            if down_pool_df is not None and not down_pool_df.empty:
                if "code" in down_pool_df.columns:
                    in_down_pool = symbol in down_pool_df["code"].values
                else:
                    in_down_pool = symbol in down_pool_df.index

            stock_df = self.data_source.get_stock_daily(
                symbol=symbol,
                end_date=end_date,
                count=self.consecutive_limit + 10,
            )

            consecutive_up = 0
            if stock_df is not None and len(stock_df) > 1:
                for i in range(len(stock_df) - 1, 0, -1):
                    if (
                        stock_df["close"].iloc[i]
                        >= stock_df["close"].iloc[i - 1] * 1.095
                    ):
                        consecutive_up += 1
                    else:
                        break

            signals = []
            if in_up_pool and consecutive_up >= self.consecutive_limit:
                signals.append(
                    {
                        "date": end_date,
                        "type": "limit_exhaustion",
                        "direction": "sell",
                        "strength": min(
                            1.0, safe_divide(consecutive_up, 10, fill_value=0.0)
                        ),
                        "metadata": {
                            "consecutive_up": consecutive_up,
                            "in_up_pool": True,
                        },
                    }
                )
            elif not in_up_pool and consecutive_up >= self.consecutive_limit:
                signals.append(
                    {
                        "date": end_date,
                        "type": "weak_limit_signal",
                        "direction": "weak_signal",
                        "strength": min(
                            1.0, safe_divide(consecutive_up, 10, fill_value=0.0)
                        ),
                        "metadata": {
                            "consecutive_up": consecutive_up,
                            "in_up_pool": False,
                        },
                    }
                )

            if in_down_pool:
                signals.append(
                    {
                        "date": end_date,
                        "type": "limit_down",
                        "direction": "sell",
                        "strength": 1.0,
                        "metadata": {"in_down_pool": True},
                    }
                )

            if signals:
                return pd.DataFrame(signals)
            return _EMPTY_SIGNAL

        except Exception as e:
            logger.debug("LimitUpDownSignal failed: %s", e)
            return _EMPTY_SIGNAL


class NorthFlowSignal(SignalBase):
    name = "north_flow"
    signal_type = "cross_sectional"
    description = "北向资金总体流向信号"

    def __init__(
        self,
        threshold: float = 50000000,
        data_source=None,
    ):
        super().__init__(data_source)
        self.threshold = threshold

    def detect(
        self,
        symbol: str,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        end_date = normalize_date_str(end_date) or datetime.now().strftime("%Y-%m-%d")
        try:
            end_dt = datetime.strptime(end_date, "%Y-%m-%d")
            start_dt = end_dt - timedelta(days=40)
            start_date = start_dt.strftime("%Y-%m-%d")

            north_df = self.data_source.get_north_money(
                start_date=start_date,
                end_date=end_date,
            )
            if north_df is None or north_df.empty:
                return _EMPTY_SIGNAL

            recent = north_df.tail(20)
            if len(recent) < 5:
                return _EMPTY_SIGNAL

            net_col = (
                "net_inflow" if "net_inflow" in recent.columns else "north_net_inflow"
            )
            total_net = recent[net_col].sum()
            recent_trend = (
                recent[net_col].iloc[-5:].mean() - recent[net_col].iloc[:5].mean()
            )

            signals = []
            if total_net > self.threshold and recent_trend > 0:
                signals.append(
                    {
                        "date": end_date,
                        "type": "north_bullish",
                        "direction": "buy",
                        "strength": min(
                            1.0,
                            safe_divide(total_net, self.threshold * 5, fill_value=0.0),
                        ),
                        "metadata": {
                            "total_net_inflow": total_net,
                            "trend": recent_trend,
                        },
                    }
                )
            elif total_net < -self.threshold:
                signals.append(
                    {
                        "date": end_date,
                        "type": "north_bearish",
                        "direction": "sell",
                        "strength": min(
                            1.0,
                            safe_divide(-total_net, self.threshold * 5, fill_value=0.0),
                        ),
                        "metadata": {
                            "total_net_inflow": total_net,
                            "trend": recent_trend,
                        },
                    }
                )

            return pd.DataFrame(signals)

        except Exception as e:
            logger.debug("NorthFlowSignal failed: %s", e)
            return _EMPTY_SIGNAL


class InstitutionalFlowSignal(SignalBase):
    name = "inst_flow"
    signal_type = "cross_sectional"
    description = "机构调研信号"

    def __init__(
        self,
        visit_count: int = 5,
        data_source=None,
    ):
        super().__init__(data_source)
        self.visit_count = visit_count

    def detect(
        self,
        symbol: str,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        end_date = normalize_date_str(end_date) or datetime.now().strftime("%Y-%m-%d")
        try:
            end_dt = datetime.strptime(end_date, "%Y-%m-%d")
            start_dt = end_dt - timedelta(days=90)
            start_date = start_dt.strftime("%Y-%m-%d")

            research_df = self.data_source.get_institutional_research(
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
            )
            if research_df is None or research_df.empty:
                return _EMPTY_SIGNAL

            recent_visits = len(research_df)

            signals = []
            if recent_visits > self.visit_count:
                signals.append(
                    {
                        "date": end_date,
                        "type": "institutional_attention",
                        "direction": "buy",
                        "strength": min(
                            1.0,
                            safe_divide(
                                recent_visits - self.visit_count,
                                self.visit_count * 2,
                                fill_value=0.0,
                            ),
                        ),
                        "metadata": {
                            "visit_count": recent_visits,
                            "threshold": self.visit_count,
                        },
                    }
                )

            return pd.DataFrame(signals)

        except Exception as e:
            logger.debug("InstitutionalFlowSignal failed: %s", e)
            return _EMPTY_SIGNAL


class ConceptRotationSignal(SignalBase):
    name = "concept_rotation"
    signal_type = "cross_sectional"
    description = "概念板块轮动信号"
    timeframe = "daily"

    def __init__(
        self,
        window: int = 5,
        top_n: int = 5,
        data_source=None,
    ):
        super().__init__(data_source)
        self.window = window
        self.top_n = top_n

    def detect(
        self,
        symbol: str,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        end_date = normalize_date_str(end_date) or datetime.now().strftime("%Y-%m-%d")
        try:
            concepts_df = self.data_source.get_concept_list()
            if concepts_df is None or concepts_df.empty:
                return _EMPTY_SIGNAL

            concept_returns = {}
            for _, row in concepts_df.iterrows():
                concept_name = row.get("concept_name", "")
                concept_code = row.get("code", "")
                if not concept_code:
                    continue
                try:
                    df = self.data_source.get_stock_daily(
                        concept_code,
                        end_date=end_date,
                        count=self.window + 1,
                    )
                    if df is not None and len(df) >= self.window + 1:
                        ret = (
                            df["close"].iloc[-1] / df["close"].iloc[0] - 1
                        )
                        concept_returns[concept_code] = {
                            "name": concept_name,
                            "return": ret,
                        }
                except Exception:
                    continue

            if len(concept_returns) < 2:
                return _EMPTY_SIGNAL

            sorted_concepts = sorted(
                concept_returns.items(),
                key=lambda x: x[1]["return"],
                reverse=True,
            )

            n = min(self.top_n, len(sorted_concepts))
            signals = []

            for i in range(n):
                code, info = sorted_concepts[i]
                rank = i + 1
                try:
                    components = self.data_source.get_index_components(
                        code, date=end_date
                    )
                    if components is not None and symbol in components:
                        strength = max(0.0, min(1.0, (n - rank + 1) / max(n, 1)))
                        signals.append(
                            {
                                "date": end_date,
                                "type": "concept_rotation_in",
                                "direction": "buy",
                                "strength": strength,
                                "metadata": {
                                    "concept": info["name"],
                                    "rank": rank,
                                    "window_return": info["return"],
                                },
                            }
                        )
                except Exception:
                    continue

            for i in range(n):
                code, info = sorted_concepts[-(i + 1)]
                rank_in_bottom = i + 1
                actual_rank = len(sorted_concepts) - n + rank_in_bottom
                try:
                    components = self.data_source.get_index_components(
                        code, date=end_date
                    )
                    if components is not None and symbol in components:
                        strength = max(0.0, min(1.0, (n - rank_in_bottom + 1) / max(n, 1)))
                        signals.append(
                            {
                                "date": end_date,
                                "type": "concept_rotation_out",
                                "direction": "sell",
                                "strength": strength,
                                "metadata": {
                                    "concept": info["name"],
                                    "rank": actual_rank,
                                    "window_return": info["return"],
                                },
                            }
                        )
                except Exception:
                    continue

            if signals:
                return pd.DataFrame(signals)
            return _EMPTY_SIGNAL

        except Exception as e:
            logger.debug("ConceptRotationSignal failed: %s", e)
            return _EMPTY_SIGNAL


__all__ = [
    "ConceptRotationSignal",
    "IndustryMomentumSignal",
    "InstitutionalFlowSignal",
    "LimitUpDownSignal",
    "NorthFlowSignal",
    "SectorRelativeSignal",
]
