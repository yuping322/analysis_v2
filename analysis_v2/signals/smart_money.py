"""
聪明钱信号模块

功能:
- 龙虎榜信号
- 大宗交易信号
- 融资融券信号
- 北向资金个股信号
- 机构持仓信号
- 股东增减持信号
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


def _get_trading_days(data_source, end_date: str, count: int) -> list:
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    start_dt = end_dt - timedelta(days=int(count * 2))
    cal = data_source.get_trading_calendar(
        start_date=start_dt.strftime("%Y-%m-%d"),
        end_date=end_date,
    )
    if cal is None or len(cal) == 0:
        return []
    if hasattr(cal, "strftime"):
        return [d.strftime("%Y-%m-%d") for d in cal[-count:]]
    return [str(d)[:10] for d in cal[-count:]]


class DragonTigerSignal(SignalBase):
    name = "dragon_tiger"
    signal_type = "smart_money"
    description = "龙虎榜信号"

    def __init__(
        self,
        net_buy_rank: int = 5,
        data_source=None,
    ):
        super().__init__(data_source)
        self.net_buy_rank = net_buy_rank

    def detect(
        self,
        symbol: str,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        end_date = normalize_date_str(end_date) or datetime.now().strftime("%Y-%m-%d")
        try:
            dt_df = self.data_source.get_dragon_tiger_list(end_date)
            if dt_df is None or dt_df.empty:
                return _EMPTY_SIGNAL

            code_col = "symbol" if "symbol" in dt_df.columns else "code"
            row = dt_df[dt_df[code_col] == symbol]
            if row.empty:
                return _EMPTY_SIGNAL

            row = row.iloc[0]
            net_amount = int(row.get("net_amount", 0))
            seat_type = str(row.get("seat_type", "unknown"))

            signals = []
            if net_amount > 0 and seat_type == "institutional":
                signals.append(
                    {
                        "date": end_date,
                        "type": "smart_money_buying",
                        "direction": "buy",
                        "strength": min(
                            1.0, safe_divide(abs(net_amount), 1e8, fill_value=0.0)
                        ),
                        "metadata": {"net_amount": net_amount, "seat_type": seat_type},
                    }
                )
            elif net_amount < 0:
                signals.append(
                    {
                        "date": end_date,
                        "type": "smart_money_selling",
                        "direction": "sell",
                        "strength": min(
                            1.0, safe_divide(abs(net_amount), 1e8, fill_value=0.0)
                        ),
                        "metadata": {"net_amount": net_amount, "seat_type": seat_type},
                    }
                )

            return pd.DataFrame(signals)

        except Exception as e:
            logger.debug("DragonTigerSignal failed: %s", e)
            return _EMPTY_SIGNAL


class BlockDealSignal(SignalBase):
    name = "block_deal"
    signal_type = "smart_money"
    description = "大宗交易信号"

    def __init__(
        self,
        premium: float = 0.05,
        discount: float = 0.10,
        data_source=None,
    ):
        super().__init__(data_source)
        self.premium = premium
        self.discount = discount

    def detect(
        self,
        symbol: str,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        end_date = normalize_date_str(end_date) or datetime.now().strftime("%Y-%m-%d")
        try:
            end_dt = datetime.strptime(end_date, "%Y-%m-%d")
            start_dt = end_dt - timedelta(days=30)
            start_date = start_dt.strftime("%Y-%m-%d")

            block_df = self.data_source.get_block_deal(
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
            )
            if block_df is None or block_df.empty:
                return _EMPTY_SIGNAL

            signals = []
            for _, row in block_df.iterrows():
                premium_discount = row.get("premium_discount", 0)
                amount = row.get("amount", 0)

                if premium_discount > self.premium:
                    signals.append(
                        {
                            "date": str(row.get("date", end_date))[:10],
                            "type": "block_accumulation",
                            "direction": "buy",
                            "strength": min(
                                1.0, safe_divide(premium_discount, 0.2, fill_value=0.0)
                            ),
                            "metadata": {
                                "premium_discount": premium_discount,
                                "amount": amount,
                            },
                        }
                    )
                elif premium_discount < -self.discount:
                    signals.append(
                        {
                            "date": str(row.get("date", end_date))[:10],
                            "type": "block_dumping",
                            "direction": "sell",
                            "strength": min(
                                1.0, safe_divide(-premium_discount, 0.2, fill_value=0.0)
                            ),
                            "metadata": {
                                "premium_discount": premium_discount,
                                "amount": amount,
                            },
                        }
                    )

            return pd.DataFrame(signals)

        except Exception as e:
            logger.debug("BlockDealSignal failed: %s", e)
            return _EMPTY_SIGNAL


class MarginBalanceSignal(SignalBase):
    name = "margin_flow"
    signal_type = "smart_money"
    description = "融资融券信号"

    def __init__(
        self,
        window: int = 5,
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
            start_dt = end_dt - timedelta(days=int(self.window * 2))
            start_date = start_dt.strftime("%Y-%m-%d")

            margin_df = self.data_source.get_margin_trading(
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
            )
            if margin_df is None or len(margin_df) < self.window:
                return _EMPTY_SIGNAL

            stock_df = self.data_source.get_stock_daily(
                symbol=symbol,
                end_date=end_date,
                count=self.window + 2,
            )
            if stock_df is None or len(stock_df) < 2:
                return _EMPTY_SIGNAL

            net_buy_col = (
                "fin_net_buy"
                if "fin_net_buy" in margin_df.columns
                else "margin_net_buy"
            )
            if net_buy_col not in margin_df.columns:
                if (
                    "margin_buy" in margin_df.columns
                    and "margin_repay" in margin_df.columns
                ):
                    margin_df["margin_net_buy"] = (
                        margin_df["margin_buy"] - margin_df["margin_repay"]
                    )
                    net_buy_col = "margin_net_buy"
                else:
                    return _EMPTY_SIGNAL

            recent_margin = margin_df[net_buy_col].tail(self.window)
            margin_trend = recent_margin.iloc[-1] - recent_margin.iloc[0]
            close_trend = stock_df["close"].iloc[-1] - stock_df["close"].iloc[0]

            signals = []
            if margin_trend > 0 and close_trend > 0:
                signals.append(
                    {
                        "date": end_date,
                        "type": "leveraged_buying",
                        "direction": "buy",
                        "strength": min(
                            1.0,
                            safe_divide(
                                margin_trend, abs(margin_trend) + 1e8, fill_value=0.0
                            ),
                        ),
                        "metadata": {
                            "margin_net_buy_change": margin_trend,
                            "close_change": close_trend,
                        },
                    }
                )
            elif margin_trend < 0 and close_trend < 0:
                signals.append(
                    {
                        "date": end_date,
                        "type": "deleveraging",
                        "direction": "sell",
                        "strength": min(
                            1.0,
                            safe_divide(
                                -margin_trend, abs(margin_trend) + 1e8, fill_value=0.0
                            ),
                        ),
                        "metadata": {
                            "margin_net_buy_change": margin_trend,
                            "close_change": close_trend,
                        },
                    }
                )

            return pd.DataFrame(signals)

        except Exception as e:
            logger.debug("MarginBalanceSignal failed: %s", e)
            return _EMPTY_SIGNAL


class NorthFlowStockSignal(SignalBase):
    name = "north_stock"
    signal_type = "smart_money"
    description = "北向资金个股信号"

    def __init__(
        self,
        holding_chg: float = 0.005,
        data_source=None,
    ):
        super().__init__(data_source)
        self.holding_chg = holding_chg

    def detect(
        self,
        symbol: str,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        end_date = normalize_date_str(end_date) or datetime.now().strftime("%Y-%m-%d")
        try:
            dates = _get_trading_days(self.data_source, end_date, 30)
            if len(dates) < 5:
                return _EMPTY_SIGNAL

            records = []
            for d in dates:
                try:
                    df = self.data_source.get_north_money_holdings(
                        symbol=symbol,
                        start_date=d,
                        end_date=d,
                    )
                    if df is not None and not df.empty:
                        latest = df.iloc[-1]
                        ratio = latest.get(
                            "hold_ratio", latest.get("holding_ratio", np.nan)
                        )
                        if pd.notna(ratio):
                            records.append({"date": d, "ratio": ratio})
                except Exception:
                    continue

            if len(records) < 3:
                return _EMPTY_SIGNAL

            ratio_df = pd.DataFrame(records).sort_values("date")
            first_ratio = ratio_df["ratio"].iloc[0]
            last_ratio = ratio_df["ratio"].iloc[-1]
            ratio_change = last_ratio - first_ratio

            signals = []
            if ratio_change > self.holding_chg:
                signals.append(
                    {
                        "date": end_date,
                        "type": "north_buying",
                        "direction": "buy",
                        "strength": min(
                            1.0,
                            safe_divide(
                                ratio_change, self.holding_chg * 3, fill_value=0.0
                            ),
                        ),
                        "metadata": {
                            "holding_ratio_change": ratio_change,
                            "first_ratio": first_ratio,
                            "last_ratio": last_ratio,
                        },
                    }
                )
            elif ratio_change < -self.holding_chg:
                signals.append(
                    {
                        "date": end_date,
                        "type": "north_selling",
                        "direction": "sell",
                        "strength": min(
                            1.0,
                            safe_divide(
                                -ratio_change, self.holding_chg * 3, fill_value=0.0
                            ),
                        ),
                        "metadata": {
                            "holding_ratio_change": ratio_change,
                            "first_ratio": first_ratio,
                            "last_ratio": last_ratio,
                        },
                    }
                )

            return pd.DataFrame(signals)

        except Exception as e:
            logger.debug("NorthFlowStockSignal failed: %s", e)
            return _EMPTY_SIGNAL


class InstitutionalHoldingSignal(SignalBase):
    name = "inst_holding"
    signal_type = "smart_money"
    description = "机构持仓信号"

    def __init__(
        self,
        qoq_chg: float = 0.05,
        data_source=None,
    ):
        super().__init__(data_source)
        self.qoq_chg = qoq_chg

    def detect(
        self,
        symbol: str,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        end_date = normalize_date_str(end_date) or datetime.now().strftime("%Y-%m-%d")
        try:
            end_dt = datetime.strptime(end_date, "%Y-%m-%d")
            start_dt = end_dt - timedelta(days=365)
            start_date = start_dt.strftime("%Y-%m-%d")

            holding_df = self.data_source.get_institution_holdings(
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
            )
            if holding_df is None or holding_df.empty:
                return _EMPTY_SIGNAL

            if "change_shares" in holding_df.columns:
                total_change = holding_df["change_shares"].sum()
            elif "holding_ratio" in holding_df.columns and len(holding_df) >= 2:
                total_change = (
                    holding_df["holding_ratio"].iloc[-1]
                    - holding_df["holding_ratio"].iloc[0]
                )
            else:
                return _EMPTY_SIGNAL

            signals = []
            if (
                total_change > 0
                and safe_divide(
                    abs(total_change), abs(total_change) + 1, fill_value=0.0
                )
                > self.qoq_chg
            ):
                signals.append(
                    {
                        "date": end_date,
                        "type": "inst_accumulation",
                        "direction": "buy",
                        "strength": min(
                            1.0,
                            safe_divide(
                                abs(total_change),
                                abs(total_change) + 1e6,
                                fill_value=0.0,
                            ),
                        ),
                        "metadata": {"total_change": total_change},
                    }
                )
            elif (
                total_change < 0
                and safe_divide(
                    abs(total_change), abs(total_change) + 1, fill_value=0.0
                )
                > self.qoq_chg
            ):
                signals.append(
                    {
                        "date": end_date,
                        "type": "inst_reduction",
                        "direction": "sell",
                        "strength": min(
                            1.0,
                            safe_divide(
                                abs(total_change),
                                abs(total_change) + 1e6,
                                fill_value=0.0,
                            ),
                        ),
                        "metadata": {"total_change": total_change},
                    }
                )

            return pd.DataFrame(signals)

        except Exception as e:
            logger.debug("InstitutionalHoldingSignal failed: %s", e)
            return _EMPTY_SIGNAL


class InsiderTradeSignal(SignalBase):
    name = "insider_trade"
    signal_type = "smart_money"
    description = "股东增减持信号"

    def __init__(
        self,
        amount: float = 1000000,
        data_source=None,
    ):
        super().__init__(data_source)
        self.amount = amount

    def detect(
        self,
        symbol: str,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        end_date = normalize_date_str(end_date) or datetime.now().strftime("%Y-%m-%d")
        try:
            end_dt = datetime.strptime(end_date, "%Y-%m-%d")
            start_dt = end_dt - timedelta(days=365)
            start_date = start_dt.strftime("%Y-%m-%d")

            changes_df = self.data_source.get_shareholder_changes(
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
            )
            if changes_df is None or changes_df.empty:
                return _EMPTY_SIGNAL

            signals = []
            for _, row in changes_df.iterrows():
                change_type = row.get("change_type", "")
                change_shares = row.get("change_shares", row.get("change_ratio", 0))
                date_val = str(row.get("date", end_date))[:10]

                if change_type == "increase" and abs(change_shares) >= self.amount:
                    signals.append(
                        {
                            "date": date_val,
                            "type": "insider_buying",
                            "direction": "buy",
                            "strength": min(
                                1.0,
                                safe_divide(
                                    abs(change_shares), self.amount * 5, fill_value=0.0
                                ),
                            ),
                            "metadata": {
                                "change_shares": change_shares,
                                "change_type": change_type,
                            },
                        }
                    )
                elif change_type == "decrease" and abs(change_shares) >= self.amount:
                    signals.append(
                        {
                            "date": date_val,
                            "type": "insider_selling",
                            "direction": "sell",
                            "strength": min(
                                1.0,
                                safe_divide(
                                    abs(change_shares), self.amount * 5, fill_value=0.0
                                ),
                            ),
                            "metadata": {
                                "change_shares": change_shares,
                                "change_type": change_type,
                            },
                        }
                    )

            return pd.DataFrame(signals)

        except Exception as e:
            logger.debug("InsiderTradeSignal failed: %s", e)
            return _EMPTY_SIGNAL


__all__ = [
    "BlockDealSignal",
    "DragonTigerSignal",
    "InsiderTradeSignal",
    "InstitutionalHoldingSignal",
    "MarginBalanceSignal",
    "NorthFlowStockSignal",
]


class DragonTigerAlphaSignal(SignalBase):
    """龙虎榜 alpha 截面因子信号.

    基于 dragon_tiger 每日 net_amount 进行截面排序：
    - Top decile net_amount → buy（主力净买入最强）
    - Bottom decile net_amount → sell（主力净卖出最凶）

    用法:
        signal = DragonTigerAlphaSignal(top_pct=0.1)
        result = signal.detect(end_date="2026-07-01")
    """

    name = "dragon_tiger_alpha"
    signal_type = "cross_sectional"
    timeframe = "daily"
    description = "龙虎榜 Alpha 截面因子 — 基于 net_amount 排序"
    tags = ["smart_money", "dragon_tiger", "cross_sectional", "alpha"]

    def __init__(
        self,
        top_pct: float = 0.1,
        min_dt_stocks: int = 10,
        data_source=None,
    ):
        super().__init__(data_source)
        if not 0 < top_pct <= 0.5:
            raise ValueError(f"top_pct must be in (0, 0.5], got {top_pct}")
        self.top_pct = top_pct
        self.min_dt_stocks = min_dt_stocks

    def detect(
        self,
        symbol: str = "",
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """Detect dragon-tiger alpha signals.

        If symbol is given, returns signal for that symbol.
        If symbol is empty, returns all signals for the latest date.
        """
        end_date = normalize_date_str(end_date) or datetime.now().strftime("%Y-%m-%d")
        try:
            # Try to get dragon_tiger data from data_source or read parquet directly
            dt_df = self._get_dt_data(end_date)
            if dt_df is None or dt_df.empty:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )
            if len(dt_df) < self.min_dt_stocks:
                logger.debug(
                    "DragonTigerAlphaSignal: only %d stocks (need %d)",
                    len(dt_df),
                    self.min_dt_stocks,
                )
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            # Cross-sectional rank by net_amount
            dt_df = dt_df.sort_values("net_amount", ascending=False).reset_index(
                drop=True
            )
            dt_df["rank"] = dt_df["net_amount"].rank(ascending=False, pct=True)

            top_threshold = self.top_pct
            bottom_threshold = 1.0 - self.top_pct

            signals = []
            code_col = "symbol" if "symbol" in dt_df.columns else "code"

            for _, row in dt_df.iterrows():
                sym = str(row.get(code_col, ""))
                if not sym:
                    continue

                rank_pct = row["rank"]
                net_amount = float(row.get("net_amount", 0))

                if rank_pct <= top_threshold:
                    # Top decile — strong buy signal
                    strength = min(1.0, (1.0 - rank_pct / top_threshold) * 0.5 + 0.5)
                    signals.append(
                        {
                            "date": str(row.get("date", end_date))[:10],
                            "type": self.name,
                            "direction": "buy",
                            "strength": round(strength, 4),
                            "metadata": {
                                "net_amount": net_amount,
                                "rank_pct": round(rank_pct, 4),
                                "decile": "top",
                            },
                        }
                    )
                elif rank_pct > bottom_threshold:
                    # Bottom decile — sell signal
                    strength = min(
                        1.0, (rank_pct - bottom_threshold) / self.top_pct * 0.5 + 0.5
                    )
                    signals.append(
                        {
                            "date": str(row.get("date", end_date))[:10],
                            "type": self.name,
                            "direction": "sell",
                            "strength": round(strength, 4),
                            "metadata": {
                                "net_amount": net_amount,
                                "rank_pct": round(rank_pct, 4),
                                "decile": "bottom",
                            },
                        }
                    )

            # If a specific symbol was requested, filter
            if symbol:
                signals = [
                    s
                    for s in signals
                    if s.get("metadata", {}).get("symbol") == symbol
                    or s.get("symbol") == symbol
                ]

            return pd.DataFrame(signals)

        except Exception as e:
            logger.debug("DragonTigerAlphaSignal failed: %s", e)
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

    def _get_dt_data(self, end_date: str) -> pd.DataFrame | None:
        """Read dragon_tiger data for cross-sectional ranking."""
        try:
            if self.data_source is not None:
                dt_df = self.data_source.get_dragon_tiger_list(end_date)
                if dt_df is not None and not dt_df.empty:
                    return dt_df
        except Exception:
            pass

        # Fallback: read parquet directly
        try:
            from analysis_v2.data.event_live import fetch as _fetch_event

            dt_df = _fetch_event("dragon_tiger", date=end_date)
            if dt_df is None or dt_df.empty:
                return None
            if "net_amount" in dt_df.columns:
                return (
                    dt_df.groupby(["symbol", "date"], as_index=False)["net_amount"]
                    .sum()
                    .sort_values("net_amount", ascending=False)
                )
            return dt_df
        except Exception as e:
            logger.debug("DragonTigerAlphaSignal: parquet fallback failed: %s", e)

        return None
