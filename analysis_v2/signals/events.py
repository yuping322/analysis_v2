"""
事件驱动信号模块

包含:
- EarningsCalendarSignal: 财报日历效应
- DividendExDateSignal: 除权除息信号
- RestrictedUnlockSignal: 限售解禁信号
- ShareRepurchaseSignal: 股票回购信号
- EquityPledgeSignal: 股权质押风险
- CorpActionSignal: 公司行为（ST/改名）
"""

from __future__ import annotations

import logging

import pandas as pd

from .base import SignalBase

logger = logging.getLogger(__name__)

_EMPTY = pd.DataFrame(columns=["date", "type", "direction", "strength", "metadata"])


class EarningsCalendarSignal(SignalBase):
    name = "earnings_drift"
    signal_type = "event"
    description = "财报日历效应信号"

    def __init__(
        self, pre_window=10, post_window=5, lookback_days=90, data_source=None
    ):
        super().__init__(data_source)
        self.pre_window = pre_window
        self.post_window = post_window
        self.lookback_days = lookback_days

    def detect(self, symbol: str, end_date=None) -> pd.DataFrame:
        signals = []
        try:
            income = self.data_source.get_financial(symbol, "income", "quarterly")
            if income is None or income.empty:
                return _EMPTY
            income = income.sort_index()
            if "publish_date" not in income.columns:
                return _EMPTY
            latest = income.iloc[-1]
            earnings_date = str(latest["publish_date"])[:10]
            if not earnings_date or earnings_date == "nan":
                return _EMPTY

            daily = self.data_source.get_stock_daily(
                symbol, end_date=earnings_date, count=self.lookback_days
            )
            if daily is None or daily.empty or len(daily) < 20:
                return _EMPTY

            daily = daily.sort_index()
            daily["ma5"] = daily["close"].rolling(5).mean()
            daily["ma20"] = daily["close"].rolling(20).mean()

            pre_idx = daily.index.get_loc(daily.index[-1]) - 1
            pre_start = max(0, pre_idx - self.pre_window)
            pre_day = daily.iloc[pre_start : pre_idx + 1]
            if len(pre_day) >= 5:
                last_ma5 = pre_day["ma5"].iloc[-1]
                last_ma20 = pre_day["ma20"].iloc[-1]
                if last_ma5 > last_ma20:
                    signals.append(
                        {
                            "date": earnings_date,
                            "type": "pre_earnings_momentum",
                            "direction": "buy",
                            "strength": min(1.0, (last_ma5 / last_ma20 - 1) * 10),
                            "metadata": {
                                "ma5": float(last_ma5),
                                "ma20": float(last_ma20),
                            },
                        }
                    )

            close_today = daily["close"].iloc[-1]
            close_yesterday = (
                daily["close"].iloc[-2] if len(daily) >= 2 else close_today
            )
            gap_pct = (close_today - close_yesterday) / close_yesterday
            if gap_pct > 0.02:
                signals.append(
                    {
                        "date": earnings_date,
                        "type": "post_earnings_momentum",
                        "direction": "buy",
                        "strength": min(1.0, gap_pct / 0.05),
                        "metadata": {"gap_pct": float(gap_pct)},
                    }
                )

        except Exception as e:
            logger.warning("EarningsCalendarSignal detect failed for %s: %s", symbol, e)
            return _EMPTY

        return pd.DataFrame(signals)


class DividendExDateSignal(SignalBase):
    name = "dividend_ex"
    signal_type = "event"
    description = "除权除息信号"

    def __init__(self, min_yield=0.02, window=60, data_source=None):
        super().__init__(data_source)
        self.min_yield = min_yield
        self.window = window

    def detect(self, symbol: str, end_date=None) -> pd.DataFrame:
        signals = []
        try:
            div_df = self.data_source.get_dividend(symbol)
            if div_df is None or div_df.empty:
                return _EMPTY

            div_df = div_df.sort_index()
            if "ex_date" not in div_df.columns:
                return _EMPTY
            latest = div_df.iloc[-1]
            ex_date_str = str(latest["ex_date"])[:10]
            if not ex_date_str or ex_date_str == "nan":
                return _EMPTY

            cash_div = float(latest.get("cash_dividend_per_share", 0) or 0)
            if cash_div <= 0:
                return _EMPTY

            daily = self.data_source.get_stock_daily(
                symbol, end_date=ex_date_str, count=self.window
            )
            if daily is None or daily.empty:
                return _EMPTY

            daily = daily.sort_index()
            daily_dates = [str(d)[:10] for d in daily.index]
            ex_idx = None
            for i in range(len(daily_dates) - 1, -1, -1):
                if daily_dates[i] <= ex_date_str:
                    ex_idx = i
                    break
            if ex_idx is None:
                return _EMPTY

            close_before = float(daily["close"].iloc[ex_idx])
            if close_before <= 0:
                return _EMPTY
            div_yield = cash_div / close_before

            days_from_end = len(daily_dates) - 1 - ex_idx
            if days_from_end <= 10 and div_yield > self.min_yield:
                signals.append(
                    {
                        "date": ex_date_str,
                        "type": "ex_date_anticipation",
                        "direction": "buy",
                        "strength": min(1.0, (div_yield - self.min_yield) / 0.05),
                        "metadata": {
                            "dividend_yield": float(div_yield),
                            "cash_dividend": float(cash_div),
                        },
                    }
                )

            if len(daily_dates) > ex_idx + 1 and daily_dates[ex_idx + 1] == ex_date_str:
                on_ex_close = float(daily["close"].iloc[ex_idx + 1])
                expected_open = close_before - cash_div
                diff_pct = (on_ex_close - expected_open) / expected_open
                if diff_pct > 0:
                    signals.append(
                        {
                            "date": ex_date_str,
                            "type": "fill_right",
                            "direction": "buy",
                            "strength": min(1.0, diff_pct / 0.03),
                            "metadata": {
                                "pre_close": float(close_before),
                                "expected_open": float(expected_open),
                                "actual_close": float(on_ex_close),
                            },
                        }
                    )
                else:
                    signals.append(
                        {
                            "date": ex_date_str,
                            "type": "exhaust_right",
                            "direction": "sell",
                            "strength": min(1.0, abs(diff_pct) / 0.03),
                            "metadata": {
                                "pre_close": float(close_before),
                                "expected_open": float(expected_open),
                                "actual_close": float(on_ex_close),
                            },
                        }
                    )

        except Exception as e:
            logger.warning("DividendExDateSignal detect failed for %s: %s", symbol, e)
            return _EMPTY

        return pd.DataFrame(signals)


class RestrictedUnlockSignal(SignalBase):
    name = "restricted_unlock"
    signal_type = "event"
    description = "限售解禁信号"

    def __init__(self, unlock_pct=0.05, data_source=None):
        super().__init__(data_source)
        self.unlock_pct = unlock_pct

    def detect(self, symbol: str, end_date=None) -> pd.DataFrame:
        signals = []
        try:
            release_df = self.data_source.get_restricted_release()
            if (
                release_df is None
                or release_df.empty
                or "symbol" not in release_df.columns
            ):
                return _EMPTY

            symbol_releases = release_df[release_df["symbol"] == symbol]
            if symbol_releases.empty:
                return _EMPTY

            symbol_releases = symbol_releases.sort_values("release_date")
            latest = symbol_releases.iloc[-1]
            release_date_str = str(latest.get("release_date", ""))[:10]
            released_shares = float(latest.get("released_shares", 0) or 0)
            total_shares = float(latest.get("total_shares", 0) or 0)
            if total_shares <= 0:
                return _EMPTY
            ratio = (released_shares / total_shares) * 100
            threshold = self.unlock_pct * 100

            near_high_boost = 1.0
            try:
                daily = self.data_source.get_stock_daily(
                    symbol, end_date=release_date_str, count=30
                )
                if daily is not None and not daily.empty and len(daily) >= 20:
                    daily = daily.sort_index()
                    close = daily["close"]
                    recent_high = close.iloc[-20:].max()
                    current_close = close.iloc[-1]
                    if (
                        recent_high > 0
                        and (recent_high - current_close) / recent_high < 0.02
                    ):
                        near_high_boost = 1.5
            except Exception:
                logger.warning("events: near_high computation failed")

            if ratio > threshold:
                signals.append(
                    {
                        "date": release_date_str,
                        "type": "unlock_pressure",
                        "direction": "sell",
                        "strength": min(
                            1.0, (ratio / threshold) * 0.8 * near_high_boost
                        ),
                        "metadata": {
                            "released_shares": float(released_shares),
                            "total_shares": float(total_shares),
                            "ratio_pct": float(ratio),
                        },
                    }
                )

        except Exception as e:
            logger.warning("RestrictedUnlockSignal detect failed for %s: %s", symbol, e)
            return _EMPTY

        return pd.DataFrame(signals)


class ShareRepurchaseSignal(SignalBase):
    name = "share_repurchase"
    signal_type = "event"
    description = "股票回购信号"

    def __init__(self, exec_ratio=0.5, data_source=None):
        super().__init__(data_source)
        self.exec_ratio = exec_ratio

    def detect(self, symbol: str, end_date=None) -> pd.DataFrame:
        signals = []
        try:
            repo_df = self.data_source.get_repurchase_data(symbol)
            if repo_df is None or repo_df.empty:
                return _EMPTY

            repo_df = repo_df.sort_index()
            latest = repo_df.iloc[-1]

            progress_ratio = float(latest.get("progress_ratio", 0) or 0)
            buy_amount = float(latest.get("buy_amount", 0) or 0)
            announce_date = str(latest.get("announce_date", ""))[:10]

            if progress_ratio > self.exec_ratio:
                strength = min(1.0, progress_ratio * 0.7)
                if buy_amount > 10_000_000:
                    strength = min(1.0, strength + 0.2)
                signals.append(
                    {
                        "date": announce_date,
                        "type": "management_confidence",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {
                            "progress_ratio": float(progress_ratio),
                            "buy_amount": float(buy_amount),
                        },
                    }
                )

        except Exception as e:
            logger.warning("ShareRepurchaseSignal detect failed for %s: %s", symbol, e)
            return _EMPTY

        return pd.DataFrame(signals)


class EquityPledgeSignal(SignalBase):
    name = "equity_pledge"
    signal_type = "event"
    description = "股权质押风险信号"

    def __init__(self, pledge_pct=0.5, warning_drop=0.3, data_source=None):
        super().__init__(data_source)
        self.pledge_pct = pledge_pct
        self.warning_drop = warning_drop

    def detect(self, symbol: str, end_date=None) -> pd.DataFrame:
        signals = []
        try:
            pledge_df = self.data_source.get_equity_pledge(symbol)
            if pledge_df is None or pledge_df.empty:
                return _EMPTY

            latest = pledge_df.iloc[-1]
            pledge_ratio = float(latest.get("pledge_ratio", 0) or 0)

            signal_date = end_date[:10] if end_date else ""

            daily = None
            try:
                daily = self.data_source.get_stock_daily(
                    symbol, end_date=signal_date, count=120
                )
            except Exception:
                pass

            if pledge_ratio > self.pledge_pct:
                strength = min(
                    1.0, (pledge_ratio - self.pledge_pct) / (1 - self.pledge_pct)
                )
                metadata = {"pledge_ratio": float(pledge_ratio)}

                signals.append(
                    {
                        "date": signal_date,
                        "type": "high_pledge_risk",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": metadata,
                    }
                )

                if daily is not None and not daily.empty and len(daily) >= 60:
                    daily = daily.sort_index()
                    avg_price_60d = daily["close"].iloc[-60:].mean()
                    estimated_pledge_price = avg_price_60d * 0.6
                    current_price = daily["close"].iloc[-1]
                    if estimated_pledge_price > 0:
                        drop_from_pledge = (
                            estimated_pledge_price - current_price
                        ) / estimated_pledge_price
                        metadata["estimated_pledge_price"] = float(
                            estimated_pledge_price
                        )
                        metadata["drop_from_pledge_pct"] = float(drop_from_pledge)
                        if drop_from_pledge > self.warning_drop:
                            signals.append(
                                {
                                    "date": signal_date,
                                    "type": "liquidation_risk",
                                    "direction": "sell",
                                    "strength": min(1.0, drop_from_pledge / 0.5),
                                    "metadata": dict(metadata),
                                }
                            )

        except Exception as e:
            logger.warning("EquityPledgeSignal detect failed for %s: %s", symbol, e)
            return _EMPTY

        return pd.DataFrame(signals)


class CorpActionSignal(SignalBase):
    name = "corp_action"
    signal_type = "event"
    description = "公司行为信号（ST/改名）"

    def __init__(self, data_source=None):
        super().__init__(data_source)

    def detect(self, symbol: str, end_date=None) -> pd.DataFrame:
        signals = []
        try:
            info = self.data_source.get_stock_info(symbol)
            if not info:
                return _EMPTY

            st_status = str(info.get("st_status", "") or "")
            name = str(info.get("name", "") or "")
            signal_date = end_date[:10] if end_date else ""

            has_st = "ST" in st_status.upper() or "ST" in name.upper()

            if has_st:
                signals.append(
                    {
                        "date": signal_date,
                        "type": "st_warning",
                        "direction": "sell",
                        "strength": 0.8,
                        "metadata": {"st_status": st_status, "name": name},
                    }
                )
                return pd.DataFrame(signals)

            st_list = self.data_source.get_st_stocks()
            is_st_now = symbol in st_list if st_list else False

            if not has_st and not is_st_now:
                signals.append(
                    {
                        "date": signal_date,
                        "type": "st_removal_recovery",
                        "direction": "buy",
                        "strength": 0.6,
                        "metadata": {"name": name, "st_status": st_status},
                    }
                )

            try:
                name_history = self.data_source.get_name_history(symbol)
                if name_history is not None and not name_history.empty:
                    name_history = name_history.sort_index()
                    prev_name = str(name_history.iloc[-1].get("name", ""))
                    if prev_name and prev_name != name:
                        signals.append(
                            {
                                "date": signal_date,
                                "type": "concept_speculation",
                                "direction": "buy",
                                "strength": 0.5,
                                "metadata": {
                                    "new_name": name,
                                    "previous_name": prev_name,
                                },
                            }
                        )
            except Exception:
                pass

        except Exception as e:
            logger.warning("CorpActionSignal detect failed for %s: %s", symbol, e)
            return _EMPTY

        return pd.DataFrame(signals)


class ManagementHoldingsChangeSignal(SignalBase):
    name = "management_holdings_change"
    signal_type = "event"
    description = "管理层增持集群信号"

    def __init__(self, threshold_pct=0.001, data_source=None):
        super().__init__(data_source)
        self.threshold_pct = threshold_pct

    def detect(self, symbol: str, end_date=None) -> pd.DataFrame:
        signals = []
        try:
            holdings = self.data_source.get_management_holdings(symbol)
            if holdings is None or holdings.empty:
                return _EMPTY

            holdings = holdings.sort_index()
            if (
                "change_type" not in holdings.columns
                and "shares" not in holdings.columns
            ):
                return _EMPTY

            if "change_type" in holdings.columns:
                filtered = holdings[holdings["change_type"] == "增持"]
            else:
                filtered = holdings[holdings["shares"] > 0]

            if filtered.empty:
                return _EMPTY

            if "total_shares" in filtered.columns:
                total_shares = float(filtered["total_shares"].iloc[0])
            else:
                total_shares = 1.0

            daily_map = {}
            for idx in filtered.index:
                d = str(idx)[:10]
                shares_val = float(filtered.loc[idx].get("shares", 0) or 0)
                daily_map[d] = daily_map.get(d, 0) + shares_val

            for d, net_shares in daily_map.items():
                ratio = net_shares / total_shares if total_shares > 0 else 0
                if ratio > self.threshold_pct:
                    num_tx = int((filtered.index.astype(str).str[:10] == d).sum())
                    signals.append(
                        {
                            "date": d,
                            "type": "management_accumulation",
                            "direction": "buy",
                            "strength": min(1.0, ratio / 0.01),
                            "metadata": {
                                "total_net_shares": float(net_shares),
                                "ratio": float(ratio),
                                "num_transactions": int(num_tx),
                            },
                        }
                    )

        except Exception as e:
            logger.warning(
                "ManagementHoldingsChangeSignal detect failed for %s: %s", symbol, e
            )
            return _EMPTY

        return pd.DataFrame(signals)


class DividendPlanHighRatioSignal(SignalBase):
    name = "dividend_plan_high_ratio"
    signal_type = "event"
    description = "高分红预案信号"

    def __init__(self, min_dividend_ratio=0.05, data_source=None):
        super().__init__(data_source)
        self.min_dividend_ratio = min_dividend_ratio

    def detect(self, symbol: str, end_date=None) -> pd.DataFrame:
        signals = []
        try:
            plans = self.data_source.get_dividend_plan(symbol)
            if plans is None or plans.empty:
                return _EMPTY

            plans = plans.sort_index()
            required = {"announce_date", "dividend_ratio", "plan_type"}
            if not required.intersection(plans.columns):
                return _EMPTY

            for idx in reversed(plans.index):
                ratio_val = float(plans.loc[idx].get("dividend_ratio", 0) or 0)
                plan_type = str(plans.loc[idx].get("plan_type", "") or "")
                announce = str(plans.loc[idx].get("announce_date", ""))[:10]

                if "预案" in plan_type and ratio_val > self.min_dividend_ratio:
                    signals.append(
                        {
                            "date": announce,
                            "type": "high_dividend_plan",
                            "direction": "buy",
                            "strength": min(1.0, ratio_val / 0.10),
                            "metadata": {
                                "dividend_ratio": float(ratio_val),
                                "announce_date": announce,
                            },
                        }
                    )
                    break

        except Exception as e:
            logger.warning(
                "DividendPlanHighRatioSignal detect failed for %s: %s", symbol, e
            )
            return _EMPTY

        return pd.DataFrame(signals)


class PerformanceExpressSurpriseSignal(SignalBase):
    name = "performance_express_surprise"
    signal_type = "event"
    description = "业绩快报超预期信号"

    def __init__(self, growth_threshold=0.20, data_source=None):
        super().__init__(data_source)
        self.growth_threshold = growth_threshold

    def detect(self, symbol: str, end_date=None) -> pd.DataFrame:
        signals = []
        try:
            expresses = self.data_source.get_performance_express(symbol)
            if expresses is None or expresses.empty:
                return _EMPTY

            expresses = expresses.sort_index()
            required = {"end_date", "net_profit_yoy"}
            if not required.intersection(expresses.columns):
                return _EMPTY

            current = expresses.iloc[-1]
            current_yoy = float(current.get("net_profit_yoy", 0) or 0)
            current_end = str(current.get("end_date", ""))[:10]
            current_pub = str(current.get("publish_date", ""))[:10]

            if current_yoy > self.growth_threshold:
                accelerating = False
                if len(expresses) >= 2:
                    prev = expresses.iloc[-2]
                    prev_yoy = float(prev.get("net_profit_yoy", 0) or 0)
                    accelerating = current_yoy > prev_yoy
                else:
                    accelerating = True

                if accelerating:
                    signals.append(
                        {
                            "date": current_pub or current_end,
                            "type": "profit_surprise",
                            "direction": "buy",
                            "strength": min(1.0, current_yoy / 0.50),
                            "metadata": {
                                "net_profit_yoy": float(current_yoy),
                                "end_date": current_end,
                                "publish_date": current_pub,
                            },
                        }
                    )

        except Exception as e:
            logger.warning(
                "PerformanceExpressSurpriseSignal detect failed for %s: %s", symbol, e
            )
            return _EMPTY

        return pd.DataFrame(signals)


class ShareholderConcentrationChangeSignal(SignalBase):
    name = "shareholder_concentration_change"
    signal_type = "event"
    description = "股东集中度突变信号"

    def __init__(self, threshold_delta=0.05, data_source=None):
        super().__init__(data_source)
        self.threshold_delta = threshold_delta

    def detect(self, symbol: str, end_date=None) -> pd.DataFrame:
        signals = []
        try:
            changes = self.data_source.get_shareholder_changes(symbol)
            if changes is None or changes.empty:
                return _EMPTY

            changes = changes.sort_index()
            if "top10_hold_pct" not in changes.columns:
                return _EMPTY

            top10 = changes["top10_hold_pct"].astype(float)
            if len(top10) < 2:
                return _EMPTY

            delta = top10.iloc[-1] - top10.iloc[-2]
            latest_pct = top10.iloc[-1]
            latest_end = (
                str(changes.index[-1])[:10]
                if hasattr(changes.index[-1], "strftime")
                else str(changes.index[-1])[:10]
            )

            if abs(delta) > self.threshold_delta:
                direction = "buy" if delta > 0 else "sell"
                signal_type = (
                    "concentration_increase" if delta > 0 else "concentration_decrease"
                )
                signals.append(
                    {
                        "date": latest_end,
                        "type": signal_type,
                        "direction": direction,
                        "strength": min(1.0, abs(delta) / 0.10),
                        "metadata": {
                            "delta_pct": float(delta),
                            "top10_hold_pct": float(latest_pct),
                            "end_date": latest_end,
                        },
                    }
                )

        except Exception as e:
            logger.warning(
                "ShareholderConcentrationChangeSignal detect failed for %s: %s",
                symbol,
                e,
            )
            return _EMPTY

        return pd.DataFrame(signals)


class MarketAnomalySignal(SignalBase):
    name = "market_anomaly"
    signal_type = "event"
    description = "市场异动信号"

    def __init__(self, window: int = 5, data_source=None):
        super().__init__(data_source)
        self.window = window

    def detect(self, symbol: str, end_date=None) -> pd.DataFrame:
        signals = []
        try:
            anomalies = self.data_source.get_market_anomalies()
            if anomalies is None or anomalies.empty:
                return _EMPTY

            code_col = next(
                (
                    c
                    for c in ["code", "代码", "symbol", "ts_code", "stock_code"]
                    if c in anomalies.columns
                ),
                None,
            )
            if code_col is None:
                return _EMPTY
            anomalies[code_col] = anomalies[code_col].astype(str)
            symbol_code = symbol.split(".", maxsplit=1)[0] if "." in symbol else symbol
            symbol_anomalies = anomalies[
                (anomalies[code_col] == symbol_code)
                | (anomalies[code_col].str.split(".").str[0] == symbol_code)
            ]
            if symbol_anomalies.empty:
                return _EMPTY

            board_col = "板块" if "板块" in symbol_anomalies.columns else None
            has_direct_change_pct = "change_pct" in symbol_anomalies.columns

            for _, row in symbol_anomalies.iterrows():
                change_pct = 0.0
                volume_ratio = 0.0
                if has_direct_change_pct:
                    # Direct column takes precedence
                    try:
                        change_pct = float(row.get("change_pct", 0) or 0.0)
                    except (ValueError, TypeError):
                        change_pct = 0.0
                else:
                    info_col = (
                        "相关信息" if "相关信息" in symbol_anomalies.columns else None
                    )
                    if info_col:
                        info_str = str(row.get(info_col, ""))
                        parts = info_str.split(",")
                        if len(parts) >= 3:
                            try:
                                change_pct = float(parts[2])
                            except (ValueError, TypeError):
                                change_pct = 0.0

                anomaly_type = (
                    str(row.get(board_col, "general_anomaly"))
                    if board_col
                    else "general_anomaly"
                )

                direction = (
                    "buy" if change_pct > 0 else ("sell" if change_pct < 0 else "hold")
                )

                strength = max(0.0, min(abs(change_pct) / 10.0, 1.0))

                date_val = str(end_date or "")[:10]

                signals.append(
                    {
                        "date": date_val,
                        "type": anomaly_type,
                        "direction": direction,
                        "strength": float(strength),
                        "metadata": {
                            "change_pct": float(change_pct),
                            "anomaly_type": anomaly_type,
                        },
                    }
                )

        except Exception as e:
            logger.warning("MarketAnomalySignal detect failed for %s: %s", symbol, e)
            return _EMPTY

        return pd.DataFrame(signals)


__all__ = [
    "CorpActionSignal",
    "DividendExDateSignal",
    "DividendPlanHighRatioSignal",
    "EarningsCalendarSignal",
    "EquityPledgeSignal",
    "ManagementHoldingsChangeSignal",
    "PerformanceExpressSurpriseSignal",
    "RestrictedUnlockSignal",
    "ShareRepurchaseSignal",
    "ShareholderConcentrationChangeSignal",
]
