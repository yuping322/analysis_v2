"""Event-driven trading rules — vendored from v3/rules/event_trading_rules.py."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from analysis_v2.core.component import ComponentBase, ComponentMeta, Lifecycle

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


def _empty_out(
    df: pd.DataFrame, rule_id: str, reason: str = "missing_cols"
) -> pd.DataFrame:
    out = df[["trade_date", "instrument"]].copy()
    out["pass_flag"] = 0
    out["reject_reason"] = reason
    out["rule_id"] = rule_id
    out["rule_level"] = "L2"
    out["action"] = ""
    return out


def _ensure_out(df: pd.DataFrame, rule_id: str, action: str) -> pd.DataFrame:
    out = df[["trade_date", "instrument"]].copy()
    out["pass_flag"] = 0
    out["reject_reason"] = ""
    out["rule_id"] = rule_id
    out["rule_level"] = "L2"
    out["action"] = action
    return out


def apply_tail_no_limitup_rule(
    df: pd.DataFrame,
    last_price_col: str = "last_price",
    high_limit_col: str = "high_limit",
) -> pd.DataFrame:
    """Sell if last_price < high_limit at market close (§11.10.1)."""
    out = _ensure_out(df, "tail_no_limitup", "sell")
    cols = {last_price_col, high_limit_col}
    if not cols.issubset(df.columns):
        return _empty_out(
            df, "tail_no_limitup", f"missing_cols {cols - set(df.columns)}"
        )
    fired = df[last_price_col] < df[high_limit_col] - 1e-6
    out["pass_flag"] = fired.astype(int)
    out.loc[~fired, "reject_reason"] = "is_limitup"
    return out


def apply_max_drawdown_stop_rule(
    df: pd.DataFrame,
    threshold_pct: float = 10.0,
    last_price_col: str = "last_price",
    high_allday_col: str = "high_allday",
) -> pd.DataFrame:
    """Sell if drawdown exceeds threshold (§11.10.3)."""
    out = _ensure_out(df, "max_drawdown_stop", "sell")
    cols = {last_price_col, high_allday_col}
    if not cols.issubset(df.columns):
        return _empty_out(
            df, "max_drawdown_stop", f"missing_cols {cols - set(df.columns)}"
        )
    threshold = 1.0 - threshold_pct / 100.0
    fired = df[last_price_col] < df[high_allday_col] * threshold
    out["pass_flag"] = fired.astype(int)
    out.loc[~fired, "reject_reason"] = "within_band"
    return out


def apply_five_min_crash_rule(
    df: pd.DataFrame,
    threshold_pct: float = 5.0,
    col_cur: str = "close_5m_0",
    col_prev: str = "close_5m_1",
) -> pd.DataFrame:
    """Sell if 5-min K-line crash (§11.10.4)."""
    out = _ensure_out(df, "five_min_crash", "sell")
    needed = {col_cur, col_prev}
    if not needed.issubset(df.columns):
        return _empty_out(
            df, "five_min_crash", f"missing_cols {needed - set(df.columns)}"
        )
    threshold = 1.0 - threshold_pct / 100.0
    fired = df[col_cur] < df[col_prev] * threshold
    out["pass_flag"] = fired.astype(int)
    out.loc[~fired, "reject_reason"] = "no_crash"
    return out


def apply_auction_weak_rule(
    df: pd.DataFrame,
    a1_p_cols: tuple[str, str, str] = ("a1_p_0", "a1_p_1", "a1_p_2"),
    prev_close_col: str = "prev_close",
) -> pd.DataFrame:
    """Sell if auction bidding weakens (§11.10.5)."""
    out = _ensure_out(df, "auction_weak", "sell")
    needed = set(a1_p_cols) | {prev_close_col}
    if not needed.issubset(df.columns):
        return _empty_out(
            df, "auction_weak", f"missing_cols {needed - set(df.columns)}"
        )
    a0, a1, a2 = a1_p_cols
    cond_trend = (df[a0] < df[a1]) | (df[a1] < df[a2])
    cond_weak = df[a0] / df[prev_close_col].replace(0, np.nan) < 0.98
    fired = (cond_trend | cond_weak).fillna(value=False).astype(bool)
    out["pass_flag"] = fired.astype(int)
    out.loc[~fired, "reject_reason"] = "auction_strong"
    return out


def apply_limit_up_board_entry_rule(
    df: pd.DataFrame,
    last_price_col: str = "last_price",
    high_limit_col: str = "high_limit",
) -> pd.DataFrame:
    """Buy if stock hits limit-up board (§9 template 3 / §11.1)."""
    out = _ensure_out(df, "limit_up_board_entry", "buy")
    cols = {last_price_col, high_limit_col}
    if not cols.issubset(df.columns):
        return _empty_out(
            df, "limit_up_board_entry", f"missing_cols {cols - set(df.columns)}"
        )
    fired = df[last_price_col] >= df[high_limit_col] - 1e-6
    out["pass_flag"] = fired.astype(int)
    out.loc[~fired, "reject_reason"] = "not_sealed"
    return out


def apply_break_limit_replay_rule(
    df: pd.DataFrame,
    yesterday_high_col: str = "yesterday_high",
    yesterday_high_limit_col: str = "yesterday_high_limit",
    today_high_col: str = "high",
    today_high_limit_col: str = "high_limit",
) -> pd.DataFrame:
    """Buy if stock breaks yesterday's high after limit-pump (§11.8.1)."""
    out = _ensure_out(df, "break_limit_replay", "buy")
    needed = {
        yesterday_high_col,
        yesterday_high_limit_col,
        today_high_col,
        today_high_limit_col,
    }
    if not needed.issubset(df.columns):
        return _empty_out(
            df, "break_limit_replay", f"missing_cols {needed - set(df.columns)}"
        )
    if "close" in df.columns:
        bombed_yesterday = (
            df[yesterday_high_col] >= df[yesterday_high_limit_col] - 1e-6
        ) & (df["close"].shift(1) < df[yesterday_high_limit_col] - 1e-6)
        fired = bombed_yesterday & (df[today_high_col] >= df[yesterday_high_col])
    else:
        fired = pd.Series(np.zeros(len(df), dtype=bool), index=df.index)
    out["pass_flag"] = fired.astype(int)
    out.loc[~fired, "reject_reason"] = "no_replay_signal"
    return out


class EventTradingComponent(ComponentBase):
    """Event-driven trading rules as a Component.

    Applies all event trading rules to a market-data panel and returns
    the combined buy/sell signals.

    Required context panels:
        - ``market_data``: raw panel with trade_date, instrument, and
          event-relevant columns (last_price, high_limit, etc.).

    Produces panel:
        - ``event_trading_signals``: combined event signals.
    """

    meta = ComponentMeta(
        name="event_trading",
        category="trading",
        lifecycle=Lifecycle.PERIPHERY,
        depends_on=("market_data",),
        description="Event-driven trading: limit-up/drawdown/crash/auction",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:
        md = ctx.panel("market_data")
        logger.info("EventTrading: evaluating event rules on %s", md.shape)
        results = {}
        try:
            results["tail_no_limitup"] = apply_tail_no_limitup_rule(md)
        except Exception as e:
            logger.warning("tail_no_limitup failed: %s", e)
        try:
            results["max_drawdown_stop"] = apply_max_drawdown_stop_rule(md)
        except Exception as e:
            logger.warning("max_drawdown_stop failed: %s", e)
        try:
            results["limit_up_entry"] = apply_limit_up_board_entry_rule(md)
        except Exception as e:
            logger.warning("limit_up_entry failed: %s", e)
        if results:
            return pd.concat(results.values(), ignore_index=True)
        return pd.DataFrame(
            columns=[
                "trade_date",
                "instrument",
                "pass_flag",
                "reject_reason",
                "rule_id",
                "rule_level",
                "action",
            ]
        )


__all__ = [
    "EventTradingComponent",
    "apply_auction_weak_rule",
    "apply_break_limit_replay_rule",
    "apply_five_min_crash_rule",
    "apply_limit_up_board_entry_rule",
    "apply_max_drawdown_stop_rule",
    "apply_tail_no_limitup_rule",
]
