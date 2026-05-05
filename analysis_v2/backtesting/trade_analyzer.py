"""Trade-level analysis — FIFO round-trip reconstruction and trade metrics."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd


@dataclass
class RoundTrip:
    code: str
    buy_date: datetime
    sell_date: datetime
    buy_price: float
    sell_price: float
    shares: int
    pnl: float
    pnl_pct: float
    holding_days: int


@dataclass
class TradeAnalysisResult:
    round_trips: list[RoundTrip] = field(default_factory=list)
    total_trades: int = 0
    win_count: int = 0
    loss_count: int = 0
    win_rate: float = 0.0
    avg_win_pnl_pct: float = 0.0
    avg_loss_pnl_pct: float = 0.0
    payoff_ratio: float = 0.0
    expectancy: float = 0.0
    avg_holding_days: float = 0.0
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0
    holding_period_distribution: dict[str, int] = field(default_factory=lambda: {"short": 0, "medium": 0, "long": 0})
    avg_win_holding_days: float = 0.0
    avg_loss_holding_days: float = 0.0
    commission_to_return_ratio: float = 0.0
    avg_position_size_pct: float = 0.0
    max_position_size_pct: float = 0.0
    avg_turnover_per_trade: float = 0.0
    position_concentration: float = 0.0
    avg_win_position_size: float = 0.0
    avg_loss_position_size: float = 0.0

    def to_dict(self) -> dict:
        result = {
            "total_trades": self.total_trades,
            "win_count": self.win_count,
            "loss_count": self.loss_count,
            "win_rate": self.win_rate,
            "avg_win_pnl_pct": self.avg_win_pnl_pct,
            "avg_loss_pnl_pct": self.avg_loss_pnl_pct,
            "payoff_ratio": self.payoff_ratio,
            "expectancy": self.expectancy,
            "avg_holding_days": self.avg_holding_days,
            "max_consecutive_wins": self.max_consecutive_wins,
            "max_consecutive_losses": self.max_consecutive_losses,
            "holding_period_distribution": self.holding_period_distribution,
            "avg_win_holding_days": self.avg_win_holding_days,
            "avg_loss_holding_days": self.avg_loss_holding_days,
            "avg_position_size_pct": self.avg_position_size_pct,
            "max_position_size_pct": self.max_position_size_pct,
            "avg_turnover_per_trade": self.avg_turnover_per_trade,
            "position_concentration": self.position_concentration,
            "avg_win_position_size": self.avg_win_position_size,
            "avg_loss_position_size": self.avg_loss_position_size,
        }
        return result


def rebuild_round_trips(
    trade_log: list[dict],
) -> list[RoundTrip]:
    from collections import defaultdict

    buys: dict[str, deque[tuple[datetime, float, int]]] = defaultdict(deque)
    trips: list[RoundTrip] = []

    for t in sorted(trade_log, key=lambda x: x.get("date", "")):
        code = t.get("code", "")
        action = t.get("action", "").upper()
        size = abs(int(t.get("size", 0)))
        price = float(t.get("price", 0.0))
        date = t.get("date")
        if isinstance(date, str):
            date = datetime.strptime(date[:10], "%Y-%m-%d")

        if action == "BUY":
            buys[code].append((date, price, size))
        elif action == "SELL":
            remaining = size
            while remaining > 0 and buys[code]:
                buy_date, buy_price, buy_size = buys[code].popleft()
                matched = min(buy_size, remaining)
                pnl = (price - buy_price) * matched
                pnl_pct = (price - buy_price) / buy_price
                holding_days = (date - buy_date).days
                trips.append(RoundTrip(
                    code=code, buy_date=buy_date, sell_date=date,
                    buy_price=buy_price, sell_price=price, shares=matched,
                    pnl=pnl, pnl_pct=pnl_pct, holding_days=holding_days,
                ))
                remaining -= matched
                if buy_size > matched:
                    leftover = buy_size - matched
                    buys[code].appendleft((buy_date, buy_price, leftover))
    return trips


def compute_turnover_from_holdings(
    daily_holdings: list[dict],
) -> pd.Series:
    if not daily_holdings or len(daily_holdings) < 2:
        return pd.Series(dtype=float)

    dates = []
    turnovers = []
    prev_weights: dict[str, float] = {}

    for entry in daily_holdings:
        date = entry.get("date")
        holdings = entry.get("holdings", [])
        current = {h["code"]: h.get("weight", 0.0) for h in holdings}
        if prev_weights:
            all_codes = set(prev_weights) | set(current)
            turnover = sum(
                abs(current.get(c, 0.0) - prev_weights.get(c, 0.0))
                for c in all_codes
            ) / 2.0
            dates.append(date)
            turnovers.append(turnover)
        prev_weights = current

    return pd.Series(turnovers, index=pd.to_datetime(dates), name="turnover")


def analyze_positions(
    round_trips: list[RoundTrip],
    portfolio_values: pd.Series | None = None,
) -> dict:
    if not round_trips:
        return {
            "avg_position_size_pct": 0.0,
            "max_position_size_pct": 0.0,
            "avg_turnover_per_trade": 0.0,
            "position_concentration": 0.0,
            "avg_win_position_size": 0.0,
            "avg_loss_position_size": 0.0,
        }

    position_sizes = []
    for t in round_trips:
        trade_value = t.buy_price * t.shares
        if portfolio_values is not None and t.buy_date in portfolio_values.index:
            pv = float(portfolio_values.loc[t.buy_date])
            position_sizes.append(trade_value / pv if pv > 0 else 0.0)
        else:
            position_sizes.append(float(trade_value))

    sizes = np.array(position_sizes)
    avg_pos = float(sizes.mean())
    max_pos = float(sizes.max())

    total_trade_value = sizes.sum()
    if total_trade_value > 0:
        weights = sizes / total_trade_value
        hhi = float((weights**2).sum())
    else:
        hhi = 0.0

    wins = [sizes[i] for i, t in enumerate(round_trips) if t.pnl > 0]
    losses = [sizes[i] for i, t in enumerate(round_trips) if t.pnl <= 0]
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0

    return {
        "avg_position_size_pct": avg_pos,
        "max_position_size_pct": max_pos,
        "avg_turnover_per_trade": avg_pos,
        "position_concentration": hhi,
        "avg_win_position_size": avg_win,
        "avg_loss_position_size": avg_loss,
    }


def analyze_trades(
    trade_log: list[dict],
    round_trips: list[RoundTrip] | None = None,
    daily_holdings: list[dict] | None = None,
    total_commission: float = 0.0,
    total_return: float = 0.0,
    portfolio_values: pd.Series | None = None,
) -> TradeAnalysisResult:
    if round_trips is None:
        round_trips = rebuild_round_trips(trade_log)

    wins = [t for t in round_trips if t.pnl > 0]
    losses = [t for t in round_trips if t.pnl <= 0]

    total = len(round_trips)
    win_count = len(wins)
    loss_count = len(losses)
    win_rate = win_count / total if total > 0 else 0.0

    avg_win = float(np.mean([t.pnl_pct for t in wins])) if wins else 0.0
    avg_loss = float(np.mean([t.pnl_pct for t in losses])) if losses else 0.0
    payoff = abs(avg_win / avg_loss) if avg_loss != 0 else 0.0
    expectancy = win_rate * avg_win - (1 - win_rate) * abs(avg_loss)

    avg_hold = float(np.mean([t.holding_days for t in round_trips])) if round_trips else 0.0
    avg_win_hold = float(np.mean([t.holding_days for t in wins])) if wins else 0.0
    avg_loss_hold = float(np.mean([t.holding_days for t in losses])) if losses else 0.0

    max_cons_w = max_cons_l = 0
    cur_w = cur_l = 0
    for t in round_trips:
        if t.pnl > 0:
            cur_w += 1
            cur_l = 0
            max_cons_w = max(max_cons_w, cur_w)
        else:
            cur_l += 1
            cur_w = 0
            max_cons_l = max(max_cons_l, cur_l)

    short = sum(1 for t in round_trips if t.holding_days <= 5)
    medium = sum(1 for t in round_trips if 5 < t.holding_days <= 20)
    long_h = sum(1 for t in round_trips if t.holding_days > 20)

    cost_ratio = total_commission / total_return if total_return != 0 else 0.0

    pos_analysis = analyze_positions(round_trips, portfolio_values)

    return TradeAnalysisResult(
        round_trips=round_trips, total_trades=total,
        win_count=win_count, loss_count=loss_count, win_rate=win_rate,
        avg_win_pnl_pct=avg_win, avg_loss_pnl_pct=avg_loss,
        payoff_ratio=payoff, expectancy=expectancy,
        avg_holding_days=avg_hold,
        max_consecutive_wins=max_cons_w, max_consecutive_losses=max_cons_l,
        holding_period_distribution={"short": short, "medium": medium, "long": long_h},
        avg_win_holding_days=avg_win_hold,
        avg_loss_holding_days=avg_loss_hold,
        commission_to_return_ratio=cost_ratio,
        avg_position_size_pct=pos_analysis["avg_position_size_pct"],
        max_position_size_pct=pos_analysis["max_position_size_pct"],
        avg_turnover_per_trade=pos_analysis["avg_turnover_per_trade"],
        position_concentration=pos_analysis["position_concentration"],
        avg_win_position_size=pos_analysis["avg_win_position_size"],
        avg_loss_position_size=pos_analysis["avg_loss_position_size"],
    )
