from __future__ import annotations

import logging
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from analysis_v2.backtesting.types import TradeRecord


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
    holding_period_distribution: dict[str, int] = field(
        default_factory=lambda: {"short": 0, "medium": 0, "long": 0}
    )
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
        return {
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


def rebuild_round_trips(
    trade_log: list[dict] | list[TradeRecord],
) -> list[RoundTrip]:
    records = [
        TradeRecord.from_dict(t) if isinstance(t, dict) else t for t in trade_log
    ]
    records.sort(key=lambda r: r.date if hasattr(r.date, "strftime") else str(r.date))

    buys: dict[str, deque[tuple[datetime, float, int]]] = defaultdict(deque)
    shorts: dict[str, deque[tuple[datetime, float, int]]] = defaultdict(deque)
    trips: list[RoundTrip] = []
    logger = logging.getLogger(__name__)

    for t in records:
        code = t.code
        date = t.date
        if isinstance(date, str):
            date = datetime.strptime(date[:10], "%Y-%m-%d")

        if t.action == "BUY":
            remaining = t.size
            # 先匹配做空空单（平仓），计算真实盈亏
            while remaining > 0 and shorts[code]:
                sell_date, sell_price, sell_size = shorts[code].popleft()
                matched = min(sell_size, remaining)
                pnl = (sell_price - t.price) * matched  # 做空PnL = 卖出价 - 买入价
                pnl_pct = (
                    (sell_price - t.price) / sell_price if sell_price != 0 else 0.0
                )
                holding_days = (date - sell_date).days
                trips.append(
                    RoundTrip(
                        code=code,
                        buy_date=sell_date,
                        sell_date=date,
                        buy_price=sell_price,
                        sell_price=t.price,
                        shares=matched,
                        pnl=pnl,
                        pnl_pct=pnl_pct,
                        holding_days=holding_days,
                    )
                )
                remaining -= matched
                if sell_size > matched:
                    leftover = sell_size - matched
                    shorts[code].appendleft((sell_date, sell_price, leftover))
            # 剩余部分作为普通买入
            if remaining > 0:
                buys[code].append((date, t.price, remaining))
        elif t.action == "SELL":
            remaining = t.size
            while remaining > 0 and buys[code]:
                buy_date, buy_price, buy_size = buys[code].popleft()
                matched = min(buy_size, remaining)
                pnl = (t.price - buy_price) * matched
                pnl_pct = (t.price - buy_price) / buy_price
                holding_days = (date - buy_date).days
                trips.append(
                    RoundTrip(
                        code=code,
                        buy_date=buy_date,
                        sell_date=date,
                        buy_price=buy_price,
                        sell_price=t.price,
                        shares=matched,
                        pnl=pnl,
                        pnl_pct=pnl_pct,
                        holding_days=holding_days,
                    )
                )
                remaining -= matched
                if buy_size > matched:
                    leftover = buy_size - matched
                    buys[code].appendleft((buy_date, buy_price, leftover))
            if remaining > 0:
                # 做空交易：先卖出，后续买入回补时计算真实盈亏
                shorts[code].append((date, t.price, remaining))
                logger.debug(
                    "Short sell %s: %d shares @ %.2f on %s",
                    code,
                    remaining,
                    t.price,
                    date,
                )

    # 未回补的做空头寸记录为开放交易
    for code, short_list in shorts.items():
        for sell_date, sell_price, shares in short_list:
            trips.append(
                RoundTrip(
                    code=code,
                    buy_date=sell_date,
                    sell_date=sell_date,
                    buy_price=sell_price,
                    sell_price=sell_price,
                    shares=shares,
                    pnl=0.0,
                    pnl_pct=0.0,
                    holding_days=0,
                )
            )
    return trips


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

    avg_hold = (
        float(np.mean([t.holding_days for t in round_trips])) if round_trips else 0.0
    )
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
        round_trips=round_trips,
        total_trades=total,
        win_count=win_count,
        loss_count=loss_count,
        win_rate=win_rate,
        avg_win_pnl_pct=avg_win,
        avg_loss_pnl_pct=avg_loss,
        payoff_ratio=payoff,
        expectancy=expectancy,
        avg_holding_days=avg_hold,
        max_consecutive_wins=max_cons_w,
        max_consecutive_losses=max_cons_l,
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
