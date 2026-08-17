from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Trade:
    entry_time: datetime
    exit_time: datetime
    direction: str  # "long" | "short"
    entry_price: float
    exit_price: float
    pnl_pct: float
    bars_held: int
    signal_name: str
    signal_strength: float

    @property
    def is_win(self) -> bool:
        return (self.direction == "long" and self.pnl_pct > 0) or (
            self.direction == "short" and self.pnl_pct > 0
        )


@dataclass
class BacktestReport:
    total_trades: int
    win_count: int
    loss_count: int
    win_rate: float
    total_pnl_pct: float
    avg_pnl: float
    max_drawdown: float
    sharpe: float
    trades: list[Trade] = field(default_factory=list)
    per_signal: dict[str, dict] = field(default_factory=dict)

    @staticmethod
    def print_report(report: BacktestReport) -> None:
        lines = [
            f"\n{'=' * 70}",
            "  回测报告 — Trading Simulator",
            f"{'=' * 70}",
            f"  总交易: {report.total_trades}",
            f"  胜率:   {report.win_count}/{report.total_trades} ({report.win_rate:.1%})"
            if report.total_trades
            else "  胜率:   N/A",
            f"  总收益: {report.total_pnl_pct:+.2f}%",
            f"  平均收益: {report.avg_pnl:+.3f}%" if report.total_trades else "",
            f"  最大回撤: {report.max_drawdown:.2f}%",
            f"  Sharpe: {report.sharpe:.3f}",
        ]
        lines.append("")
        lines.append(
            f"  {'信号名':<24s} {'交易':>5s} {'胜率':>8s} {'总收益':>8s} {'Sharpe':>8s}"
        )
        lines.append(
            f"  {'-' * 22:<24s} {'-' * 3:>5s} {'-' * 6:>8s} {'-' * 6:>8s} {'-' * 6:>8s}"
        )
        for name, ps in sorted(report.per_signal.items()):
            n = ps.get("trades", 0)
            wr = ps.get("win_rate", 0)
            ret = ps.get("total_pnl", 0)
            sh = ps.get("sharpe", 0)
            lines.append(f"  {name:<24s} {n:>5d} {wr:>7.1%} {ret:>+7.2f}% {sh:>7.3f}")
        lines.append(f"{'=' * 70}")
        print("\n".join(lines))


class TradingSimulator:
    def __init__(self, holding_period: int = 5):
        self.holding_period = holding_period

    def simulate(
        self,
        bars: list[dict],
        signal_events: list[dict],
        active_signals: list[str] | None = None,
    ) -> BacktestReport:
        active = set(active_signals) if active_signals else None
        trades: list[Trade] = []

        for ev in signal_events:
            if active and ev.get("signal_name") not in active:
                continue
            if ev.get("direction") not in ("buy", "sell"):
                continue
            sig_name = ev.get("signal_name", "?")
            strength = ev.get("strength", 0.0)

            # Find entry bar index
            entry_t = ev.get("bar_time")
            if isinstance(entry_t, str):
                from datetime import datetime

                entry_t = datetime.fromisoformat(entry_t)
            entry_idx = None
            for i, b in enumerate(bars):
                if b["time"] >= entry_t:
                    entry_idx = i
                    break
            if entry_idx is None or entry_idx >= len(bars) - 1:
                continue

            exit_idx = min(entry_idx + self.holding_period, len(bars) - 1)
            entry_price = bars[min(entry_idx + 1, len(bars) - 1)]["open"]
            exit_price = bars[exit_idx]["close"]
            direction = "long" if ev["direction"] == "buy" else "short"

            pnl = (exit_price / entry_price - 1) * 100
            if direction == "short":
                pnl = -pnl

            trades.append(
                Trade(
                    entry_time=bars[entry_idx]["time"],
                    exit_time=bars[exit_idx]["time"],
                    direction=direction,
                    entry_price=entry_price,
                    exit_price=exit_price,
                    pnl_pct=pnl,
                    bars_held=self.holding_period,
                    signal_name=sig_name,
                    signal_strength=strength,
                )
            )

        if not trades:
            return BacktestReport(
                total_trades=0,
                win_count=0,
                loss_count=0,
                win_rate=0,
                total_pnl_pct=0,
                avg_pnl=0,
                max_drawdown=0,
                sharpe=0,
            )

        returns = np.array([t.pnl_pct for t in trades])
        wins = [t for t in trades if t.is_win]
        losses = [t for t in trades if not t.is_win]
        win_rate = len(wins) / len(trades)

        cumulative = np.cumsum(returns)
        running_max = np.maximum.accumulate(cumulative)
        dd = cumulative - running_max
        max_dd = abs(min(dd)) if len(dd) > 0 else 0

        sharpe = (
            np.mean(returns) / np.std(returns) * np.sqrt(252)
            if len(returns) > 1 and np.std(returns) > 0
            else 0
        )

        # Per signal breakdown
        per_signal = {}
        for t in trades:
            if t.signal_name not in per_signal:
                per_signal[t.signal_name] = {"trades": 0, "wins": 0, "pnls": []}
            ps = per_signal[t.signal_name]
            ps["trades"] += 1
            if t.is_win:
                ps["wins"] += 1
            ps["pnls"].append(t.pnl_pct)

        for _name, ps in per_signal.items():
            pnl_arr = np.array(ps["pnls"])
            ps["win_rate"] = ps["wins"] / ps["trades"]
            ps["total_pnl"] = float(np.sum(pnl_arr))
            ps["sharpe"] = (
                float(np.mean(pnl_arr) / np.std(pnl_arr))
                if len(pnl_arr) > 1 and np.std(pnl_arr) > 0
                else 0
            )

        return BacktestReport(
            total_trades=len(trades),
            win_count=len(wins),
            loss_count=len(losses),
            win_rate=win_rate,
            total_pnl_pct=float(np.sum(returns)),
            avg_pnl=float(np.mean(returns)),
            max_drawdown=max_dd,
            sharpe=sharpe,
            trades=trades,
            per_signal=per_signal,
        )
