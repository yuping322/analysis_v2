"""PositionMonitor - 持仓状态跟踪 for real-time market timing engine.

Uses a signal rule registry instead of hardcoded if/elif chains,
making it easy to add new signals without modifying core logic.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..core.types import Position, PositionUpdate

logger = logging.getLogger(__name__)


@dataclass
class SignalRule:
    condition: Callable[[dict[str, Any]], bool]
    action: str
    reason_template: str
    confidence_fn: Callable[[dict[str, Any]], float]
    state: str


def _st(ev: dict[str, Any]) -> float:
    return ev["strength"]


def _st_bounded(ev: dict[str, Any], multiplier: float = 1.0) -> float:
    return min(ev["strength"] * multiplier, 1.0)


DAILY_SIGNAL_RULES: list[SignalRule] = [
    SignalRule(
        condition=lambda ev: (
            ev["name"] == "rsi_signal" and ev["from"] == "buy" and ev["to"] == "sell"
        ),
        action="REDUCE",
        reason_template="RSI turned from buy to sell (strength={strength:.2f})",
        confidence_fn=_st,
        state="warning",
    ),
    SignalRule(
        condition=lambda ev: ev["name"] == "volume_climax",
        action="REDUCE",
        reason_template="Volume climax triggered (strength={strength:.2f}), consider take profit",
        confidence_fn=_st,
        state="warning",
    ),
    SignalRule(
        condition=lambda ev: (
            ev["name"] == "super_trend" and ev["from"] == "buy" and ev["to"] == "sell"
        ),
        action="EXIT",
        reason_template="SuperTrend reversed: buy → sell (strength={strength:.2f})",
        confidence_fn=lambda ev: _st_bounded(ev, 1.2),
        state="exit_triggered",
    ),
    SignalRule(
        condition=lambda ev: (
            ev["name"] == "golden_cross" and ev["from"] == "buy" and ev["to"] == "sell"
        ),
        action="EXIT",
        reason_template="GoldenCross reversed: buy → sell, major trend change",
        confidence_fn=lambda ev: _st_bounded(ev, 1.3),
        state="exit_triggered",
    ),
    SignalRule(
        condition=lambda ev: (
            ev["name"] == "macd_cross" and ev["from"] == "buy" and ev["to"] == "sell"
        ),
        action="REDUCE",
        reason_template="MACD turned bearish (strength={strength:.2f})",
        confidence_fn=_st,
        state="warning",
    ),
    SignalRule(
        condition=lambda ev: (
            ev["name"] == "rsi_signal" and ev["to"] == "sell" and ev["strength"] > 0.7
        ),
        action="ALERT",
        reason_template="RSI strongly overbought (strength={strength:.2f})",
        confidence_fn=_st,
        state="warning",
    ),
    SignalRule(
        condition=lambda ev: ev["name"] == "vol_breakout",
        action="ALERT",
        reason_template="Volatility breakout detected (strength={strength:.2f})",
        confidence_fn=_st,
        state="warning",
    ),
]

MINUTE_SIGNAL_RULES: list[SignalRule] = [
    SignalRule(
        condition=lambda ev: ev["name"] == "vwap" and ev["to"] == "sell",
        action="ALERT",
        reason_template="VWAP breakdown triggered (strength={strength:.2f})",
        confidence_fn=lambda _: 0.7,
        state="warning",
    ),
    SignalRule(
        condition=lambda ev: (
            ev["name"] == "intraday_volume_spike" and ev["to"] == "sell"
        ),
        action="REDUCE",
        reason_template="Volume spike sell signal (strength={strength:.2f})",
        confidence_fn=lambda _: 0.8,
        state="warning",
    ),
    SignalRule(
        condition=lambda ev: ev["name"] == "intraday_breakout" and ev["to"] == "sell",
        action="EXIT",
        reason_template="Intraday range breakdown (strength={strength:.2f})",
        confidence_fn=lambda _: 0.9,
        state="exit_triggered",
    ),
    SignalRule(
        condition=lambda ev: (
            ev["name"] == "intraday_momentum"
            and ev["to"] == "sell"
            and ev["strength"] > 0.8
        ),
        action="ALERT",
        reason_template="Momentum crash (strength={strength:.2f})",
        confidence_fn=lambda _: 0.85,
        state="warning",
    ),
    SignalRule(
        condition=lambda ev: (
            ev["name"] == "intraday_time_pattern"
            and ev["to"] == "buy"
            and ev["strength"] >= 0.6
        ),
        action="ADD",
        reason_template="Late session rally (strength={strength:.2f})",
        confidence_fn=lambda _: 0.7,
        state="normal",
    ),
    SignalRule(
        condition=lambda ev: ev["name"] == "intraday_pullback" and ev["to"] == "buy",
        action="ADD",
        reason_template="Pullback buy opportunity (strength={strength:.2f})",
        confidence_fn=lambda _: 0.65,
        state="normal",
    ),
    SignalRule(
        condition=lambda ev: ev["name"] == "intraday_liquidity" and ev["to"] == "sell",
        action="REDUCE",
        reason_template="Liquidity crisis detected (strength={strength:.2f})",
        confidence_fn=lambda _: 0.75,
        state="warning",
    ),
]


class PositionMonitor:
    def __init__(self):
        self._lock = threading.Lock()
        self._signal_states: dict[str, dict[str, str]] = {}
        self._minute_states: dict[str, dict[str, str]] = {}
        self._positions: dict[str, Position] = {}

    def add_position(self, position: Position) -> None:
        with self._lock:
            self._positions[position.symbol] = position
            if position.symbol not in self._signal_states:
                self._signal_states[position.symbol] = {}

    def remove_position(self, symbol: str) -> None:
        with self._lock:
            self._positions.pop(symbol, None)
            self._signal_states.pop(symbol, None)
            self._minute_states.pop(symbol, None)

    def get_position(self, symbol: str) -> Position | None:
        with self._lock:
            return self._positions.get(symbol)

    def _collect_triggered(
        self,
        results: list[Any],
        states: dict[str, dict[str, str]],
        symbol: str,
    ) -> tuple[dict[str, str], list[dict[str, Any]]]:
        prev_states = states.get(symbol, {}).copy()
        current_states: dict[str, str] = {}
        triggered: list[dict[str, Any]] = []

        for r in results:
            current_states[r.signal_name] = r.direction
            prev_dir = prev_states.get(r.signal_name)
            if prev_dir is not None and prev_dir != r.direction:
                triggered.append(
                    {
                        "signal_name": r.signal_name,
                        "from": prev_dir,
                        "to": r.direction,
                        "strength": r.strength,
                        "signal_type": r.signal_type,
                    }
                )

        states[symbol] = current_states
        return current_states, triggered

    def _evaluate_rules(
        self,
        triggered: list[dict[str, Any]],
        rules: list[SignalRule],
    ) -> list[PositionUpdate]:
        updates: list[PositionUpdate] = []
        for ev in triggered:
            ev["name"] = ev["signal_name"]
            for rule in rules:
                if rule.condition(ev):
                    updates.append(
                        PositionUpdate(
                            symbol=ev.get("symbol", ""),
                            action=rule.action,
                            reason=rule.reason_template.format(**ev),
                            confidence=rule.confidence_fn(ev),
                            triggered_signals=[ev],
                            current_state=rule.state,
                        )
                    )
        return updates

    def update(self, results: list[Any]) -> list[PositionUpdate]:
        with self._lock:
            if not results:
                return []

            symbol = results[0].symbol
            position = self._positions.get(symbol)
            if position is None:
                return []

            _, triggered = self._collect_triggered(results, self._signal_states, symbol)

            if not triggered:
                return [
                    PositionUpdate(
                        symbol=symbol,
                        action="HOLD",
                        reason="No signal state changes detected",
                        confidence=1.0,
                        current_state="normal",
                    )
                ]

            updates = self._evaluate_rules(triggered, DAILY_SIGNAL_RULES)
            for u in updates:
                u.symbol = symbol

            if not updates:
                updates.append(
                    PositionUpdate(
                        symbol=symbol,
                        action="HOLD",
                        reason=f"Monitoring: {len(triggered)} signal state changes, no action needed",
                        confidence=0.5,
                        triggered_signals=triggered,
                        current_state="normal",
                    )
                )

            return updates

    def update_minute(self, results: list[Any]) -> list[PositionUpdate]:
        with self._lock:
            if not results:
                return []

            symbol = results[0].symbol
            position = self._positions.get(symbol)
            if position is None:
                return []

            _, triggered = self._collect_triggered(results, self._minute_states, symbol)

            updates = self._evaluate_rules(triggered, MINUTE_SIGNAL_RULES)
            for u in updates:
                u.symbol = symbol

            if not updates:
                updates.append(
                    PositionUpdate(
                        symbol=symbol,
                        action="HOLD",
                        reason=f"Minute monitoring: {len(triggered)} state changes, no action needed",
                        confidence=0.5,
                        triggered_signals=triggered,
                        current_state="normal",
                    )
                )

            return updates

    def suggest_size(
        self,
        symbol: str,
        confidence: float = 0.5,
        total_capital: float = 1_000_000,
        max_percent: float = 0.1,
    ) -> dict:
        """根据信号强度和置信度建议仓位大小。

        Args:
            symbol: 股票代码。
            confidence: 决策置信度 (0~1)。
            total_capital: 总资金量。
            max_percent: 单只股票最大仓位比例。

        Returns:
            {"symbol": str, "suggested_qty": int, "suggested_amount": float,
             "reason": str, "confidence_adjusted": bool}
        """
        with self._lock:
            position = self._positions.get(symbol)
            if position is None:
                return {
                    "symbol": symbol,
                    "suggested_qty": 0,
                    "suggested_amount": 0,
                    "reason": "No position found",
                    "confidence_adjusted": False,
                }

            max_amount = total_capital * max_percent
            entry_price = position.entry_price
            if entry_price <= 0:
                return {
                    "symbol": symbol,
                    "suggested_qty": 0,
                    "suggested_amount": 0,
                    "reason": "Invalid entry price",
                    "confidence_adjusted": False,
                }

            current_qty = position.quantity
            current_value = current_qty * entry_price

            # 按置信度调整最大仓位
            adjusted_max = max_amount * min(confidence * 1.5, 1.0)
            available = max(0, adjusted_max - current_value)

            if available > 0:
                suggested_amount = min(available, adjusted_max * 0.3)
                suggested_qty = max(
                    int(suggested_amount / entry_price / 100) * 100, 100
                )
                reason = (
                    f"Signal confidence {confidence:.2f}, available ${available:.0f}"
                )
            else:
                suggested_qty = 0
                suggested_amount = 0
                reason = (
                    f"Position at limit (${current_value:.0f} >= ${adjusted_max:.0f})"
                )

            return {
                "symbol": symbol,
                "suggested_qty": suggested_qty,
                "suggested_amount": suggested_amount,
                "reason": reason,
                "confidence_adjusted": confidence < 1.0,
            }
