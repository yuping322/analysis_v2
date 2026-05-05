"""PositionMonitor - 持仓状态跟踪 for real-time market timing engine."""

import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import logging

logger = logging.getLogger(__name__)


@dataclass
class Position:
    symbol: str
    entry_price: float = 0.0
    entry_date: str = ""
    quantity: float = 0.0
    current_price: float = 0.0


@dataclass
class PositionUpdate:
    symbol: str
    action: str
    reason: str = ""
    confidence: float = 0.0
    triggered_signals: List[Dict[str, Any]] = field(default_factory=list)
    current_state: str = "normal"


class PositionMonitor:

    def __init__(self):
        self._lock = threading.Lock()
        self._signal_states: Dict[str, Dict[str, str]] = {}
        self._minute_states: Dict[str, Dict[str, str]] = {}
        self._positions: Dict[str, Position] = {}

    def add_position(self, position: Position) -> None:
        with self._lock:
            self._positions[position.symbol] = position
            if position.symbol not in self._signal_states:
                self._signal_states[position.symbol] = {}

    def remove_position(self, symbol: str) -> None:
        with self._lock:
            self._positions.pop(symbol, None)
            self._signal_states.pop(symbol, None)

    def get_position(self, symbol: str) -> Optional[Position]:
        with self._lock:
            return self._positions.get(symbol)

    def update(self, results: List[Any]) -> List[PositionUpdate]:
        with self._lock:
            if not results:
                return []

            symbol = results[0].symbol
            position = self._positions.get(symbol)
            if position is None:
                return []

            prev_states = self._signal_states.get(symbol, {}).copy()
            current_states: Dict[str, str] = {}
            triggered: List[Dict[str, Any]] = []

            for r in results:
                current_states[r.signal_name] = r.direction
                prev_dir = prev_states.get(r.signal_name)
                if prev_dir is not None and prev_dir != r.direction:
                    triggered.append({
                        "signal_name": r.signal_name,
                        "from": prev_dir,
                        "to": r.direction,
                        "strength": r.strength,
                        "signal_type": r.signal_type,
                    })

            self._signal_states[symbol] = current_states

            if not triggered:
                return [PositionUpdate(
                    symbol=symbol,
                    action="HOLD",
                    reason="No signal state changes detected",
                    confidence=1.0,
                    current_state="normal",
                )]

            updates: List[PositionUpdate] = []
            for ev in triggered:
                name = ev["signal_name"]
                frm = ev["from"]
                to = ev["to"]
                strength = ev["strength"]

                if name == "rsi_signal" and frm == "buy" and to == "sell":
                    updates.append(PositionUpdate(
                        symbol=symbol,
                        action="REDUCE",
                        reason=f"RSI turned from buy to sell (strength={strength:.2f})",
                        confidence=strength,
                        triggered_signals=[ev],
                        current_state="warning",
                    ))
                if name == "volume_climax":
                    updates.append(PositionUpdate(
                        symbol=symbol,
                        action="REDUCE",
                        reason=f"Volume climax triggered (strength={strength:.2f}), consider take profit",
                        confidence=strength,
                        triggered_signals=[ev],
                        current_state="warning",
                    ))
                if name == "super_trend" and frm == "buy" and to == "sell":
                    updates.append(PositionUpdate(
                        symbol=symbol,
                        action="EXIT",
                        reason=f"SuperTrend reversed: buy → sell (strength={strength:.2f})",
                        confidence=min(strength * 1.2, 1.0),
                        triggered_signals=[ev],
                        current_state="exit_triggered",
                    ))
                if name == "golden_cross" and frm == "buy" and to == "sell":
                    updates.append(PositionUpdate(
                        symbol=symbol,
                        action="EXIT",
                        reason=f"GoldenCross reversed: buy → sell, major trend change",
                        confidence=min(strength * 1.3, 1.0),
                        triggered_signals=[ev],
                        current_state="exit_triggered",
                    ))
                if name == "macd_cross" and frm == "buy" and to == "sell":
                    updates.append(PositionUpdate(
                        symbol=symbol,
                        action="REDUCE",
                        reason=f"MACD turned bearish (strength={strength:.2f})",
                        confidence=strength,
                        triggered_signals=[ev],
                        current_state="warning",
                    ))
                if name == "rsi_signal" and to == "sell" and strength > 0.7:
                    updates.append(PositionUpdate(
                        symbol=symbol,
                        action="ALERT",
                        reason=f"RSI strongly overbought (strength={strength:.2f})",
                        confidence=strength,
                        triggered_signals=[ev],
                        current_state="warning",
                    ))
                if name == "vol_breakout":
                    updates.append(PositionUpdate(
                        symbol=symbol,
                        action="ALERT",
                        reason=f"Volatility breakout detected (strength={strength:.2f})",
                        confidence=strength,
                        triggered_signals=[ev],
                        current_state="warning",
                    ))

            if not updates:
                updates.append(PositionUpdate(
                    symbol=symbol,
                    action="HOLD",
                    reason=f"Monitoring: {len(triggered)} signal state changes, no action needed",
                    confidence=0.5,
                    triggered_signals=triggered,
                    current_state="normal",
                ))

            return updates

    def update_minute(self, results: List[Any]) -> List[PositionUpdate]:
        with self._lock:
            if not results:
                return []

            symbol = results[0].symbol
            position = self._positions.get(symbol)
            if position is None:
                return []

            prev_states = self._minute_states.get(symbol, {}).copy()
            current_states: Dict[str, str] = {}
            triggered: List[Dict[str, Any]] = []

            for r in results:
                current_states[r.signal_name] = r.direction
                prev_dir = prev_states.get(r.signal_name)
                if prev_dir is not None and prev_dir != r.direction:
                    triggered.append({
                        "signal_name": r.signal_name,
                        "from": prev_dir,
                        "to": r.direction,
                        "strength": r.strength,
                        "signal_type": r.signal_type,
                    })

            self._minute_states[symbol] = current_states

            updates: List[PositionUpdate] = []
            for ev in triggered:
                name = ev["signal_name"]
                to = ev["to"]
                strength = ev["strength"]

                if name == "vwap" and to == "sell":
                    updates.append(PositionUpdate(
                        symbol=symbol, action="ALERT",
                        reason=f"VWAP breakdown triggered (strength={strength:.2f})",
                        confidence=0.7, triggered_signals=[ev], current_state="warning",
                    ))
                if name == "intraday_volume_spike" and to == "sell":
                    updates.append(PositionUpdate(
                        symbol=symbol, action="REDUCE",
                        reason=f"Volume spike sell signal (strength={strength:.2f})",
                        confidence=0.8, triggered_signals=[ev], current_state="warning",
                    ))
                if name == "intraday_breakout" and to == "sell":
                    updates.append(PositionUpdate(
                        symbol=symbol, action="EXIT",
                        reason=f"Intraday range breakdown (strength={strength:.2f})",
                        confidence=0.9, triggered_signals=[ev], current_state="exit_triggered",
                    ))
                if name == "intraday_momentum" and to == "sell" and strength > 0.8:
                    updates.append(PositionUpdate(
                        symbol=symbol, action="ALERT",
                        reason=f"Momentum crash (strength={strength:.2f})",
                        confidence=0.85, triggered_signals=[ev], current_state="warning",
                    ))
                if name == "intraday_time_pattern" and to == "buy" and strength >= 0.6:
                    updates.append(PositionUpdate(
                        symbol=symbol, action="ADD",
                        reason=f"Late session rally (strength={strength:.2f})",
                        confidence=0.7, triggered_signals=[ev], current_state="normal",
                    ))
                if name == "intraday_pullback" and to == "buy":
                    updates.append(PositionUpdate(
                        symbol=symbol, action="ADD",
                        reason=f"Pullback buy opportunity (strength={strength:.2f})",
                        confidence=0.65, triggered_signals=[ev], current_state="normal",
                    ))
                if name == "intraday_liquidity" and to == "sell":
                    updates.append(PositionUpdate(
                        symbol=symbol, action="REDUCE",
                        reason=f"Liquidity crisis detected (strength={strength:.2f})",
                        confidence=0.75, triggered_signals=[ev], current_state="warning",
                    ))

            if not updates:
                updates.append(PositionUpdate(
                    symbol=symbol, action="HOLD",
                    reason=f"Minute monitoring: {len(triggered)} state changes, no action needed",
                    confidence=0.5, triggered_signals=triggered, current_state="normal",
                ))

            return updates
