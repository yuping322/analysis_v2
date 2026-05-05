"""OutputBus — 输出总线，解耦引擎与输出方式。

通过订阅/发射模式，引擎计算结果可同时输出到终端、JSON、WebSocket 等。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

from .engine import ScanResult
from .formatter import OutputFormatter
from .voting import TradingDecision, VoteSummary

logger = logging.getLogger(__name__)


@dataclass
class OutputEvent:
    """输出事件，携带引擎计算的一条完整结果。"""
    type: str                        # "scan" | "position" | "resonance" | "summary"
    symbol: str
    timestamp: str
    scan_result: Optional[ScanResult] = None
    extra: Any = None


OutputHandler = Callable[[OutputEvent], None]


class OutputBus:
    """观察者模式总线：OutputBus.emit() → 所有 handler 收到通知。

    用法:
        bus = OutputBus()
        bus.subscribe(PrintHandler())
        bus.emit(OutputEvent(type="scan", ...))
    """

    def __init__(self):
        self._handlers: List[OutputHandler] = []

    def subscribe(self, handler: OutputHandler) -> None:
        self._handlers.append(handler)

    def unsubscribe(self, handler: OutputHandler) -> None:
        self._handlers.remove(handler)

    def emit(self, event: OutputEvent) -> None:
        for handler in self._handlers:
            try:
                handler(event)
            except Exception as e:
                logger.warning("Output handler %s failed: %s", handler, e)


# ── 内置 Handler ────────────────────────────────────────

class PrintHandler:
    """终端彩色输出（复用 OutputFormatter）。"""

    def __call__(self, event: OutputEvent) -> None:
        if event.type == "scan" and event.scan_result is not None:
            sr = event.scan_result
            if sr.minute_decision and sr.minute_decision.direction != "neutral":
                print(
                    f"[MINUTE {event.timestamp}] "
                    f"{OutputFormatter.format_decision(
                        sr.minute_summary or VoteSummary(symbol=sr.symbol, total_signals=0, buy_count=0, sell_count=0, hold_count=0, buy_weighted_score=0, sell_weighted_score=0),
                        sr.minute_decision,
                    )}"
                )
            if sr.daily_decision and sr.daily_decision.direction != "neutral":
                print(
                    f"[DAILY {event.timestamp}] "
                    f"{OutputFormatter.format_decision(
                        sr.daily_summary or VoteSummary(symbol=sr.symbol, total_signals=0, buy_count=0, sell_count=0, hold_count=0, buy_weighted_score=0, sell_weighted_score=0),
                        sr.daily_decision,
                    )}"
                )
            for update in sr.position_updates:
                if update.action != "HOLD":
                    print(
                        f"[POSITION] {OutputFormatter.format_position_update(update)}"
                    )

        elif event.type == "summary" and event.extra:
            print(OutputFormatter.format_market_summary(
                event.extra.get("decisions", {}),
                event.extra.get("summaries", {}),
            ))

        elif event.type == "resonance" and event.extra:
            for r in event.extra:
                print(OutputFormatter.format_resonance(r))


class JSONHandler:
    """JSON 行输出，每事件一行。"""

    def __call__(self, event: OutputEvent) -> None:
        data = {"type": event.type, "symbol": event.symbol, "timestamp": event.timestamp}
        if event.scan_result is not None:
            sr = event.scan_result
            data["direction"] = sr.direction
            data["confidence"] = sr.confidence
            if sr.minute_decision:
                data["minute_direction"] = sr.minute_decision.direction
                data["minute_confidence"] = sr.minute_decision.confidence
            if sr.daily_decision:
                data["daily_direction"] = sr.daily_decision.direction
                data["daily_confidence"] = sr.daily_decision.confidence
            if sr.position_updates:
                data["position_updates"] = [
                    {"symbol": u.symbol, "action": u.action, "reason": u.reason}
                    for u in sr.position_updates
                ]
        print(json.dumps(data, ensure_ascii=False))
