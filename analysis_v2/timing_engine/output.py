"""OutputBus — 输出总线，解耦引擎与输出方式。

通过订阅/发射模式，引擎计算结果可同时输出到终端、JSON、SQLite 等。
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .engine import ScanResult
from .formatter import OutputFormatter

logger = logging.getLogger(__name__)


@dataclass
class OutputEvent:
    """输出事件，携带引擎计算的一条完整结果。"""

    type: str  # "scan" | "position" | "resonance" | "summary"
    symbol: str
    timestamp: str
    scan_result: ScanResult | None = None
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
        self._handlers: list[OutputHandler] = []
        self._lock = threading.Lock()

    def subscribe(self, handler: OutputHandler) -> None:
        with self._lock:
            self._handlers.append(handler)

    def unsubscribe(self, handler: OutputHandler) -> None:
        with self._lock:
            self._handlers.remove(handler)

    def emit(self, event: OutputEvent) -> None:
        with self._lock:
            handlers = list(self._handlers)
        for handler in handlers:
            try:
                handler(event)
            except Exception as e:
                logger.warning("Output handler %s failed: %s", handler, e)


# ── 内置 Handler ────────────────────────────────────────


class PrintHandler:
    """终端输出 - 显示扫描结果、决策和实时行情。"""

    def __call__(self, event: OutputEvent) -> None:
        if event.type == "scan" and event.scan_result is not None:
            self._print_scan(event)

        elif event.type == "summary" and event.extra:
            decisions = event.extra.get("decisions", {})

            lines = [""]
            lines.append("=" * 54)
            lines.append("  MARKET SCAN SUMMARY")
            lines.append("=" * 54)

            for sym, dec in decisions.items():
                emoji = {
                    "bullish": "\U0001f7e2",
                    "bearish": "\U0001f534",
                    "neutral": "\U0001f7e1",
                }.get(dec.direction, "\u26aa")
                lines.append(
                    f"  {emoji} {sym:10s}  {dec.direction.upper():8s}  confidence={dec.confidence:.1%}"
                )

            bullish = sum(1 for d in decisions.values() if d.direction == "bullish")
            bearish = sum(1 for d in decisions.values() if d.direction == "bearish")
            neutral = sum(1 for d in decisions.values() if d.direction == "neutral")
            total = len(decisions)

            lines.append("")
            lines.append(
                f"  Total: {total}  \U0001f7e2 {bullish} ({bullish / max(total, 1):.0%})  "
                f"\U0001f534 {bearish} ({bearish / max(total, 1):.0%})  "
                f"\U0001f7e1 {neutral} ({neutral / max(total, 1):.0%})"
            )

            if bullish > bearish * 2 and bullish >= max(total, 1) * 0.3:
                lines.append("")
                lines.append("  \U0001f7e2 OVERALL: BULLISH")
            elif bearish > bullish * 2 and bearish >= max(total, 1) * 0.3:
                lines.append("")
                lines.append("  \U0001f534 OVERALL: BEARISH")
            else:
                lines.append("")
                lines.append("  \U0001f7e1 OVERALL: NEUTRAL")

            lines.append("=" * 54)
            print("\n".join(lines))

        elif event.type == "resonance" and event.extra:
            for r in event.extra:
                print(OutputFormatter.format_resonance(r))

    def _print_scan(self, event: OutputEvent) -> None:
        sr = event.scan_result
        ts = event.timestamp

        dir_emoji = {
            "bullish": "\U0001f7e2",
            "bearish": "\U0001f534",
            "neutral": "\U0001f7e1",
        }
        overall_emoji = dir_emoji.get(sr.direction, "\u26aa")

        print()
        print("=" * 54)
        print(f"  {ts}")
        print(
            f"  {overall_emoji} {sr.symbol:10s}  {sr.direction.upper():8s}  confidence={sr.confidence:.1%}"
        )

        if sr.daily_decision and sr.daily_summary:
            ds = sr.daily_decision
            vs = sr.daily_summary
            d_emoji = dir_emoji.get(ds.direction, "\u26aa")
            print(
                f"  \U0001f4c5 Daily  {d_emoji} {ds.direction.upper():8s}  confidence={ds.confidence:.1%}  "
                f"vote: BUY {vs.buy_count} SELL {vs.sell_count} HOLD {vs.hold_count}"
            )
            if ds.top_buy:
                for s in ds.top_buy[:3]:
                    print(
                        f"    \U0001f7e2 BUY  {s['signal_name']:22s}  strength={s.get('strength', 0):.2f}"
                    )
            if ds.top_sell:
                for s in ds.top_sell[:3]:
                    print(
                        f"    \U0001f534 SELL {s['signal_name']:22s}  strength={s.get('strength', 0):.2f}"
                    )
            for r in ds.reasons:
                print(f"    \u2022 {r}")

            if sr.daily_windowed_summary:
                ws = sr.daily_windowed_summary
                print("  \U0001f4c5 Windowed Signals:")
                print(
                    f"    FULL:     BUY {ws.full.buy_count:3d}  SELL {ws.full.sell_count:3d}  HOLD {ws.full.hold_count:3d}  score={ws.full.buy_weighted_score:.1f}/{ws.full.sell_weighted_score:.1f}"
                )
                print(
                    f"    3 MONTH:  BUY {ws.last_3m.buy_count:3d}  SELL {ws.last_3m.sell_count:3d}  HOLD {ws.last_3m.hold_count:3d}  score={ws.last_3m.buy_weighted_score:.1f}/{ws.last_3m.sell_weighted_score:.1f}"
                )
                print(
                    f"    1 WEEK:   BUY {ws.last_week.buy_count:3d}  SELL {ws.last_week.sell_count:3d}  HOLD {ws.last_week.hold_count:3d}  score={ws.last_week.buy_weighted_score:.1f}/{ws.last_week.sell_weighted_score:.1f}"
                )
                print(
                    f"    TODAY:    BUY {ws.last_day.buy_count:3d}  SELL {ws.last_day.sell_count:3d}  HOLD {ws.last_day.hold_count:3d}  score={ws.last_day.buy_weighted_score:.1f}/{ws.last_day.sell_weighted_score:.1f}"
                )

        if sr.minute_decision and sr.minute_summary:
            ms = sr.minute_decision
            vs = sr.minute_summary
            m_emoji = dir_emoji.get(ms.direction, "\u26aa")
            print(
                f"  \U0001f504 Minute {m_emoji} {ms.direction.upper():8s}  confidence={ms.confidence:.1%}  "
                f"vote: BUY {vs.buy_count} SELL {vs.sell_count} HOLD {vs.hold_count}"
            )

        for update in sr.position_updates:
            if update.action != "HOLD":
                print(
                    f"  \U0001f4c3 POSITION: [{update.action}] {update.symbol}  {update.reason}"
                )

        print("-" * 54)


class SQLiteHandler:
    """SQLite 持久化输出，将事件写入本地数据库。

    Usage:
        bus = OutputBus()
        bus.subscribe(SQLiteHandler("timing.db"))
    """

    def __init__(self, db_path: str = "timing_engine.db"):
        import sqlite3

        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS scan_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                type TEXT, symbol TEXT, timestamp TEXT,
                direction TEXT, confidence REAL,
                minute_direction TEXT, minute_confidence REAL,
                daily_direction TEXT, daily_confidence REAL,
                created_at TEXT DEFAULT (datetime('now'))
            )
        """)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS position_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT, action TEXT, reason TEXT,
                confidence REAL, current_state TEXT,
                created_at TEXT DEFAULT (datetime('now'))
            )
        """)
        self._conn.commit()

    def __call__(self, event: OutputEvent) -> None:
        with self._lock:
            try:
                if event.type == "scan" and event.scan_result is not None:
                    sr = event.scan_result
                    self._conn.execute(
                        "INSERT INTO scan_events (type, symbol, timestamp, direction, confidence, "
                        "minute_direction, minute_confidence, daily_direction, daily_confidence) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            event.type,
                            event.symbol,
                            event.timestamp,
                            sr.direction,
                            sr.confidence,
                            sr.minute_decision.direction
                            if sr.minute_decision
                            else None,
                            sr.minute_decision.confidence
                            if sr.minute_decision
                            else None,
                            sr.daily_decision.direction if sr.daily_decision else None,
                            sr.daily_decision.confidence if sr.daily_decision else None,
                        ),
                    )
                    for update in sr.position_updates:
                        self._conn.execute(
                            "INSERT INTO position_events (symbol, action, reason, confidence, current_state) "
                            "VALUES (?, ?, ?, ?, ?)",
                            (
                                update.symbol,
                                update.action,
                                update.reason,
                                update.confidence,
                                update.current_state,
                            ),
                        )
                    self._conn.commit()
            except Exception as e:
                logger.warning("SQLiteHandler error: %s", e)

    def close(self) -> None:
        self._conn.close()


class LedgerHandler:
    """把 scan 事件中的逐信号明细写入 SignalLedger（与 SQLiteHandler 并存）。

    用于 paper trading：每次触发的信号（非 hold/neutral，或带 action 的规则触发）
    都记入账本，供 attribution ledger-backfill / ledger-report 事后归因。

    Usage:
        bus.subscribe(LedgerHandler())
    """

    def __init__(self, ledger=None):
        from analysis_v2.attribution.signal_ledger import SignalLedger

        self._lock = threading.Lock()
        self._ledger = ledger or SignalLedger()

    def __call__(self, event: OutputEvent) -> None:
        if event.type != "scan" or event.scan_result is None:
            return
        sr = event.scan_result
        with self._lock:
            try:
                for sig in [*sr.minute_signals, *sr.daily_signals]:
                    if sig.direction not in ("buy", "sell") and not (
                        sig.metadata or {}
                    ).get("action"):
                        continue
                    self._ledger.record(
                        ts=event.timestamp,
                        symbol=sig.symbol,
                        signal_name=sig.signal_name,
                        direction=sig.direction,
                        strength=sig.strength,
                        source="timing_scan",
                        is_llm=sig.signal_name.startswith("llm_"),
                        llm_fallback=bool((sig.metadata or {}).get("is_fallback")),
                        metadata=sig.metadata,
                    )
            except Exception as e:
                logger.warning("LedgerHandler error: %s", e)

    def close(self) -> None:
        self._ledger.close()


class JSONHandler:
    """JSON 行输出，每事件一行。"""

    def __call__(self, event: OutputEvent) -> None:
        data = {
            "type": event.type,
            "symbol": event.symbol,
            "timestamp": event.timestamp,
        }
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
