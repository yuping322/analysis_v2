"""OutputFormatter - 输出格式化 for real-time market timing engine."""

from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


class OutputFormatter:
    @staticmethod
    def format_live_header(
        symbol: str,
        name: str = "",
        price: float = 0.0,
        change_pct: float = 0.0,
        open_p: float = 0.0,
        high: float = 0.0,
        low: float = 0.0,
        volume: float = 0.0,
        amount: float = 0.0,
    ) -> str:
        change_sign = "▲" if change_pct >= 0 else "▼"
        price_str = f"{price:.2f}" if price else "--"
        vol_str = f"{volume / 1e4:.0f}万" if volume >= 1e4 else f"{volume:.0f}"
        if volume >= 1e8:
            vol_str = f"{volume / 1e8:.1f}亿"

        lines: list[str] = []
        lines.append(
            f"  {symbol:10s} {name:10s}  {price_str:>8s}  {change_sign} {change_pct:+.2f}%"
        )
        if open_p or high or low:
            lines.append(
                f"  {'':10s} {'':10s}  开 {open_p:.2f}  高 {high:.2f}  低 {low:.2f}  量 {vol_str}"
            )
        return "\n".join(lines)

    @staticmethod
    def _format_signal_line(sig_name: str, sig_info: Any) -> str:
        dir_str = (
            sig_info.get("direction", "") if not isinstance(sig_info, str) else sig_info
        )
        strength = sig_info.get("strength", 0) if not isinstance(sig_info, str) else 0
        dir_emoji = {
            "buy": "\U0001f7e2",
            "bullish": "\U0001f7e2",
            "sell": "\U0001f534",
            "bearish": "\U0001f534",
            "hold": "\U0001f7e1",
            "neutral": "\U0001f7e1",
        }
        emoji = dir_emoji.get(dir_str.lower(), "\u26aa")
        return (
            f"    {emoji} {sig_name:22s} {dir_str.upper():8s}  strength={strength:.2f}"
        )

    @staticmethod
    def format_decision(vote_summary: Any, decision: Any) -> str:
        lines: list[str] = []
        lines.append("=" * 54)
        lines.append(f"  {vote_summary.symbol}")
        lines.append("=" * 54)

        dir_emoji = {
            "bullish": "\U0001f7e2",
            "bearish": "\U0001f534",
            "neutral": "\U0001f7e1",
        }
        emoji = dir_emoji.get(decision.direction, "\u26aa")
        lines.append(f"  {emoji} DIRECTION: {decision.direction.upper()}")
        lines.append(f"  Confidence: {decision.confidence:.2%}")
        lines.append("")

        lines.append(
            f"  Vote: BUY {vote_summary.buy_count} | SELL {vote_summary.sell_count} | HOLD {vote_summary.hold_count}"
        )
        lines.append(
            f"  Weighted: BUY {vote_summary.buy_weighted_score:.2f} | SELL {vote_summary.sell_weighted_score:.2f}"
        )
        lines.append("")

        for reason in decision.reasons:
            lines.append(f"    \u2022 {reason}")
        if decision.warnings:
            for w in decision.warnings:
                lines.append(f"    \u26a0 {w}")

        lines.append("")
        if decision.top_buy:
            lines.append("  Top BUY signals:")
            for s in decision.top_buy:
                lines.append(
                    f"    \U00002705 {s['signal_name']:20s} strength={s.get('strength', 0):.2f}  weighted={s.get('weight', 0):.2f}"
                )
        if decision.top_sell:
            lines.append("  Top SELL signals:")
            for s in decision.top_sell:
                lines.append(
                    f"    \U0001f534 {s['signal_name']:20s} strength={s.get('strength', 0):.2f}  weighted={s.get('weight', 0):.2f}"
                )

        lines.append("")
        return "\n".join(lines)

    @staticmethod
    def format_compact_scan(scan_result: Any) -> str:
        sr = scan_result
        dir_emoji = {
            "bullish": "\U0001f7e2",
            "bearish": "\U0001f534",
            "neutral": "\U0001f7e1",
        }
        emoji = dir_emoji.get(sr.direction, "\u26aa")

        lines: list[str] = []
        lines.append(
            f"  {emoji} {sr.symbol:10s}  {sr.direction.upper():8s}  confidence={sr.confidence:.1%}"
        )

        if sr.daily_decision and sr.daily_summary:
            ds = sr.daily_decision
            vs = sr.daily_summary
            lines.append(
                f"  {'':12s} Daily vote: BUY {vs.buy_count} SELL {vs.sell_count} HOLD {vs.hold_count}  reasons={len(ds.reasons)}"
            )

        if sr.minute_decision and sr.minute_summary:
            ms = sr.minute_decision
            vs = sr.minute_summary
            lines.append(
                f"  {'':12s} Minute vote: BUY {vs.buy_count} SELL {vs.sell_count} HOLD {vs.hold_count}  reasons={len(ms.reasons)}"
            )

        if sr.position_updates:
            for pu in sr.position_updates:
                if pu.action != "HOLD":
                    lines.append(f"  {'':12s} POSITION: [{pu.action}] {pu.reason}")

        return "\n".join(lines)

    @staticmethod
    def format_market_summary(
        decisions: dict[str, Any], vote_summaries: dict[str, Any]
    ) -> str:
        lines: list[str] = []
        bullish = sum(1 for d in decisions.values() if d.direction == "bullish")
        bearish = sum(1 for d in decisions.values() if d.direction == "bearish")
        neutral = sum(1 for d in decisions.values() if d.direction == "neutral")
        total = len(decisions)

        lines.append("")
        lines.append("=" * 54)
        lines.append("  MARKET SCAN SUMMARY")
        lines.append("=" * 54)
        lines.append(f"  Stocks: {total}")
        lines.append(f"  \U0001f7e2 Bullish: {bullish} ({bullish / max(total, 1):.0%})")
        lines.append(f"  \U0001f534 Bearish: {bearish} ({bearish / max(total, 1):.0%})")
        lines.append(f"  \U0001f7e1 Neutral: {neutral} ({neutral / max(total, 1):.0%})")

        if bullish > bearish * 2 and bullish >= total * 0.3:
            lines.append("")
            lines.append("  \U0001f7e2 OVERALL: BULLISH")
        elif bearish > bullish * 2 and bearish >= total * 0.3:
            lines.append("")
            lines.append("  \U0001f534 OVERALL: BEARISH")
        else:
            lines.append("")
            lines.append("  \U0001f7e1 OVERALL: NEUTRAL")

        lines.append("=" * 54)
        return "\n".join(lines)

    @staticmethod
    def to_json(obj: Any) -> str:
        if hasattr(obj, "__dict__"):
            return json.dumps(obj.__dict__, ensure_ascii=False, default=str, indent=2)
        return json.dumps(obj, ensure_ascii=False, default=str, indent=2)
