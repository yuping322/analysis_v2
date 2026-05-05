"""OutputFormatter - 输出格式化 for real-time market timing engine."""

from typing import Dict, List, Optional, Any
import json
import logging

logger = logging.getLogger(__name__)


class OutputFormatter:

    @staticmethod
    def format_decision(vote_summary: Any, decision: Any) -> str:
        lines: List[str] = []
        lines.append("=" * 54)
        lines.append(f"  {vote_summary.symbol}")
        lines.append("=" * 54)

        dir_emoji = {"bullish": "\U0001F7E2", "bearish": "\U0001F534", "neutral": "\U0001F7E1"}
        emoji = dir_emoji.get(decision.direction, "\u26AA")
        lines.append(f"  {emoji} DIRECTION: {decision.direction.upper()}")
        lines.append(f"  Confidence: {decision.confidence:.2%}")
        lines.append("")

        lines.append(f"  Vote: BUY {vote_summary.buy_count} | SELL {vote_summary.sell_count} | HOLD {vote_summary.hold_count}")
        lines.append(f"  Weighted: BUY {vote_summary.buy_weighted_score:.2f} | SELL {vote_summary.sell_weighted_score:.2f}")
        lines.append("")

        for reason in decision.reasons:
            lines.append(f"    \u2022 {reason}")
        if decision.warnings:
            for w in decision.warnings:
                lines.append(f"    \u26A0 {w}")

        lines.append("")
        if decision.top_buy:
            lines.append(f"  Top BUY signals:")
            for s in decision.top_buy:
                lines.append(f"    \U00002705 {s['signal_name']:20s} strength={s.get('strength',0):.2f}  weighted={s.get('weight',0):.2f}")
        if decision.top_sell:
            lines.append(f"  Top SELL signals:")
            for s in decision.top_sell:
                lines.append(f"    \U0001F534 {s['signal_name']:20s} strength={s.get('strength',0):.2f}  weighted={s.get('weight',0):.2f}")

        lines.append("-" * 54)
        return "\n".join(lines)

    @staticmethod
    def format_resonance(resonance_result: Any) -> str:
        lines: List[str] = []
        dir_emoji = {"buy": "\U0001F7E2", "sell": "\U0001F534"}
        emoji = dir_emoji.get(resonance_result.direction, "\u26AA")

        lines.append(f"  \U0001F50A RESONANCE: {resonance_result.pair_name}")
        lines.append(f"    {emoji} {resonance_result.direction.upper()} (confidence: {resonance_result.confidence:.2%})")
        lines.append(f"    {resonance_result.description}")

        da = resonance_result.detail_a
        db = resonance_result.detail_b
        if da:
            lines.append(f"    Signal A: {da.get('signal_type','')} direction={da.get('direction','')} strength={da.get('strength',0):.2f}")
        if db:
            lines.append(f"    Signal B: {db.get('signal_type','')} direction={db.get('direction','')} strength={db.get('strength',0):.2f}")

        return "\n".join(lines)

    @staticmethod
    def format_position_update(update: Any) -> str:
        action_emoji = {
            "HOLD": "\u23F8",
            "REDUCE": "\U0001F53C",
            "EXIT": "\U0001F6D1",
            "ADD": "\U0001F7E2",
            "ALERT": "\u26A0",
        }
        emoji = action_emoji.get(update.action, "\u2753")

        lines: List[str] = []
        lines.append(f"  {emoji} [{update.action}] {update.symbol}")
        lines.append(f"    {update.reason}")
        lines.append(f"    Confidence: {update.confidence:.2%} | State: {update.current_state}")

        if update.triggered_signals:
            for ev in update.triggered_signals:
                lines.append(f"    \u2022 {ev.get('signal_name','')}: {ev.get('from','')} \u2192 {ev.get('to','')}")

        return "\n".join(lines)

    @staticmethod
    def format_market_summary(decisions: Dict[str, Any], vote_summaries: Dict[str, Any]) -> str:
        lines: List[str] = []
        bullish = sum(1 for d in decisions.values() if d.direction == "bullish")
        bearish = sum(1 for d in decisions.values() if d.direction == "bearish")
        neutral = sum(1 for d in decisions.values() if d.direction == "neutral")
        total = len(decisions)

        lines.append("")
        lines.append("=" * 54)
        lines.append("  MARKET SCAN SUMMARY")
        lines.append("=" * 54)
        lines.append(f"  Stocks: {total}")
        lines.append(f"  \U0001F7E2 Bullish: {bullish} ({bullish/max(total,1):.0%})")
        lines.append(f"  \U0001F534 Bearish: {bearish} ({bearish/max(total,1):.0%})")
        lines.append(f"  \U0001F7E1 Neutral: {neutral} ({neutral/max(total,1):.0%})")

        if bullish > bearish * 2 and bullish >= total * 0.3:
            lines.append("")
            lines.append("  \U0001F7E2 OVERALL: BULLISH (broad market bullish consensus)")
        elif bearish > bullish * 2 and bearish >= total * 0.3:
            lines.append("")
            lines.append("  \U0001F534 OVERALL: BEARISH (broad market bearish consensus)")
        else:
            lines.append("")
            lines.append("  \U0001F7E1 OVERALL: NEUTRAL (mixed signals)")

        lines.append("=" * 54)
        return "\n".join(lines)

    @staticmethod
    def to_json(obj: Any) -> str:
        if hasattr(obj, "__dict__"):
            return json.dumps(obj.__dict__, ensure_ascii=False, default=str, indent=2)
        return json.dumps(obj, ensure_ascii=False, default=str, indent=2)
