"""VotingAggregator - 投票聚合决策引擎"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import logging
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class VoteSummary:
    symbol: str
    total_signals: int
    buy_count: int
    sell_count: int
    hold_count: int
    buy_weighted_score: float
    sell_weighted_score: float
    buy_signals: List[Dict[str, Any]] = field(default_factory=list)
    sell_signals: List[Dict[str, Any]] = field(default_factory=list)
    hold_signals: List[Dict[str, Any]] = field(default_factory=list)
    signal_breakdown: Dict[str, str] = field(default_factory=dict)


@dataclass
class TradingDecision:
    direction: str
    confidence: float
    reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    top_buy: List[Dict[str, Any]] = field(default_factory=list)
    top_sell: List[Dict[str, Any]] = field(default_factory=list)


class VotingAggregator:

    def __init__(self, signal_weights: Optional[Dict[str, float]] = None,
                 thresholds: Optional[Any] = None):
        from .config import SIGNAL_WEIGHTS, VoteThresholds
        self._weights = signal_weights or SIGNAL_WEIGHTS
        self._thresholds = thresholds or VoteThresholds()

    def aggregate(self, results: List[Any]) -> VoteSummary:
        symbol = results[0].symbol if results else "unknown"

        buy_signals = []
        sell_signals = []
        hold_signals = []
        signal_breakdown = {}
        buy_weighted = 0.0
        sell_weighted = 0.0

        for r in results:
            if r.strength < self._thresholds.strength_threshold:
                hold_signals.append(self._result_to_dict(r))
                signal_breakdown[r.signal_name] = "hold"
                continue

            w = self._get_weight(r.signal_name) * r.strength

            if r.direction == "buy":
                buy_signals.append(self._result_to_dict(r, w))
                buy_weighted += w
                signal_breakdown[r.signal_name] = "buy"
            elif r.direction == "sell":
                sell_signals.append(self._result_to_dict(r, w))
                sell_weighted += w
                signal_breakdown[r.signal_name] = "sell"
            else:
                hold_signals.append(self._result_to_dict(r))
                signal_breakdown[r.signal_name] = "hold"

        return VoteSummary(
            symbol=symbol,
            total_signals=len(results),
            buy_count=len(buy_signals),
            sell_count=len(sell_signals),
            hold_count=len(hold_signals),
            buy_weighted_score=buy_weighted,
            sell_weighted_score=sell_weighted,
            buy_signals=buy_signals,
            sell_signals=sell_signals,
            hold_signals=hold_signals,
            signal_breakdown=signal_breakdown,
        )

    def decide(self, summary: VoteSummary) -> TradingDecision:
        reasons = []
        warnings = []

        if summary.buy_count < self._thresholds.min_buy_signals and summary.sell_count < self._thresholds.min_sell_signals:
            return TradingDecision(
                direction="neutral",
                confidence=0.0,
                reasons=["Insufficient signals triggered"],
                warnings=[],
            )

        is_bullish = summary.buy_weighted_score > summary.sell_weighted_score * self._thresholds.bullish_multiplier
        is_bearish = summary.sell_weighted_score > summary.buy_weighted_score * self._thresholds.bearish_multiplier

        count_ratio = summary.buy_count / max(summary.sell_count, 1)
        reverse_count_ratio = summary.sell_count / max(summary.buy_count, 1)

        if is_bullish or (count_ratio >= 2.0 and summary.buy_count >= self._thresholds.min_buy_signals):
            direction = "bullish"
            score = summary.buy_weighted_score
            total = summary.buy_weighted_score + summary.sell_weighted_score
            confidence = min(score / max(total, 0.01), 1.0) if total > 0 else 0.5
            reasons.append(f"Buy signals dominate: {summary.buy_count} buy vs {summary.sell_count} sell")
            reasons.append(f"Weighted buy score {summary.buy_weighted_score:.2f} vs sell {summary.sell_weighted_score:.2f}")
            if summary.buy_count > 0:
                reasons.append(f"Top buy: {summary.buy_signals[0]['signal_name']} (strength={summary.buy_signals[0]['strength']:.2f})")
            if summary.sell_count >= self._thresholds.min_sell_signals:
                warnings.append(f"Bullish but {summary.sell_count} sell signals present")
        elif is_bearish or (reverse_count_ratio >= 2.0 and summary.sell_count >= self._thresholds.min_sell_signals):
            direction = "bearish"
            score = summary.sell_weighted_score
            total = summary.buy_weighted_score + summary.sell_weighted_score
            confidence = min(score / max(total, 0.01), 1.0) if total > 0 else 0.5
            reasons.append(f"Sell signals dominate: {summary.sell_count} sell vs {summary.buy_count} buy")
            reasons.append(f"Weighted sell score {summary.sell_weighted_score:.2f} vs buy {summary.buy_weighted_score:.2f}")
            if summary.sell_count > 0:
                reasons.append(f"Top sell: {summary.sell_signals[0]['signal_name']} (strength={summary.sell_signals[0]['strength']:.2f})")
            if summary.buy_count >= self._thresholds.min_buy_signals:
                warnings.append(f"Bearish but {summary.buy_count} buy signals present")
        else:
            direction = "neutral"
            total = summary.buy_weighted_score + summary.sell_weighted_score
            confidence = 0.5 - abs(summary.buy_weighted_score - summary.sell_weighted_score) / max(total * 2, 0.01)
            confidence = max(0.0, min(confidence, 1.0))
            reasons.append(f"Signals mixed: {summary.buy_count} buy vs {summary.sell_count} sell")

        return TradingDecision(
            direction=direction,
            confidence=confidence,
            reasons=reasons,
            warnings=warnings,
            top_buy=sorted(summary.buy_signals, key=lambda x: x.get("weight", 0), reverse=True)[:5],
            top_sell=sorted(summary.sell_signals, key=lambda x: x.get("weight", 0), reverse=True)[:5],
        )

    def _get_weight(self, signal_name: str) -> float:
        return self._weights.get(signal_name, 1.0)

    def _result_to_dict(self, result, weight: Optional[float] = None) -> Dict[str, Any]:
        d = {
            "signal_name": result.signal_name,
            "signal_type": result.signal_type,
            "direction": result.direction,
            "strength": result.strength,
            "date": str(result.date) if result.date else "",
        }
        if weight is not None:
            d["weight"] = weight
        return d
