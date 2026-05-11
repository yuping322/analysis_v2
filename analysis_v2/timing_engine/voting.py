"""VotingAggregator - 投票聚合决策引擎"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from ..core.types import (
    TradingDecision,
    VoteSummary,
    VoteThresholds,
    WindowedVoteSummary,
)
from ..core.utils import invert_direction

logger = logging.getLogger(__name__)


class VotingAggregator:
    def __init__(
        self,
        signal_weights: dict[str, float] | None = None,
        thresholds: VoteThresholds | None = None,
        per_signal_min_strength: dict[str, float] | None = None,
        anti_signals: set[str] | None = None,
    ):
        from .config import SIGNAL_WEIGHTS

        self._weights = signal_weights or SIGNAL_WEIGHTS
        self._thresholds = thresholds or VoteThresholds()
        self._per_signal_min_strength = per_signal_min_strength or {}
        self._anti_signals = anti_signals or set()

    def aggregate(self, results: list[Any]) -> VoteSummary:
        symbol = results[0].symbol if results else "unknown"

        buy_signals = []
        sell_signals = []
        hold_signals = []
        signal_breakdown = {}
        buy_weighted = 0.0
        sell_weighted = 0.0

        for r in results:
            min_strength = self._per_signal_min_strength.get(
                r.signal_name, self._thresholds.strength_threshold
            )
            if r.strength < min_strength:
                hold_signals.append(self._result_to_dict(r))
                signal_breakdown[r.signal_name] = "hold"
                continue

            w = self._get_weight(r.signal_name) * r.strength
            direction = (
                invert_direction(r.direction)
                if r.signal_name in self._anti_signals
                else r.direction
            )

            if direction == "buy":
                buy_signals.append(self._result_to_dict(r, w))
                buy_weighted += w
                signal_breakdown[r.signal_name] = "buy"
            elif direction == "sell":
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

        if (
            summary.buy_count < self._thresholds.min_buy_signals
            and summary.sell_count < self._thresholds.min_sell_signals
        ):
            return TradingDecision(
                direction="neutral",
                confidence=0.0,
                reasons=["Insufficient signals triggered"],
                warnings=[],
            )

        is_bullish = (
            summary.buy_weighted_score
            > summary.sell_weighted_score * self._thresholds.bullish_multiplier
        )
        is_bearish = (
            summary.sell_weighted_score
            > summary.buy_weighted_score * self._thresholds.bearish_multiplier
        )

        count_ratio = summary.buy_count / max(summary.sell_count, 1)
        reverse_count_ratio = summary.sell_count / max(summary.buy_count, 1)

        if is_bullish or (
            count_ratio >= 2.0 and summary.buy_count >= self._thresholds.min_buy_signals
        ):
            direction = "bullish"
            score = summary.buy_weighted_score
            total = summary.buy_weighted_score + summary.sell_weighted_score
            confidence = min(score / max(total, 0.01), 1.0) if total > 0 else 0.5
            reasons.append(
                f"Buy signals dominate: {summary.buy_count} buy vs {summary.sell_count} sell"
            )
            reasons.append(
                f"Weighted buy score {summary.buy_weighted_score:.2f} vs sell {summary.sell_weighted_score:.2f}"
            )
            if summary.buy_count > 0:
                reasons.append(
                    f"Top buy: {summary.buy_signals[0]['signal_name']} (strength={summary.buy_signals[0]['strength']:.2f})"
                )
            if summary.sell_count >= self._thresholds.min_sell_signals:
                warnings.append(
                    f"Bullish but {summary.sell_count} sell signals present"
                )
        elif is_bearish or (
            reverse_count_ratio >= 2.0
            and summary.sell_count >= self._thresholds.min_sell_signals
        ):
            direction = "bearish"
            score = summary.sell_weighted_score
            total = summary.buy_weighted_score + summary.sell_weighted_score
            confidence = min(score / max(total, 0.01), 1.0) if total > 0 else 0.5
            reasons.append(
                f"Sell signals dominate: {summary.sell_count} sell vs {summary.buy_count} buy"
            )
            reasons.append(
                f"Weighted sell score {summary.sell_weighted_score:.2f} vs buy {summary.buy_weighted_score:.2f}"
            )
            if summary.sell_count > 0:
                reasons.append(
                    f"Top sell: {summary.sell_signals[0]['signal_name']} (strength={summary.sell_signals[0]['strength']:.2f})"
                )
            if summary.buy_count >= self._thresholds.min_buy_signals:
                warnings.append(f"Bearish but {summary.buy_count} buy signals present")
        else:
            direction = "neutral"
            total = summary.buy_weighted_score + summary.sell_weighted_score
            confidence = 0.5 - abs(
                summary.buy_weighted_score - summary.sell_weighted_score
            ) / max(total * 2, 0.01)
            confidence = max(0.0, min(confidence, 1.0))
            reasons.append(
                f"Signals mixed: {summary.buy_count} buy vs {summary.sell_count} sell"
            )

        return TradingDecision(
            direction=direction,
            confidence=confidence,
            reasons=reasons,
            warnings=warnings,
            top_buy=sorted(
                summary.buy_signals, key=lambda x: x.get("weight", 0), reverse=True
            )[:5],
            top_sell=sorted(
                summary.sell_signals, key=lambda x: x.get("weight", 0), reverse=True
            )[:5],
        )

    def aggregate_windowed(
        self, results: list[Any], end_date: str
    ) -> WindowedVoteSummary:
        full = self.aggregate(results)

        end = pd.Timestamp(end_date)
        last_day_cutoff = end
        last_week_cutoff = end - pd.Timedelta(days=7)
        last_3m_cutoff = end - pd.Timedelta(days=90)

        def filter_window(
            res_list: list[Any], cutoff: pd.Timestamp, exact: bool = False
        ) -> list[Any]:
            if exact:
                return [r for r in res_list if self._result_date(r) == cutoff]
            return [r for r in res_list if self._result_date(r) >= cutoff]

        def to_signal_dicts(res_list: list[Any]) -> list[dict[str, Any]]:
            return [self._result_to_dict(r) for r in res_list]

        day_results = filter_window(results, last_day_cutoff, exact=True)
        week_results = filter_window(results, last_week_cutoff, exact=False)
        month3_results = filter_window(results, last_3m_cutoff, exact=False)

        symbol = results[0].symbol if results else "unknown"

        def make_summary(res_list: list[Any]) -> VoteSummary:
            buy_signals = []
            sell_signals = []
            hold_signals = []
            buy_weighted = 0.0
            sell_weighted = 0.0
            for r in res_list:
                min_strength = self._per_signal_min_strength.get(
                    r.signal_name, self._thresholds.strength_threshold
                )
                if r.strength < min_strength:
                    hold_signals.append(self._result_to_dict(r))
                    continue
                w = self._get_weight(r.signal_name) * r.strength
                direction = (
                    invert_direction(r.direction)
                    if r.signal_name in self._anti_signals
                    else r.direction
                )
                if direction == "buy":
                    buy_signals.append(self._result_to_dict(r, w))
                    buy_weighted += w
                elif direction == "sell":
                    sell_signals.append(self._result_to_dict(r, w))
                    sell_weighted += w
                else:
                    hold_signals.append(self._result_to_dict(r))
            return VoteSummary(
                symbol=symbol,
                total_signals=len(res_list),
                buy_count=len(buy_signals),
                sell_count=len(sell_signals),
                hold_count=len(hold_signals),
                buy_weighted_score=buy_weighted,
                sell_weighted_score=sell_weighted,
                buy_signals=buy_signals,
                sell_signals=sell_signals,
                hold_signals=hold_signals,
            )

        return WindowedVoteSummary(
            full=full,
            last_3m=make_summary(month3_results),
            last_week=make_summary(week_results),
            last_day=make_summary(day_results),
        )

    def _result_date(self, result: Any) -> pd.Timestamp:
        d = result.date
        if d is None:
            return pd.Timestamp.min
        if isinstance(d, pd.Timestamp):
            return d.normalize()
        return pd.Timestamp(d).normalize()

    def _get_weight(self, signal_name: str) -> float:
        return self._weights.get(signal_name, 1.0)

    def _result_to_dict(self, result, weight: float | None = None) -> dict[str, object]:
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
