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
        allow_count_bypass: bool = True,
        cluster_dedup: bool = False,
    ):
        from .config import SIGNAL_WEIGHTS

        self._weights = signal_weights if signal_weights is not None else SIGNAL_WEIGHTS
        self._thresholds = thresholds or VoteThresholds()
        self._per_signal_min_strength = per_signal_min_strength or {}
        self._anti_signals = anti_signals or set()
        self._allow_count_bypass = allow_count_bypass
        self._cluster_dedup = cluster_dedup

    def aggregate(self, results: list[Any]) -> VoteSummary:
        symbol = results[0].symbol if results else "unknown"

        buy_signals = []
        sell_signals = []
        hold_signals = []
        signal_breakdown = {}
        buy_weighted = 0.0
        sell_weighted = 0.0

        if self._cluster_dedup:
            # 同源信号簇内去重：每个 signal_type 只保留权重*强度最高的 1 票
            best_by_cluster: dict[str, Any] = {}
            for r in results:
                cluster = getattr(r, "signal_type", None) or r.signal_name
                score = self._get_weight(r.signal_name) * getattr(r, "strength", 0.0)
                if score <= 0:
                    continue
                prev = best_by_cluster.get(cluster)
                if prev is None or score > prev[0]:
                    best_by_cluster[cluster] = (score, r)
            effective_results = [pair[1] for pair in best_by_cluster.values()]
        else:
            effective_results = results

        for r in effective_results:
            min_strength = self._per_signal_min_strength.get(
                r.signal_name, self._thresholds.strength_threshold
            )
            if r.strength < min_strength:
                hold_signals.append(self._result_to_dict(r))
                signal_breakdown[r.signal_name] = "hold"
                continue

            w = self._get_weight(r.signal_name) * r.strength
            if w <= 0:
                hold_signals.append(self._result_to_dict(r))
                signal_breakdown[r.signal_name] = "hold"
                continue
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
            self._allow_count_bypass
            and count_ratio >= 2.0
            and summary.buy_count >= self._thresholds.min_buy_signals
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
            self._allow_count_bypass
            and reverse_count_ratio >= 2.0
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


class AdaptiveVotingAggregator(VotingAggregator):
    """Walk-Forward 滚动期望值加权 + 信号簇去重 + 通用波动率门控聚合器。

    核心改进：
    1. 关闭 count_ratio>=2.0 绕过捷径，权重真正生效；
    2. 开启 cluster_dedup=True，防止 10 个同源超卖指标绑架投票；
    3. fit_walk_forward_weights() 仅使用 [t - window - purge, t - purge] 历史窗口，
       以扣费后风险调整期望 E[net_ret]/std * shrinkage(n) 定权，负期望直接置 0。
    """

    def __init__(
        self,
        signal_weights: dict[str, float] | None = None,
        thresholds: VoteThresholds | None = None,
        per_signal_min_strength: dict[str, float] | None = None,
        anti_signals: set[str] | None = None,
        shrinkage_n: int = 15,
    ):
        super().__init__(
            signal_weights=signal_weights if signal_weights is not None else {},
            thresholds=thresholds,
            per_signal_min_strength=per_signal_min_strength,
            anti_signals=anti_signals,
            allow_count_bypass=False,
            cluster_dedup=True,
        )
        self.shrinkage_n = shrinkage_n

    def fit_walk_forward_weights(
        self,
        history_events: pd.DataFrame,
        as_of_date: pd.Timestamp | str,
        window_days: int = 90,
        purge_days: int = 5,
        cost_pct: float = 0.15,
        max_weight: float = 2.0,
    ) -> dict[str, float]:
        """基于严格因果滚动历史窗口计算扣费后风险调整期望权重。

        history_events 需包含列: ['date', 'signal_name', 'dir_ret_5']（单位 %）。
        """
        if history_events.empty:
            self._weights = {}
            return self._weights

        as_of = pd.Timestamp(as_of_date)
        cutoff_end = as_of - pd.Timedelta(days=purge_days)
        cutoff_start = cutoff_end - pd.Timedelta(days=window_days)

        dates = pd.to_datetime(history_events["date"])
        win = history_events[(dates >= cutoff_start) & (dates <= cutoff_end)]
        if win.empty:
            self._weights = {}
            return self._weights

        new_weights: dict[str, float] = {}
        for name, grp in win.groupby("signal_name"):
            net_rets = grp["dir_ret_5"].astype(float).dropna() - cost_pct
            n = len(net_rets)
            if n < 3:
                new_weights[str(name)] = 0.0
                continue
            mean_net = float(net_rets.mean())
            std_net = float(net_rets.std(ddof=1))
            if mean_net <= 0 or std_net <= 1e-6:
                new_weights[str(name)] = 0.0
                continue
            shrink = n / (n + self.shrinkage_n)
            score = (mean_net / std_net) * shrink
            new_weights[str(name)] = float(min(score * 3.0, max_weight))

        self._weights = new_weights
        return new_weights
