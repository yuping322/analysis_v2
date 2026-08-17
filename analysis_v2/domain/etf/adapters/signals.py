"""ETF Gate, ranking and selection implementations."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..base import BaseGate, BaseMarketDataProvider, BaseRanker, BaseSelector
from ..types import (
    DecisionContext,
    FeatureBundle,
    GateDecision,
    GateSpec,
    GateState,
    MarketDataBundle,
    MarketDataRequest,
    PortfolioState,
    RankingResult,
    UniverseSnapshot,
)


class AlwaysOnGate(BaseGate):
    """Explicit no-op gate for strategies without market timing."""

    def __init__(self, name: str = "always_on") -> None:
        self.spec = GateSpec(name=name, mode="state", scope="global")

    def evaluate(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
        features: FeatureBundle,
        state: PortfolioState,
    ) -> GateDecision:
        return GateDecision(
            state=GateState.RISK_ON,
            exposure_scale=1.0,
            eligible_mask=pd.Series(True, index=universe.eligible_symbols),
            effective_at=context.as_of,
            reason_codes=("always_on",),
        )


class CorrectedRSRSGate(BaseGate):
    """Point-in-time RSRS state gate using rolling slope z-score × R²."""

    def __init__(
        self,
        reference: str,
        *,
        n: int = 18,
        m: int = 600,
        buy_threshold: float = 0.7,
        sell_threshold: float = -0.7,
        neutral_policy: str = "hold",
    ) -> None:
        if n < 5 or m < n:
            msg = "RSRS requires n >= 5 and m >= n"
            raise ValueError(msg)
        self.reference = reference
        self.n = int(n)
        self.m = int(m)
        self.buy_threshold = float(buy_threshold)
        self.sell_threshold = float(sell_threshold)
        if self.buy_threshold <= self.sell_threshold:
            msg = "buy_threshold must be greater than sell_threshold"
            raise ValueError(msg)
        self.spec = GateSpec(
            name="rsrs_corrected",
            params={"n": n, "m": m, "r2_adjust": True},
            scope="global",
            mode="state",
            reference=reference,
            on_threshold=buy_threshold,
            off_threshold=sell_threshold,
            neutral_policy=neutral_policy,  # type: ignore[arg-type]
            missing_policy="neutral",
        )

    def required_symbols(self) -> set[str]:
        return {self.reference}

    def required_fields(self) -> set[str]:
        return {"high", "low", "close"}

    def required_history(self) -> int:
        return self.n + self.m + 1

    def evaluate(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
        features: FeatureBundle,
        state: PortfolioState,
    ) -> GateDecision:
        high = data.panels.get("high", pd.DataFrame())
        low = data.panels.get("low", pd.DataFrame())
        score, detail = _rsrs_score(high, low, self.reference, self.n, self.m)
        previous = state.last_gate_states.get(self.spec.name)
        if score is None:
            current = _neutral_state(previous, self.spec.neutral_policy)
            scale = _scale_for_state(current)
            return GateDecision(
                state=current,
                exposure_scale=scale,
                eligible_mask=None,
                effective_at=context.as_of,
                reason_codes=("insufficient_rsrs_history",),
                diagnostics=detail,
            )
        if score >= self.buy_threshold:
            current = GateState.RISK_ON
        elif score <= self.sell_threshold:
            current = GateState.RISK_OFF
        else:
            current = _neutral_state(previous, self.spec.neutral_policy)
        return GateDecision(
            state=current,
            exposure_scale=_scale_for_state(current),
            eligible_mask=None,
            effective_at=context.as_of,
            reason_codes=(f"rsrs_score={score:.6f}",),
            values={"rsrs_score": score},
            diagnostics=detail,
        )


class WeightedFeatureRanker(BaseRanker):
    """Weighted cross-sectional score over normalized feature panels."""

    def __init__(
        self,
        weights: dict[str, float],
        *,
        group_by: str = "all",
    ) -> None:
        if not weights:
            msg = "ranker weights cannot be empty"
            raise ValueError(msg)
        if not all(np.isfinite(float(weight)) for weight in weights.values()):
            msg = "ranker weights must be finite"
            raise ValueError(msg)
        self.weights = dict(weights)
        self.group_by = group_by

    def rank(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        features: FeatureBundle,
        gates: Sequence[GateDecision],
    ) -> RankingResult:
        symbols = pd.Index(universe.eligible_symbols)
        score = pd.Series(0.0, index=symbols, dtype=float)
        valid = pd.Series(True, index=symbols)
        contributions: dict[str, pd.Series] = {}
        for name, weight in self.weights.items():
            panel = features.values.get(name)
            if panel is None or panel.empty:
                valid[:] = False
                continue
            values = panel.iloc[-1].reindex(symbols)
            contribution = values.astype(float) * float(weight)
            contributions[name] = contribution
            score = score.add(contribution.fillna(0.0), fill_value=0.0)
            valid &= contribution.notna()
        gate_scale = 1.0
        gate_mask = pd.Series(True, index=symbols)
        for gate in gates:
            gate_scale = min(gate_scale, gate.exposure_scale)
            if gate.eligible_mask is not None:
                gate_mask = gate_mask & gate.eligible_mask.reindex(symbols).fillna(
                    False
                )
            if gate.state == GateState.RISK_OFF:
                gate_mask[:] = False
        score = score.where(valid & gate_mask, np.nan)
        frame = pd.DataFrame(contributions).reindex(symbols)
        ranks = score.rank(ascending=False, method="first")
        return RankingResult(
            scores=score,
            ranks=ranks,
            component_contributions=frame,
            eligible_mask=score.notna(),
            diagnostics={"gate_exposure_scale": gate_scale, "group_by": self.group_by},
        )


class TopKSelector(BaseSelector):
    """Select top scores with sleeve/category/exposure caps."""

    def __init__(
        self,
        top_k: int,
        *,
        max_per_sleeve: int | None = None,
        max_per_category: int | None = None,
        max_per_exposure: int = 1,
    ) -> None:
        if top_k < 1:
            msg = "top_k must be >= 1"
            raise ValueError(msg)
        if max_per_sleeve is not None and max_per_sleeve < 1:
            msg = "max_per_sleeve must be >= 1"
            raise ValueError(msg)
        if max_per_category is not None and max_per_category < 1:
            msg = "max_per_category must be >= 1"
            raise ValueError(msg)
        if max_per_exposure < 1:
            msg = "max_per_exposure must be >= 1"
            raise ValueError(msg)
        self.top_k = top_k
        self.max_per_sleeve = max_per_sleeve
        self.max_per_category = max_per_category
        self.max_per_exposure = max_per_exposure

    def select(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        ranking: RankingResult,
    ) -> tuple[str, ...]:
        records = {record.symbol: record for record in universe.instruments}
        selected: list[str] = []
        sleeve_count: dict[str, int] = {}
        category_count: dict[str, int] = {}
        exposure_count: dict[str, int] = {}
        for symbol in ranking.scores.dropna().sort_values(ascending=False).index:
            record = records.get(str(symbol))
            if record is None:
                continue
            if (
                self.max_per_sleeve is not None
                and sleeve_count.get(record.sleeve, 0) >= self.max_per_sleeve
            ):
                continue
            if (
                self.max_per_category is not None
                and category_count.get(record.category, 0) >= self.max_per_category
            ):
                continue
            if exposure_count.get(record.exposure_key, 0) >= self.max_per_exposure:
                continue
            selected.append(record.symbol)
            sleeve_count[record.sleeve] = sleeve_count.get(record.sleeve, 0) + 1
            category_count[record.category] = category_count.get(record.category, 0) + 1
            exposure_count[record.exposure_key] = (
                exposure_count.get(record.exposure_key, 0) + 1
            )
            if len(selected) >= self.top_k:
                break
        return tuple(selected)


class LowCorrelationSelector(BaseSelector):
    """Greedy score-first selector with an ETF return-correlation ceiling."""

    def __init__(
        self,
        *,
        market_data_provider: BaseMarketDataProvider,
        top_k: int,
        lookback: int = 120,
        correlation_cap: float = 0.85,
    ) -> None:
        self.market_data_provider = market_data_provider
        self.top_k = int(top_k)
        self.lookback = int(lookback)
        self.correlation_cap = float(correlation_cap)
        if self.top_k < 1 or self.lookback < 2:
            msg = "top_k must be >= 1 and lookback must be >= 2"
            raise ValueError(msg)
        if not 0.0 <= self.correlation_cap <= 1.0:
            msg = "correlation_cap must be in [0, 1]"
            raise ValueError(msg)

    def select(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        ranking: RankingResult,
    ) -> tuple[str, ...]:
        candidates = ranking.scores.dropna().sort_values(ascending=False)
        if candidates.empty:
            return ()
        start = pd.Timestamp(context.as_of) - pd.tseries.offsets.BDay(self.lookback)
        request = MarketDataRequest(
            symbols=tuple(candidates.index.astype(str)),
            fields=("close",),
            start=start,
            end=pd.Timestamp(context.as_of),
            frequency=context.frequency,
        )
        data = self.market_data_provider.load(context, request)
        close = data.panels.get("close", pd.DataFrame()).reindex(
            columns=candidates.index
        )
        returns = close.pct_change().dropna(how="all")
        corr = returns.corr().abs() if not returns.empty else pd.DataFrame()
        selected: list[str] = []
        for symbol in candidates.index:
            if len(selected) >= self.top_k:
                break
            if not selected or corr.empty:
                selected.append(str(symbol))
                continue
            pairwise = corr.reindex(index=[symbol], columns=selected).iloc[0]
            if pairwise.max(skipna=True) <= self.correlation_cap:
                selected.append(str(symbol))
        return tuple(selected)


def _rsrs_score(
    high: pd.DataFrame,
    low: pd.DataFrame,
    reference: str,
    n: int,
    m: int,
) -> tuple[float | None, dict[str, float | int]]:
    if reference not in high.columns or reference not in low.columns:
        return None, {"history": 0}
    h = high[reference].dropna()
    low_series = low[reference].dropna()
    joined = pd.concat([h.rename("high"), low_series.rename("low")], axis=1).dropna()
    if len(joined) < n + m:
        return None, {"history": len(joined)}
    slopes: list[float] = []
    r2_latest = 0.0
    for end in range(n, len(joined) + 1):
        window = joined.iloc[end - n : end]
        slope, r2 = _ols_slope_r2(window["low"].to_numpy(), window["high"].to_numpy())
        slopes.append(slope)
        if end == len(joined):
            r2_latest = r2
    history = np.asarray(slopes[-m:], dtype=float)
    std = float(history.std())
    if std <= 1e-12:
        return 0.0, {"history": len(joined), "r2": r2_latest}
    zscore = float((history[-1] - history.mean()) / std)
    score = zscore * max(0.0, r2_latest)
    return score, {"history": len(joined), "r2": r2_latest, "zscore": zscore}


def _ols_slope_r2(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denom = float(np.dot(x_centered, x_centered))
    if denom <= 1e-12:
        return 0.0, 0.0
    slope = float(np.dot(x_centered, y_centered) / denom)
    fitted = y.mean() + slope * x_centered
    total = float(np.dot(y_centered, y_centered))
    r2 = (
        max(0.0, 1.0 - float(np.dot(y - fitted, y - fitted)) / total)
        if total > 1e-12
        else 0.0
    )
    return slope, r2


def _neutral_state(previous: GateState | None, policy: str) -> GateState:
    if policy == "allow":
        return GateState.RISK_ON
    if policy == "block":
        return GateState.RISK_OFF
    if policy in {"hold", "keep_scale"} and previous is not None:
        return previous
    return GateState.NEUTRAL


def _scale_for_state(state: GateState) -> float:
    return {GateState.RISK_ON: 1.0, GateState.NEUTRAL: 0.5, GateState.RISK_OFF: 0.0}[
        state
    ]


__all__ = [
    "AlwaysOnGate",
    "CorrectedRSRSGate",
    "LowCorrelationSelector",
    "TopKSelector",
    "WeightedFeatureRanker",
]
