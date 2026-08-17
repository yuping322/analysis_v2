"""ETF selectors, allocators, risk overlays, rebalance and execution."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..base import (
    BaseAllocator,
    BaseExecutionPlanner,
    BaseRebalancePolicy,
    BaseRiskOverlay,
)
from ..types import (
    DecisionContext,
    ExecutionSpec,
    GateDecision,
    GateState,
    MarketDataBundle,
    PortfolioState,
    RankingResult,
    RiskDecision,
    TargetPortfolio,
    TradePlan,
    UniverseSnapshot,
)


class EqualWeightAllocator(BaseAllocator):
    def __init__(self, *, exposure: float = 1.0) -> None:
        if not 0.0 <= exposure <= 1.0:
            msg = "exposure must be in [0, 1]"
            raise ValueError(msg)
        self.exposure = exposure

    def allocate(
        self,
        context: DecisionContext,
        selected: Sequence[str],
        ranking: RankingResult,
        data: MarketDataBundle,
        state: PortfolioState,
    ) -> pd.Series:
        result = pd.Series(0.0, index=ranking.scores.index, dtype=float)
        if selected:
            result.loc[list(selected)] = self.exposure / len(selected)
        return result


class ScoreWeightAllocator(BaseAllocator):
    def __init__(self, *, power: float = 1.0, exposure: float = 1.0) -> None:
        self.power = float(power)
        self.exposure = float(exposure)
        if self.power < 0:
            msg = "power must be non-negative"
            raise ValueError(msg)
        if not 0.0 <= self.exposure <= 1.0:
            msg = "exposure must be in [0, 1]"
            raise ValueError(msg)

    def allocate(
        self,
        context: DecisionContext,
        selected: Sequence[str],
        ranking: RankingResult,
        data: MarketDataBundle,
        state: PortfolioState,
    ) -> pd.Series:
        result = pd.Series(0.0, index=ranking.scores.index, dtype=float)
        scores = ranking.scores.reindex(list(selected)).clip(lower=0.0).fillna(0.0)
        if scores.sum() > 0:
            result.loc[scores.index] = (
                self.exposure * scores.pow(self.power) / scores.pow(self.power).sum()
            )
        elif selected:
            result.loc[list(selected)] = self.exposure / len(selected)
        return result


class InverseVolAllocator(BaseAllocator):
    def __init__(
        self,
        *,
        lookback: int = 60,
        max_weight: float = 1.0,
        exposure: float = 1.0,
    ) -> None:
        if lookback < 2:
            msg = "lookback must be >= 2"
            raise ValueError(msg)
        if not 0.0 < max_weight <= 1.0:
            msg = "max_weight must be in (0, 1]"
            raise ValueError(msg)
        if not 0.0 <= exposure <= 1.0:
            msg = "exposure must be in [0, 1]"
            raise ValueError(msg)
        self.lookback = int(lookback)
        self.max_weight = float(max_weight)
        self.exposure = float(exposure)

    def required_fields(self) -> set[str]:
        return {"close"}

    def required_history(self) -> int:
        return self.lookback + 1

    def allocate(
        self,
        context: DecisionContext,
        selected: Sequence[str],
        ranking: RankingResult,
        data: MarketDataBundle,
        state: PortfolioState,
    ) -> pd.Series:
        result = pd.Series(0.0, index=ranking.scores.index, dtype=float)
        close = data.panels.get("close", pd.DataFrame()).reindex(columns=list(selected))
        returns = close.pct_change().tail(self.lookback)
        vol = returns.std().replace(0.0, np.nan).replace([np.inf, -np.inf], np.nan)
        inv = (1.0 / vol).replace([np.inf, -np.inf], np.nan).dropna()
        if inv.empty:
            if selected:
                result.loc[list(selected)] = self.exposure / len(selected)
            return result
        raw = self.exposure * inv / inv.sum()
        result.loc[raw.index] = raw
        return _cap_and_renormalize(result, self.max_weight, self.exposure)


class EPOAllocator(BaseAllocator):
    """Long-only EPO-style allocator with diagonal shrinkage."""

    def __init__(
        self,
        *,
        lookback: int = 120,
        risk_aversion: float = 10.0,
        shrinkage: float = 0.2,
        max_weight: float = 1.0,
        exposure: float = 1.0,
    ) -> None:
        if lookback < 2:
            msg = "lookback must be >= 2"
            raise ValueError(msg)
        if risk_aversion <= 0:
            msg = "risk_aversion must be positive"
            raise ValueError(msg)
        if not 0.0 <= shrinkage <= 1.0:
            msg = "shrinkage must be in [0, 1]"
            raise ValueError(msg)
        if not 0.0 < max_weight <= 1.0:
            msg = "max_weight must be in (0, 1]"
            raise ValueError(msg)
        if not 0.0 <= exposure <= 1.0:
            msg = "exposure must be in [0, 1]"
            raise ValueError(msg)
        self.lookback = int(lookback)
        self.risk_aversion = float(risk_aversion)
        self.shrinkage = float(shrinkage)
        self.max_weight = float(max_weight)
        self.exposure = float(exposure)

    def required_fields(self) -> set[str]:
        return {"close"}

    def required_history(self) -> int:
        return self.lookback + 1

    def allocate(
        self,
        context: DecisionContext,
        selected: Sequence[str],
        ranking: RankingResult,
        data: MarketDataBundle,
        state: PortfolioState,
    ) -> pd.Series:
        result = pd.Series(0.0, index=ranking.scores.index, dtype=float)
        if not selected:
            return result
        close = data.panels.get("close", pd.DataFrame()).reindex(columns=list(selected))
        returns = close.pct_change().tail(self.lookback).dropna(how="all")
        if len(selected) < 2 or len(returns) < 5:
            result.loc[list(selected)] = self.exposure / len(selected)
            return result
        returns = returns.dropna(axis=1, how="any")
        if returns.empty:
            result.loc[list(selected)] = self.exposure / len(selected)
            return result
        names = list(returns.columns)
        covariance = returns.cov().to_numpy(dtype=float)
        diagonal = np.diag(np.diag(covariance))
        covariance = (1.0 - self.shrinkage) * covariance + self.shrinkage * diagonal
        signal = ranking.scores.reindex(names).fillna(0.0).to_numpy(dtype=float)
        try:
            raw = np.linalg.solve(covariance + np.eye(len(names)) * 1e-8, signal)
        except np.linalg.LinAlgError:
            raw = np.ones(len(names), dtype=float)
        raw = np.clip(raw / max(self.risk_aversion, 1e-8), 0.0, None)
        if raw.sum() <= 0:
            raw = np.ones(len(names), dtype=float)
        weights = self.exposure * raw / raw.sum()
        result.loc[names] = weights
        return _cap_and_renormalize(result, self.max_weight, self.exposure)


class GateRiskOverlay(BaseRiskOverlay):
    """Apply gate exposure scale and move residual exposure to cash ETF."""

    def __init__(self, *, cash_symbol: str | None = "511880.SH") -> None:
        self.cash_symbol = cash_symbol

    def required_symbols(self) -> set[str]:
        return {self.cash_symbol} if self.cash_symbol is not None else set()

    def apply(
        self,
        context: DecisionContext,
        proposed_weights: pd.Series,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
        gates: Sequence[GateDecision],
        state: PortfolioState,
    ) -> RiskDecision:
        result = proposed_weights.astype(float).copy()
        scale = min((gate.exposure_scale for gate in gates), default=1.0)
        if any(gate.state == GateState.RISK_OFF for gate in gates):
            scale = 0.0
        result *= scale
        if self.cash_symbol is not None:
            residual = max(0.0, 1.0 - float(result.sum()))
            result.loc[self.cash_symbol] = result.get(self.cash_symbol, 0.0) + residual
        return RiskDecision(
            target_weights=result,
            exposure_scale=scale,
            triggered_rules=pd.DataFrame(),
        )


class StopRiskOverlay(GateRiskOverlay):
    """Gate overlay plus instrument hard/trailing and portfolio drawdown stops."""

    def __init__(
        self,
        *,
        cash_symbol: str | None = "511880.SH",
        hard_stop_pct: float | None = 0.08,
        trailing_activation: float | None = 0.03,
        trailing_distance: float | None = 0.02,
        portfolio_drawdown_pct: float | None = 0.10,
    ) -> None:
        super().__init__(cash_symbol=cash_symbol)
        self.hard_stop_pct = hard_stop_pct
        self.trailing_activation = trailing_activation
        self.trailing_distance = trailing_distance
        self.portfolio_drawdown_pct = portfolio_drawdown_pct

    def apply(
        self,
        context: DecisionContext,
        proposed_weights: pd.Series,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
        gates: Sequence[GateDecision],
        state: PortfolioState,
    ) -> RiskDecision:
        base = super().apply(context, proposed_weights, universe, data, gates, state)
        result = base.target_weights.copy()
        close = data.panels.get("close", pd.DataFrame())
        current = close.iloc[-1] if not close.empty else pd.Series(dtype=float)
        blocked: list[str] = []
        events: list[dict[str, object]] = []
        for symbol in result.index:
            if symbol == self.cash_symbol or symbol not in current.index:
                continue
            px = float(current.get(symbol, np.nan))
            entry = float(state.entry_prices.get(symbol, np.nan))
            high_water = max(
                float(state.high_water_prices.get(symbol, entry)),
                px if np.isfinite(px) else -np.inf,
            )
            reason = None
            if (
                self.hard_stop_pct is not None
                and np.isfinite(entry)
                and entry > 0
                and px / entry - 1.0 <= -self.hard_stop_pct
            ):
                reason = "hard_stop"
            if (
                reason is None
                and self.trailing_activation is not None
                and self.trailing_distance is not None
                and np.isfinite(entry)
                and entry > 0
                and high_water / entry - 1.0 >= self.trailing_activation
                and px / high_water - 1.0 <= -self.trailing_distance
            ):
                reason = "trailing_stop"
            if reason is not None:
                result.loc[symbol] = 0.0
                blocked.append(str(symbol))
                events.append({"symbol": symbol, "rule": reason, "price": px})
        if (
            self.portfolio_drawdown_pct is not None
            and state.portfolio_peak_nav > 0
            and state.nav / state.portfolio_peak_nav - 1.0
            <= -self.portfolio_drawdown_pct
        ):
            risk_symbols = [
                symbol for symbol in result.index if symbol != self.cash_symbol
            ]
            result.loc[risk_symbols] *= 0.5
            events.append({"symbol": "__portfolio__", "rule": "portfolio_drawdown"})
        if self.cash_symbol is not None:
            risk_weight = float(
                result.drop(labels=[self.cash_symbol], errors="ignore").sum()
            )
            result.loc[self.cash_symbol] = max(0.0, 1.0 - risk_weight)
        return RiskDecision(
            target_weights=result,
            blocked_symbols=tuple(blocked),
            exposure_scale=base.exposure_scale,
            triggered_rules=pd.DataFrame(events),
        )


class PeriodicRebalancePolicy(BaseRebalancePolicy):
    def __init__(
        self,
        *,
        frequency: str = "weekly",
        min_turnover: float = 0.0,
        force_on_risk_event: bool = True,
    ) -> None:
        if frequency not in {"daily", "weekly", "biweekly", "monthly", "quarterly"}:
            msg = "unsupported rebalance frequency"
            raise ValueError(msg)
        if min_turnover < 0:
            msg = "min_turnover must be non-negative"
            raise ValueError(msg)
        self.frequency = frequency
        self.min_turnover = float(min_turnover)
        self.force_on_risk_event = force_on_risk_event

    def evaluate(
        self,
        context: DecisionContext,
        current_weights: pd.Series,
        target_weights: pd.Series,
        ranking: RankingResult,
        state: PortfolioState,
    ) -> tuple[bool, tuple[str, ...]]:
        current, target = current_weights.align(
            target_weights, join="outer", fill_value=0.0
        )
        turnover = float((target - current).abs().sum())
        if turnover <= 1e-12:
            return False, ("target_unchanged",)
        if state.last_rebalance_at is None:
            return True, ("first_rebalance",)
        elapsed = int(
            (pd.Timestamp(context.as_of) - pd.Timestamp(state.last_rebalance_at)).days
        )
        min_days = {
            "daily": 1,
            "weekly": 5,
            "biweekly": 10,
            "monthly": 20,
            "quarterly": 60,
        }.get(self.frequency, 5)
        if elapsed < min_days:
            return False, ("minimum_interval",)
        if turnover < self.min_turnover:
            return False, ("below_turnover_threshold",)
        if self.force_on_risk_event and target.sum() < current.sum() - 0.25:
            return True, ("risk_event",)
        return True, (f"periodic_{self.frequency}",)


class ETFExecutionPlanner(BaseExecutionPlanner):
    """Convert target weights into ETF orders with cost estimates."""

    def __init__(
        self,
        spec: ExecutionSpec | None = None,
        *,
        default_lot_size: int = 100,
        lot_sizes: dict[str, int] | None = None,
    ) -> None:
        self.spec = spec or ExecutionSpec()
        if default_lot_size < 1:
            msg = "default_lot_size must be >= 1"
            raise ValueError(msg)
        if any(size < 1 for size in (lot_sizes or {}).values()):
            msg = "lot sizes must be >= 1"
            raise ValueError(msg)
        self.default_lot_size = int(default_lot_size)
        self.lot_sizes = dict(lot_sizes or {})

    def required_fields(self) -> set[str]:
        return {self.spec.price_field, "close"}

    def plan(
        self,
        context: DecisionContext,
        target: TargetPortfolio,
        state: PortfolioState,
        data: MarketDataBundle,
    ) -> TradePlan:
        current = state.current_weights
        weights = target.weights
        symbols = current.index.union(weights.index)
        current = current.reindex(symbols, fill_value=0.0)
        weights = weights.reindex(symbols, fill_value=0.0)
        price_panel = data.panels.get(self.spec.price_field)
        if price_panel is None or price_panel.empty:
            price_panel = data.panels.get("close", pd.DataFrame())
        prices = (
            price_panel.iloc[-1] if not price_panel.empty else pd.Series(dtype=float)
        )
        volume_panel = data.panels.get("volume", pd.DataFrame())
        rows: list[dict[str, object]] = []
        order_columns = [
            "symbol",
            "side",
            "weight_delta",
            "target_weight",
            "reference_price",
            "quantity",
            "notional",
            "unfilled_notional",
            "estimated_cost",
            "execute_at",
        ]
        total_cost = 0.0
        for symbol, delta in (weights - current).items():
            if abs(float(delta)) <= 1e-12:
                continue
            price = float(prices.get(symbol, np.nan))
            notional = float(state.nav * abs(delta))
            if (
                notional < self.spec.min_trade_value
                or not np.isfinite(price)
                or price <= 0
            ):
                continue
            lot_size = self.lot_sizes.get(symbol, self.default_lot_size)
            quantity = int(notional / price)
            if self.spec.enforce_lot_size:
                quantity = quantity // lot_size * lot_size
            volume = (
                float(volume_panel.iloc[-1].get(symbol, np.nan))
                if not volume_panel.empty
                else np.nan
            )
            max_quantity = (
                int(volume * self.spec.max_participation)
                if np.isfinite(volume)
                else quantity
            )
            if self.spec.partial_fill:
                quantity = min(quantity, max_quantity)
            elif quantity > max_quantity:
                quantity = 0
            if self.spec.enforce_lot_size:
                quantity = quantity // lot_size * lot_size
            if quantity <= 0:
                continue
            filled_notional = float(quantity * price)
            side = "BUY" if delta > 0 else "SELL"
            slippage_bps = self.spec.slippage_bps
            if self.spec.slippage_model == "spread":
                high = data.panels.get("high", pd.DataFrame())
                low = data.panels.get("low", pd.DataFrame())
                if not high.empty and not low.empty:
                    hi = float(high.iloc[-1].get(symbol, price))
                    lo = float(low.iloc[-1].get(symbol, price))
                    slippage_bps = max(0.0, (hi - lo) / price * 10_000 / 2)
            cost_bps = self.spec.commission_bps + slippage_bps
            if side == "SELL":
                cost_bps += self.spec.stamp_duty_bps
            cost = filled_notional * cost_bps / 10_000.0
            total_cost += cost
            rows.append(
                {
                    "symbol": symbol,
                    "side": "BUY" if delta > 0 else "SELL",
                    "weight_delta": float(delta),
                    "target_weight": float(weights.loc[symbol]),
                    "reference_price": price,
                    "quantity": quantity,
                    "notional": filled_notional,
                    "unfilled_notional": max(0.0, notional - filled_notional),
                    "estimated_cost": cost,
                    "execute_at": str(target.effective_at),
                }
            )
        orders = pd.DataFrame(rows, columns=order_columns)
        return TradePlan(
            execute_at=target.effective_at,
            orders=orders,
            expected_turnover=float((weights - current).abs().sum()),
            expected_cost=total_cost,
            residual_cash=target.cash_weight,
            diagnostics={
                "price_field": self.spec.price_field,
                "execution": self.spec.execute_at,
            },
        )


def _cap_and_renormalize(
    weights: pd.Series, max_weight: float, exposure: float
) -> pd.Series:
    result = weights.astype(float).clip(lower=0.0)
    positive = result[result > 0]
    if positive.empty or exposure <= 0:
        return result * 0.0
    target = min(float(exposure), float(max_weight) * len(positive))
    allocation = positive / float(positive.sum()) * target
    active = set(allocation.index)
    fixed: dict[object, float] = {}
    remaining = target
    while active and remaining > 0:
        active_series = allocation.loc[list(active)]
        total = float(active_series.sum())
        if total <= 0:
            break
        proposed = active_series / total * remaining
        over = proposed[proposed > max_weight + 1e-12]
        if over.empty:
            fixed.update({k: float(v) for k, v in proposed.items()})
            break
        for symbol in over.index:
            fixed[symbol] = float(max_weight)
            remaining -= float(max_weight)
            active.remove(symbol)
    result.loc[list(fixed)] = pd.Series(fixed)
    return result


__all__ = [
    "EPOAllocator",
    "ETFExecutionPlanner",
    "EqualWeightAllocator",
    "GateRiskOverlay",
    "InverseVolAllocator",
    "PeriodicRebalancePolicy",
    "ScoreWeightAllocator",
    "StopRiskOverlay",
]
