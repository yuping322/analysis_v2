from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StopLossConfig:
    position_stop_loss_pct: float = 0.05
    trailing_stop_activation_pct: float = 0.03
    trailing_stop_distance_pct: float = 0.02
    portfolio_max_drawdown_pct: float = 0.15
    daily_loss_limit_pct: float = 0.03
    max_consecutive_losses: int = 5
    circuit_breaker_pause_days: int = 3
    max_holding_days: int = 10


@dataclass
class PositionStopInfo:
    symbol: str
    buy_price: float
    high_since_buy: float
    current_price: float
    holding_days: int


class StopLossManager:
    """Manages stop-loss rules for backtesting.

    Integrates into engine.py's trade loop as an optional risk layer:

        stop_mgr = StopLossManager(config)
        if stop_mgr.check_position_stop(symbol, price, buy_price, high):
            # trigger sell signal for this position
        triggered = stop_mgr.check_portfolio_stop(nav, peak, daily_ret)
        for rule in triggered:
            # handle portfolio-level stop
        if stop_mgr.check_consecutive_losses(results):
            # pause trading for circuit_breaker_pause_days
        if stop_mgr.check_time_stop(holding_days):
            # force-close position
    """

    def __init__(self, config: StopLossConfig | None = None):
        self.config = config or StopLossConfig()
        self._consecutive_losses: int = 0
        self._circuit_breaker_until: int = 0  # remaining pause days
        self._portfolio_triggered: set[str] = set()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def check_position_stop(
        self,
        symbol: str,
        current_price: float,
        buy_price: float,
        high_since_buy: float,
    ) -> bool:
        """Check per-position stop-loss. True = should sell."""
        if buy_price <= 0:
            return False

        loss_pct = (current_price - buy_price) / buy_price

        # Hard stop-loss
        if loss_pct <= -self.config.position_stop_loss_pct:
            return True

        # Trailing stop (activated after reaching activation_pct gain)
        gain_pct = (high_since_buy - buy_price) / buy_price
        if gain_pct >= self.config.trailing_stop_activation_pct:
            trail_drop = (high_since_buy - current_price) / high_since_buy
            if trail_drop >= self.config.trailing_stop_distance_pct:
                return True

        return False

    def check_portfolio_stop(
        self,
        current_nav: float,
        peak_nav: float,
        daily_return: float,
    ) -> list[str]:
        """Check portfolio-level stops. Returns triggered rule names."""
        triggered: list[str] = []

        if peak_nav > 0 and current_nav <= peak_nav * (1 - self.config.portfolio_max_drawdown_pct):
            rule = "portfolio_max_drawdown"
            if rule not in self._portfolio_triggered:
                self._portfolio_triggered.add(rule)
                triggered.append(rule)

        if daily_return <= -self.config.daily_loss_limit_pct:
            triggered.append("daily_loss_limit")

        return triggered

    def check_consecutive_losses(self, trade_results: list[bool]) -> bool:
        """Check circuit breaker. True = pause trading."""
        if not trade_results:
            return False

        if self._circuit_breaker_until > 0:
            self._circuit_breaker_until -= 1
            if self._circuit_breaker_until > 0:
                return True
            self._circuit_breaker_until = 0
            return False

        self._consecutive_losses = _count_trailing_losses(trade_results)
        if self._consecutive_losses >= self.config.max_consecutive_losses:
            self._circuit_breaker_until = self.config.circuit_breaker_pause_days
            return True

        return False

    def check_time_stop(self, holding_days: int) -> bool:
        """Check max holding period. True = force close."""
        return holding_days >= self.config.max_holding_days

    def reset(self) -> None:
        self._consecutive_losses = 0
        self._circuit_breaker_until = 0
        self._portfolio_triggered.clear()


def _count_trailing_losses(results: list[bool]) -> int:
    """Count consecutive losses from end of list (True=win, False=loss)."""
    count = 0
    for r in reversed(results):
        if not r:
            count += 1
        else:
            break
    return count
