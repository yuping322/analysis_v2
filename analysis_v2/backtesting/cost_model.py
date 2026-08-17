"""Unified trading cost assumptions shared by all backtest engines.

Every backtest entry point in this package (``engine.single_factor_backtest``,
``factor_strategy.FactorStrategyConfig``, ``types.BacktestConfig``,
``unified_bt.run_backtest``) previously hardcoded its own default commission /
slippage / stamp-tax / risk-free-rate values, so the same strategy produced
different Sharpe ratios depending on which entry point ran it. ``DEFAULT_COSTS``
is now the single source of truth for those defaults; individual call sites can
still override any field explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class TradingCosts:
    """Shared cost assumptions for A-share cash equity backtests."""

    commission: float = 0.0003  # 单边佣金 3bp
    slippage: float = 0.0005  # 单边滑点 5bp
    stamp_tax: float = 0.0005  # 卖出印花税 5bp（2023-08 起现行税率）
    stamp_tax_direction: str = "sell"
    risk_free_rate: float = 0.03

    @property
    def cost_bp(self) -> float:
        """Round-trip cost in basis points (commission + slippage, single side)."""
        return (self.commission + self.slippage) * 10000.0

    @classmethod
    def from_bps(cls, side_bps: float) -> TradingCosts:
        """Build costs from a single legacy bps scalar (no stamp tax split).

        For engines migrating from a bare ``cost_bp`` parameter: folds the
        whole assumption into ``commission`` so ``turnover * cost_bp`` math
        keeps working unchanged. Prefer ``DEFAULT_COSTS`` for new code.
        """
        return cls(commission=side_bps / 10000.0, slippage=0.0, stamp_tax=0.0)


DEFAULT_COSTS = TradingCosts()


def apply_costs(
    gross_returns: pd.Series, turnover: pd.Series, costs: TradingCosts = DEFAULT_COSTS
) -> tuple[pd.Series, pd.Series]:
    """Apply the shared cost formula to a gross-return series.

    ``turnover`` is the *unhalved* sum of absolute weight changes (see
    ``strategy_runner.execute_weights``). Returns ``(net_returns, cost_series)``.
    """
    cost = (
        turnover * (costs.commission + costs.slippage)
        + costs.stamp_tax * turnover.clip(lower=0.0) / 2.0
    )
    return gross_returns - cost, cost


__all__ = ["DEFAULT_COSTS", "TradingCosts", "apply_costs"]
