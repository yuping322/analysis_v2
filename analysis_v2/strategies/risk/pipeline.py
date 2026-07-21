"""RiskPipeline — composes OOS gate + MinHoldings + Decay + CashAllocator.

The pipeline is the single entry point that strategy authors / registry code
should use. Each component is independently accessible for tests and custom
flows, but the pipeline keeps the ordering stable and centralises defaults.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pandas as pd

from .cash_allocator import (
    CashAllocator,
    ContinuousCashAllocator,
    apply_cash_to_weights,
)
from .decay_monitor import DecayConfig, DecayMonitor
from .min_holdings import MinHoldingsConfig, MinHoldingsWrapper
from .oos_deploy_gate import OOSDeployGate, OOSDeployGateResult

if TYPE_CHECKING:
    from analysis_v2.strategies.config import StrategyMeta


@dataclass
class RiskPipeline:
    """Composition root for the four risk components.

    Usage:
        pipeline = RiskPipeline(min_holdings=MinHoldingsConfig(min_holdings=10))
        wrapped = pipeline.wrap(raw_strategy)
        weights = pipeline.apply_cash(weights, regime_signal)

    Defaults:
        * ``cash_allocator`` is None (no-op; full exposure).
        * ``min_holdings`` is None (no K enforcement).
        * ``oos_gate`` runs at deployment-time only.
        * ``decay_monitor`` must be invoked separately per cycle.
    """

    cash_allocator: CashAllocator | None = None
    min_holdings: MinHoldingsConfig | None = None
    oos_gate: OOSDeployGate = field(default_factory=OOSDeployGate)
    decay_monitor: DecayMonitor = field(default_factory=DecayMonitor)

    def __post_init__(self) -> None:
        # Sync min_holdings K between wrapper config and MinHoldingsConfig.
        if self.min_holdings is not None and self.oos_gate is not None:
            # No automatic sync; min_holdings is governed by StrategyMeta only.
            pass

    # ── Wrapping ────────────────────────────────────────────────────────

    def wrap(self, strategy: Any) -> Any:
        """Return a Strategy whose ``generate()`` enforces ``min_holdings``."""
        if self.min_holdings is None:
            return strategy
        return MinHoldingsWrapper(strategy, self.min_holdings)

    # ── Per-cycle application ──────────────────────────────────────────

    def apply_cash(
        self,
        weights: pd.DataFrame,
        regime_signal: pd.Series,
    ) -> pd.DataFrame:
        """Apply cash allocation. No-op when ``cash_allocator`` is None."""
        if self.cash_allocator is None:
            return weights
        return apply_cash_to_weights(weights, self.cash_allocator, regime_signal)

    def check_deployment(self, meta: "StrategyMeta") -> OOSDeployGateResult:
        """Run the OOS hard gate against a single strategy metadata."""
        return self.oos_gate.check(meta)
