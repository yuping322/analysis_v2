"""Risk pipeline wiring — the single entry point strategy code should use.

`build_risk_pipeline(meta)` reads the optional ``risk`` config block on a
``StrategyMeta`` and returns a fully-populated :class:`RiskPipeline` (or one
with sensible defaults if the block is missing).

`RiskAwareStrategy` is a thin Strategy-protocol wrapper that holds the
pipeline alongside the inner strategy. Its only addition over the protocol
is :meth:`RiskAwareStrategy.apply_cash`, which the runtime (e.g.
``run_registered_strategy``) calls **after** overlays to apply the cash
allocation per cycle.

Why an explicit wrapper rather than mutating the inner strategy:
    The Strategy protocol is shared by 100+ strategies and BaseStrategy.
    Attaching a ``.pipeline`` attribute dynamically is fragile. A wrapper
    keeps the inner instance untouched and makes the wire visible at
    ``isinstance(strategy, RiskAwareStrategy)`` for runtime dispatch.

Config schema (``meta.config["risk"]``, all sub-blocks optional)::

    {
        "cash": {
            "type": "continuous" | "threshold",   # default: "continuous"
            "min_cash_ratio": 0.0,                # continuous only
            "low_threshold": 0.3,                 # threshold only
            "high_threshold": 0.7,                # threshold only
            "cash_ratio_low": 1.0,                # threshold only
            "cash_ratio_mid": 0.5,                # threshold only
            "cash_ratio_high": 0.0,               # threshold only
        },
        "decay": {
            "decay_retire_ratio": 0.3,
            "decay_retire_streak": 2,
            "min_oos_window_days": 252,
            "reeval_cadence_days": 7,
        },
        "oos": {
            "min_oos_sharpe": 0.5,
            "max_dd": 0.25,
        },
    }
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd

from .cash_allocator import (
    CashAllocator,
    ContinuousCashAllocator,
    ThresholdCashAllocator,
)
from .decay_monitor import DecayConfig, DecayMonitor
from .min_holdings import MinHoldingsConfig
from .oos_deploy_gate import OOSDeployGate, OOSGateConfig
from .pipeline import RiskPipeline

if TYPE_CHECKING:
    from analysis_v2.strategies.config import StrategyMeta
    from analysis_v2.strategies.protocol import Strategy


CashType = Literal["continuous", "threshold"]


def _build_cash_allocator(cash_cfg: dict[str, Any]) -> CashAllocator:
    """Construct a CashAllocator from a ``risk.cash`` sub-block."""
    cash_type: CashType = cash_cfg.get("type", "continuous")
    if cash_type == "threshold":
        return ThresholdCashAllocator(
            low_threshold=float(cash_cfg.get("low_threshold", 0.3)),
            high_threshold=float(cash_cfg.get("high_threshold", 0.7)),
            cash_ratio_low=float(cash_cfg.get("cash_ratio_low", 1.0)),
            cash_ratio_mid=float(cash_cfg.get("cash_ratio_mid", 0.5)),
            cash_ratio_high=float(cash_cfg.get("cash_ratio_high", 0.0)),
        )
    return ContinuousCashAllocator(
        min_cash_ratio=float(cash_cfg.get("min_cash_ratio", 0.0)),
    )


def _build_decay_monitor(decay_cfg: dict[str, Any]) -> DecayMonitor:
    """Construct a DecayMonitor from a ``risk.decay`` sub-block."""
    return DecayMonitor(
        config=DecayConfig(
            decay_retire_ratio=float(
                decay_cfg.get("decay_retire_ratio", 0.3)
            ),
            decay_retire_streak=int(
                decay_cfg.get("decay_retire_streak", 2)
            ),
            min_oos_window_days=int(
                decay_cfg.get("min_oos_window_days", 252)
            ),
            reeval_cadence_days=int(
                decay_cfg.get("reeval_cadence_days", 7)
            ),
        ),
    )


def _build_oos_gate(oos_cfg: dict[str, Any]) -> OOSDeployGate:
    """Construct an OOSDeployGate from a ``risk.oos`` sub-block."""
    return OOSDeployGate(
        default_thresholds=OOSGateConfig(
            min_oos_sharpe=float(oos_cfg.get("min_oos_sharpe", 0.3)),
            min_windows=int(oos_cfg.get("min_windows", 3)),
            max_decay=float(oos_cfg.get("max_decay", 0.7)),
            min_direction_consistency=float(
                oos_cfg.get("min_direction_consistency", 0.6)
            ),
        ),
    )


def build_risk_pipeline(meta: "StrategyMeta") -> RiskPipeline:
    """Build a RiskPipeline from a StrategyMeta's optional ``risk`` config.

    Reads ``meta.config["risk"]`` if present; otherwise returns a pipeline
    with all four components at their respective safe defaults
    (``cash_allocator=None``, ``min_holdings=None``,
    ``oos_gate=OOSDeployGate()``, ``decay_monitor=DecayMonitor()``).

    Args:
        meta: strategy metadata whose ``config`` dict may contain a
            ``"risk"`` block.

    Returns:
        A fully-wired :class:`RiskPipeline`. The caller is responsible
        for invoking :meth:`RiskPipeline.apply_cash` and
        :meth:`RiskPipeline.check_deployment` at the right times.
    """
    risk_cfg: dict[str, Any] = dict(meta.config.get("risk") or {})

    cash_allocator: CashAllocator | None = None
    cash_cfg = risk_cfg.get("cash")
    if cash_cfg is not None:
        cash_allocator = _build_cash_allocator(cash_cfg)

    decay_monitor: DecayMonitor | None = None
    decay_cfg = risk_cfg.get("decay")
    if decay_cfg:
        decay_monitor = _build_decay_monitor(decay_cfg)
    else:
        decay_monitor = DecayMonitor()  # safe default

    oos_gate: OOSDeployGate
    oos_cfg = risk_cfg.get("oos")
    if oos_cfg:
        oos_gate = _build_oos_gate(oos_cfg)
    else:
        oos_gate = OOSDeployGate()  # safe default

    return RiskPipeline(
        cash_allocator=cash_allocator,
        min_holdings=None,  # min_holdings is governed by compiler._apply_risk_wrappers
        oos_gate=oos_gate,
        decay_monitor=decay_monitor,
    )


def has_risk_config(meta: "StrategyMeta") -> bool:
    """Return True if ``meta.config["risk"]`` carries any sub-block.

    Used by the compiler to decide whether to wrap the strategy with
    :class:`RiskAwareStrategy`. If False, the pipeline is irrelevant.
    """
    risk_cfg = meta.config.get("risk")
    if not isinstance(risk_cfg, dict):
        return False
    return any(risk_cfg.get(k) for k in ("cash", "decay", "oos"))


@dataclass
class RiskAwareStrategy:
    """Strategy wrapper carrying a :class:`RiskPipeline` for runtime risk.

    Implements the :class:`~analysis_v2.strategies.protocol.Strategy` protocol
    by delegating ``generate()`` to the inner strategy. Adds:

      * ``apply_cash(weights, regime_signal)`` — pre-multiply weights by
        the pipeline's cash allocator (no-op when allocator is None).
      * ``pipeline`` — the underlying :class:`RiskPipeline`, for tests
        and for callers that want to invoke OOS gate / decay checks.
    """

    inner: "Strategy"
    pipeline: RiskPipeline
    meta: "StrategyMeta" = field(default=None)  # type: ignore[assignment]

    @property
    def name(self) -> str:
        suffix = "" if self.pipeline.cash_allocator is None else "_cash"
        return f"{self.inner.name}{suffix}"

    def generate(
        self,
        factor_panels: dict[str, pd.DataFrame],
        close_panel: pd.DataFrame,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Delegate to inner strategy; do NOT apply cash here.

        Cash is a per-cycle post-overlay step (see ``run_registered_strategy``)
        and needs the runtime regime signal. Applying it inside ``generate()``
        would require all callers to thread the signal through, which we
        explicitly avoid to keep the Strategy protocol stable.
        """
        return self.inner.generate(factor_panels, close_panel, **kwargs)

    def apply_cash(
        self,
        weights: pd.DataFrame,
        regime_signal: pd.Series,
    ) -> pd.DataFrame:
        """Pre-multiply weights by the cash allocator's exposure series.

        No-op when ``self.pipeline.cash_allocator is None``. See
        :meth:`RiskPipeline.apply_cash` for behaviour.
        """
        return self.pipeline.apply_cash(weights, regime_signal)

    def check_deployment(self) -> Any:
        """Run the OOS hard gate against this strategy's metadata."""
        if self.meta is None:
            raise ValueError(
                "RiskAwareStrategy.check_deployment requires meta; "
                "construct with meta=..."
            )
        return self.pipeline.check_deployment(self.meta)


__all__ = [
    "RiskAwareStrategy",
    "build_risk_pipeline",
    "has_risk_config",
]
