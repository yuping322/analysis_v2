"""Strategy risk components (Layer 2).

Implements qsearch-derived methodology as composable building blocks
around the canonical ``Strategy`` protocol (ADR-0007) and the shared
``execute_weights`` execution core (ADR-0005).

Public surface:
  * :class:`OOSDeployGate`              — deployment-time OOS hard gate
  * :class:`OOSDeployGateResult`        — gate verdict
  * :class:`MinHoldingsConfig`          — K≥10 minimum-holdings wrapper config
  * :class:`MinHoldingsWrapper`         — Strategy wrapper ensuring K holdings
  * :func:`enforce_min_holdings`        — pure enforcement helper
  * :class:`DecayConfig`                — decay retire thresholds
  * :class:`DecayVerdict`               — per-strategy verdict
  * :class:`DecayMonitor`               — periodic decay evaluator
  * :class:`CashAllocator`              — bear-market exposure ABC
  * :class:`ContinuousCashAllocator`    — linear exposure mapping
  * :class:`ThresholdCashAllocator`     — 3-tier step exposure
  * :func:`apply_cash_to_weights`       — pre-multiply weights by exposure
  * :class:`RiskPipeline`               — composition root
"""

from __future__ import annotations

from .cash_allocator import (
    CashAllocator,
    ContinuousCashAllocator,
    ThresholdCashAllocator,
    apply_cash_to_weights,
)
from .decay_monitor import DecayConfig, DecayMonitor, DecayVerdict
from .min_holdings import (
    MinHoldingsConfig,
    MinHoldingsViolation,
    MinHoldingsWrapper,
    enforce_min_holdings,
)
from .oos_deploy_gate import OOSDeployGate, OOSDeployGateResult
from .pipeline import RiskPipeline
from .strategy_certificate import (
    StrategyCertificateConfig,
    dump_strategy_oos_certificate,
    generate_strategy_oos_certificate,
)

__all__ = [
    "CashAllocator",
    "ContinuousCashAllocator",
    "DecayConfig",
    "DecayMonitor",
    "DecayVerdict",
    "MinHoldingsConfig",
    "MinHoldingsViolation",
    "MinHoldingsWrapper",
    "OOSDeployGate",
    "OOSDeployGateResult",
    "RiskPipeline",
    "StrategyCertificateConfig",
    "ThresholdCashAllocator",
    "apply_cash_to_weights",
    "dump_strategy_oos_certificate",
    "enforce_min_holdings",
    "generate_strategy_oos_certificate",
]
