"""Strategies module — pre-built trading strategy templates (scaffolding only).

This module provides the *framework* for building strategies: base classes,
generic templates, registration, and profile management. Concrete strategy
*instances* live in ``analysis_v2.strategies.*`` (legacy, production, etc.).

When adding a new concrete strategy, add it under ``analysis_v2.strategies.*``.
"""

from __future__ import annotations

from .base import BaseStrategy
from .profiles import FactorProfile, ProfileManager, profile_to_strategy
from .registry import StrategyMetadata, StrategyRegistry
from .templates import (
    EqualWeightStrategy,
    MarketCapWeightStrategy,
    MeanReversionStrategy,
    MomentumStrategy,
    MultiFactorLayeredStrategy,
    RegimeAwareStrategy,
    RegimeTimingStrategy,
    SignalTimingStrategy,
    TopKRankStrategy,
)

strategy_registry = StrategyRegistry()
strategy_registry.register(EqualWeightStrategy)
strategy_registry.register(MarketCapWeightStrategy)
strategy_registry.register(MomentumStrategy)
strategy_registry.register(MeanReversionStrategy)
strategy_registry.register(RegimeAwareStrategy)
strategy_registry.register(MultiFactorLayeredStrategy)
strategy_registry.register(TopKRankStrategy)
strategy_registry.register(RegimeTimingStrategy)
strategy_registry.register(SignalTimingStrategy)


# Register Quant Lab strategies
try:
    from analysis_v2.signals.quant_lab import (
        S1EnsEqualPvSignal,
        S2RegimeConditionalSignal,
        S3WeakComboSignal,
        S4FscoreLongrevSignal,
        S5DynamicWeightsSignal,
    )

    for _name, _cls, _desc in [
        ("S1_EnsEqualPv", S1EnsEqualPvSignal, "量价等权策略"),
        ("S2_RegimeConditional", S2RegimeConditionalSignal, "市场状态条件策略"),
        ("S3_WeakCombo", S3WeakComboSignal, "弱组合策略"),
        ("S4_FscoreLongrev", S4FscoreLongrevSignal, "F-Score 长反转策略"),
        ("S5_DynamicWeights", S5DynamicWeightsSignal, "动态权重策略"),
    ]:
        strategy_registry.register(
            _cls,
            name=_name,
            metadata=StrategyMetadata(
                name=_name,
                version="1.0.0",
                strategy_class=(f"analysis_v2.signals.quant_lab.{_cls.__name__}"),
                author="Quant Lab",
                description=_desc,
                tags=["quant-lab", "signal"],
            ),
        )
except ImportError:  # pragma: no cover
    pass

__all__ = [
    "BaseStrategy",
    "EqualWeightStrategy",
    "FactorProfile",
    "MarketCapWeightStrategy",
    "MeanReversionStrategy",
    "MomentumStrategy",
    "MultiFactorLayeredStrategy",
    "ProfileManager",
    "RegimeAwareStrategy",
    "RegimeTimingStrategy",
    "SignalTimingStrategy",
    "StrategyMetadata",
    "StrategyRegistry",
    "TopKRankStrategy",
    "profile_to_strategy",
    "strategy_registry",
]

# ── Register Strategy A variants (import guard) ──────────────────────────────
try:
    from analysis_v2.backtesting.strategies.strategy_a import STRATEGY_A_CLASSES

    for _sname, _scls in STRATEGY_A_CLASSES.items():
        strategy_registry.register(_scls, name=_sname)
except ModuleNotFoundError:
    pass


# ── Register RFScore7+PB10 and SecondBoard strategies ────────────────────────
def _register_rfscore7_pb10() -> None:
    try:
        import analysis_v2.backtesting.strategies.rfscore7_pb10_strategy  # noqa: F401 — auto-registers
    except ImportError as _e:  # pragma: no cover
        import logging

        logging.getLogger(__name__).warning(
            "Failed to register RFScore7PB10Strategy: %s",
            _e,
        )


def _register_second_board() -> None:
    try:
        import analysis_v2.backtesting.strategies.second_board_strategy  # noqa: F401 — auto-registers
    except ImportError as _e:  # pragma: no cover
        import logging

        logging.getLogger(__name__).warning(
            "Failed to register SecondBoardStrategy: %s",
            _e,
        )


_register_rfscore7_pb10()
_register_second_board()


# ── Register ETF rotation strategies ─────────────────────────────────────
def _register_etf_rotation() -> None:
    try:
        import analysis_v2.backtesting.strategies.etf_rotation_rsrs_strategy  # noqa: F401 — auto-registers
    except ImportError as _e:  # pragma: no cover
        import logging

        logging.getLogger(__name__).warning(
            "Failed to register ETFRotationRSRSStrategy: %s",
            _e,
        )
    try:
        import analysis_v2.backtesting.strategies.etf_kalman_rotation  # noqa: F401 — auto-registers
    except ImportError as _e:  # pragma: no cover
        import logging

        logging.getLogger(__name__).warning(
            "Failed to register ETFKalmanRotationStrategy: %s",
            _e,
        )
    try:
        import analysis_v2.backtesting.strategies.etf_alpha_two_layer  # noqa: F401 — auto-registers
    except ImportError as _e:  # pragma: no cover
        import logging

        logging.getLogger(__name__).warning(
            "Failed to register ETFAlphaTwoLayer: %s",
            _e,
        )


_register_etf_rotation()


# ── Register value-defense strategies ────────────────────────────────────────
def _register_value_defense() -> None:
    try:
        from analysis_v2.strategies.legacy.strat_11_pb_value_dual_stop import (
            Strat11_PBValue_DualStop,
        )

        strategy_registry.register(
            Strat11_PBValue_DualStop,
            metadata=StrategyMetadata(
                name="Strat11_PBValue_DualStop",
                version="1.0.0",
                strategy_class="analysis_v2.strategies.legacy.strat_11_pb_value_dual_stop.Strat11_PBValue_DualStop",
                author="testlixingren -> analysis_v2.ml",
                description="Small-cap value (15-60yi / PB<1.5 / PE<20) with dual stop-loss: individual -15%, portfolio -20%.",
                tags=["small-cap", "value", "stop-loss", "dual-stop", "defensive"],
            ),
        )
    except ImportError:
        pass
    try:
        from analysis_v2.strategies.legacy.strat_12_breadth_gated_position import (
            Strat12_BreadthGatedPosition,
        )

        strategy_registry.register(
            Strat12_BreadthGatedPosition,
            metadata=StrategyMetadata(
                name="Strat12_BreadthGatedPosition",
                version="1.0.0",
                strategy_class="analysis_v2.strategies.legacy.strat_12_breadth_gated_position.Strat12_BreadthGatedPosition",
                author="testlixingren -> analysis_v2.ml",
                description="Small-cap value (15-60yi / PB<1.5 / PE<20) with 4-tier HS300 breadth gating (10/7/5/3).",
                tags=["small-cap", "value", "breadth", "gated", "defensive"],
            ),
        )
    except ImportError:
        pass
    try:
        from analysis_v2.strategies.legacy.strat_13_dividend_stability_screen import (
            Strat13_DividendStability,
        )

        strategy_registry.register(
            Strat13_DividendStability,
            metadata=StrategyMetadata(
                name="Strat13_DividendStability",
                version="1.0.0",
                strategy_class="analysis_v2.strategies.legacy.strat_13_dividend_stability_screen.Strat13_DividendStability",
                author="testlixingren -> analysis_v2.ml",
                description="Small-cap (15-60yi) PE<100 + 3y continuous dividends + dividend_yield>=2%%.",
                tags=["small-cap", "value", "dividend", "defensive"],
            ),
        )
    except ImportError:
        pass


_register_value_defense()


# ── Bridge: register ALL_STRATEGIES Meta → backtesting registry ──────────
# Connects the strategies/registry.py meta registry to the backtesting registry
# so CLI backtest can discover all strategies regardless of where registered.
_LEGACY_PATH = "analysis_v2.strategies.legacy."


def _resolve_class_via_meta(name: str) -> type | None:
    import importlib
    import re

    m = re.match(r"^Strat(\d+)_", name)
    if not m:
        return None
    num = m.group(1)
    prefix = f"strat_{num}_"

    _ensure_legacy_file_cache()
    candidates = [n for n in _LEGACY_FILE_CACHE if n.startswith(prefix)]
    for mod_name in candidates:
        try:
            mod = importlib.import_module(_LEGACY_PATH + mod_name)
            return getattr(mod, name)
        except (ImportError, AttributeError):
            continue
    return None


_LEGACY_FILE_CACHE: list[str] = []


def _ensure_legacy_file_cache() -> None:
    if _LEGACY_FILE_CACHE:
        return
    import importlib
    import pkgutil

    try:
        legacy_pkg = importlib.import_module(_LEGACY_PATH.rstrip("."))
        _LEGACY_FILE_CACHE.extend(
            name_
            for _, name_, is_pkg_ in pkgutil.iter_modules(legacy_pkg.__path__)
            if not is_pkg_ and name_.startswith("strat_")
        )
    except ImportError:
        pass


def _bridge_all_strategies() -> None:
    try:
        from analysis_v2.strategies.registry import ALL_STRATEGIES
    except ImportError:
        return
    existing = {m.name for m in strategy_registry.list()}
    for name, meta in ALL_STRATEGIES.items():
        if name in existing:
            continue
        cls = _resolve_class_via_meta(name)
        if cls is None:
            continue
        mod_path = cls.__module__
        strategy_registry.register(
            cls,
            name=name,
            metadata=StrategyMetadata(
                name=name,
                version="1.0.0",
                strategy_class=f"{mod_path}.{name}",
                author=getattr(meta, "author", "analysis_v2"),
                description=getattr(meta, "description", ""),
                tags=getattr(meta, "tags", ["legacy"]),
            ),
        )


_bridge_all_strategies()
