"""Strategies module — pre-built trading strategy templates (scaffolding only).

This module provides the *framework* for building strategies: base classes,
generic templates, registration, and profile management. Concrete strategy
*instances* (e.g. Strategy A family, production strategies, JQ strategies,
Quant Lab) live in ``analysis_v2.ml.platform.components.strategy``.

When adding a new concrete strategy, add it to the ML platform layer, NOT here.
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


# Register Strat01 (ETF premium-discount arbitrage) — lives in analysis_v2.ml.
# Deferred to avoid circular import (strat_01 module imports from
# backtesting.strategies.base, which triggers this __init__).
def _register_strat01() -> None:
    try:
        from analysis_v2.ml.platform.components.strategy.legacy.strat_01_etf_premium import Strat01_ETF_Premium

        strategy_registry.register(
            Strat01_ETF_Premium,
            name="Strat01_ETF_Premium",
            metadata=StrategyMetadata(
                name="Strat01_ETF_Premium",
                version="1.0.0",
                strategy_class=(
                    "analysis_v2.ml.platform.components.strategy.legacy.strat_01_etf_premium.Strat01_ETF_Premium"
                ),
                author="JoinQuant-port",
                description=(
                    "ETF 折价溢价套利：买入折价最大且 < -least_premium% "
                    "的 ETF，等权持有"
                ),
                tags=["etf", "premium", "arbitrage"],
            ),
        )
    except ImportError as _e:  # pragma: no cover
        import logging

        logging.getLogger(__name__).warning(
            "Failed to register Strat01_ETF_Premium: %s", _e,
        )


# Register Strat02 (ETF momentum + EPO) — lives in analysis_v2.ml.
# Deferred to avoid circular import (strat_02 module imports from
# backtesting.strategies.base, which triggers this __init__).
def _register_strat02() -> None:
    try:
        from analysis_v2.ml.platform.components.strategy.legacy.strat_02_etf_momentum_epo import (
            Strat02_ETF_Momentum_EPO,
        )

        strategy_registry.register(
            Strat02_ETF_Momentum_EPO,
            name="Strat02_ETF_Momentum_EPO",
            metadata=StrategyMetadata(
                name="Strat02_ETF_Momentum_EPO",
                version="1.0.0",
                strategy_class=(
                    "analysis_v2.ml.platform.components.strategy.legacy.strat_02_etf_momentum_epo.Strat02_ETF_Momentum_EPO"
                ),
                author="JoinQuant / openhe -> analysis_v2",
                description=(
                    "多品种 ETF 动量轮动 + EPO 优化 — "
                    "momentum scoring + covariance shrinkage"
                ),
                tags=["etf", "momentum", "epo", "asset-allocation"],
            ),
        )
    except ImportError as _e:  # pragma: no cover
        import logging

        logging.getLogger(__name__).warning(
            "Failed to register Strat02_ETF_Momentum_EPO: %s",
            _e,
        )


_register_strat01()
_register_strat02()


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
            "Failed to register RFScore7PB10Strategy: %s", _e,
        )


def _register_second_board() -> None:
    try:
        import analysis_v2.backtesting.strategies.second_board_strategy  # noqa: F401 — auto-registers
    except ImportError as _e:  # pragma: no cover
        import logging
        logging.getLogger(__name__).warning(
            "Failed to register SecondBoardStrategy: %s", _e,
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
            "Failed to register ETFRotationRSRSStrategy: %s", _e,
        )
    try:
        import analysis_v2.backtesting.strategies.etf_kalman_rotation  # noqa: F401 — auto-registers
    except ImportError as _e:  # pragma: no cover
        import logging
        logging.getLogger(__name__).warning(
            "Failed to register ETFKalmanRotationStrategy: %s", _e,
        )
    try:
        import analysis_v2.backtesting.strategies.etf_alpha_two_layer  # noqa: F401 — auto-registers
    except ImportError as _e:  # pragma: no cover
        import logging
        logging.getLogger(__name__).warning(
            "Failed to register ETFAlphaTwoLayer: %s", _e,
        )


_register_etf_rotation()


# ── Register value-defense strategies ────────────────────────────────────────
def _register_value_defense() -> None:
    try:
        from analysis_v2.ml.strat_11_pb_value_dual_stop import Strat11_PBValue_DualStop
        strategy_registry.register(
            Strat11_PBValue_DualStop,
            metadata=StrategyMetadata(
                name="Strat11_PBValue_DualStop",
                version="1.0.0",
                strategy_class="analysis_v2.ml.strat_11_pb_value_dual_stop.Strat11_PBValue_DualStop",
                author="testlixingren -> analysis_v2.ml",
                description="Small-cap value (15-60yi / PB<1.5 / PE<20) with dual stop-loss: individual -15%, portfolio -20%.",
                tags=["small-cap", "value", "stop-loss", "dual-stop", "defensive"],
            ),
        )
    except ImportError:
        pass
    try:
        from analysis_v2.ml.strat_12_breadth_gated_position import Strat12_BreadthGatedPosition
        strategy_registry.register(
            Strat12_BreadthGatedPosition,
            metadata=StrategyMetadata(
                name="Strat12_BreadthGatedPosition",
                version="1.0.0",
                strategy_class="analysis_v2.ml.strat_12_breadth_gated_position.Strat12_BreadthGatedPosition",
                author="testlixingren -> analysis_v2.ml",
                description="Small-cap value (15-60yi / PB<1.5 / PE<20) with 4-tier HS300 breadth gating (10/7/5/3).",
                tags=["small-cap", "value", "breadth", "gated", "defensive"],
            ),
        )
    except ImportError:
        pass
    try:
        from analysis_v2.ml.strat_13_dividend_stability_screen import Strat13_DividendStability
        strategy_registry.register(
            Strat13_DividendStability,
            metadata=StrategyMetadata(
                name="Strat13_DividendStability",
                version="1.0.0",
                strategy_class="analysis_v2.ml.strat_13_dividend_stability_screen.Strat13_DividendStability",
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
def _bridge_all_strategies() -> None:
    try:
        from analysis_v2.strategies.registry import ALL_STRATEGIES
    except ImportError:
        return
    existing = {m.name for m in strategy_registry.list()}
    for name, meta in ALL_STRATEGIES.items():
        if name in existing:
            continue
        # Only register strategies that have a known class import
        try:
            mod_path = "analysis_v2.ml.platform.components.strategy.legacy." + name.lower()
            mod = __import__(mod_path, fromlist=[name])
            cls = getattr(mod, name)
            strategy_registry.register(
                cls,
                name=name,
                metadata=StrategyMetadata(
                    name=name,
                    version="1.0.0",
                    strategy_class=f"{mod_path}.{name}",
                    author=getattr(meta, 'author', 'analysis_v2'),
                    description=getattr(meta, 'description', ''),
                    tags=getattr(meta, 'tags', ['legacy']),
                ),
            )
        except (ImportError, AttributeError):
            pass


_bridge_all_strategies()
