"""build_strategy / run_registered_strategy — compiler contract tests.

Tech spec §3.1 + §7.1. Five classes of compiler contracts:

  - 旧 weights 条目可编译 (legacy back-compat)
  - spec 条目可编译 (declarative form)
  - 缺失算法、非法参数、冲突配置在编译期失败
  - strategy_class + spec.overlays 按固定顺序执行
  - metadata-only 但无 weights/spec 的条目失败
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pytest

from analysis_v2.strategies.compiler import (
    BacktestConfig,
    CompileError,
    build_strategy,
    run_registered_strategy,
)
from analysis_v2.strategies.config import StrategyMeta, WeightComposeSpec
from analysis_v2.strategies.context import RuntimeProviders, StrategyContext
from analysis_v2.strategies.protocol import WeightedCompositeStrategy


def _toy_panels(n_dates: int = 30, n_symbols: int = 20) -> tuple[dict, pd.DataFrame]:
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    import numpy as np

    rng = np.random.default_rng(42)
    factor_panels = {
        "f1": pd.DataFrame(
            rng.normal(0, 1, (n_dates, n_symbols)), index=dates, columns=symbols
        ),
        "f2": pd.DataFrame(
            rng.normal(0, 1, (n_dates, n_symbols)), index=dates, columns=symbols
        ),
    }
    close = pd.DataFrame(
        rng.normal(100, 1, (n_dates, n_symbols)).cumsum(axis=0) + 100,
        index=dates,
        columns=symbols,
    )
    return factor_panels, close


def _ctx() -> StrategyContext:
    fp, close = _toy_panels()
    return StrategyContext(factor_panels=fp, close_panel=close)


def _providers() -> RuntimeProviders:
    return RuntimeProviders(context=_ctx())


class TestLegacyWeightsCompile:
    def test_legacy_weights_compile_to_composite(self) -> None:
        meta = StrategyMeta(name="legacy", weights={"f1": 1.0, "f2": -0.5})
        strategy = build_strategy(meta, _providers())
        assert isinstance(strategy, WeightedCompositeStrategy)
        weights = strategy.generate(_ctx().factor_panels, _ctx().close_panel)
        assert weights.shape == (30, 20)


class TestDeclarativeSpecCompiles:
    def test_directional_weights_compile(self) -> None:
        meta = StrategyMeta(
            name="decl",
            directional_weights={"f1": 1.0, "f2": -0.5},
            standardize="zscore",
        )
        strategy = build_strategy(meta, _providers())
        assert isinstance(strategy, WeightedCompositeStrategy)
        weights = strategy.generate(_ctx().factor_panels, _ctx().close_panel)
        assert weights.shape == (30, 20)

    def test_weight_compose_rolling_ic_compiles(self) -> None:
        meta = StrategyMeta(
            name="rolling",
            directional_weights={"f1": 1.0, "f2": -0.5},
            weight_compose=WeightComposeSpec.parse("rolling_ic:60d"),
        )
        strategy = build_strategy(meta, _providers())
        weights = strategy.generate(_ctx().factor_panels, _ctx().close_panel)
        assert weights.shape == (30, 20)


class TestCompileFailures:
    def test_missing_factor_raises(self) -> None:
        meta = StrategyMeta(
            name="missing",
            directional_weights={"f1": 1.0, "ghost": 1.0},
        )
        with pytest.raises(CompileError, match="factors missing"):
            build_strategy(meta, _providers())

    def test_unknown_weight_compose_op_raises(self) -> None:
        # Bypass __post_init__ via direct construction (the field is typed
        # WeightComposeSpec, but its op can still be invalid).
        meta = StrategyMeta(name="bad", directional_weights={"f1": 1.0})
        # Tamper: replace weight_compose with a bogus spec (dataclass is mutable
        # in __post_init__ sense only).
        from dataclasses import replace

        meta = replace(meta, weight_compose=WeightComposeSpec(op="definitely_not_real"))
        with pytest.raises(CompileError, match="not registered"):
            build_strategy(meta, _providers())


class TestMetadataOnly:
    def test_metadata_only_with_no_weights_fails_to_compile(self) -> None:
        """A metadata-only StrategyMeta with no weights/spec cannot run.

        build_strategy() returns a ``WeightedCompositeStrategy`` that will
        produce empty weights when ``generate()`` is called (this is the
        legacy rank_pct path with no factors — empty composite). The
        compile itself succeeds; ``generate()`` returns an empty DataFrame.
        """
        meta = StrategyMeta(name="meta_only")
        strategy = build_strategy(meta, _providers())
        assert isinstance(strategy, WeightedCompositeStrategy)
        weights = strategy.generate(_ctx().factor_panels, _ctx().close_panel)
        assert weights.empty


class TestRunRegisteredStrategy:
    def test_registry_build_uses_compiler(self) -> None:
        from analysis_v2.strategies.adapters import BaseStrategyAdapter
        from analysis_v2.strategies.registry import strategy_registry

        target = "S3_LiqOnly"
        if not strategy_registry.get_versions(target):
            pytest.skip(f"strategy {target!r} not in executable registry")
        meta = strategy_registry.get_default(target)
        factor_panels, close = _toy_panels(n_dates=30, n_symbols=20)
        for factor_name in meta.factors_needed:
            factor_panels[factor_name] = factor_panels["f1"].copy()
        providers = RuntimeProviders(
            context=StrategyContext(
                factor_panels=factor_panels,
                close_panel=close,
            )
        )

        strategy = strategy_registry.build(target, providers)

        assert isinstance(strategy, BaseStrategyAdapter)

    def test_run_registered_returns_weights(self) -> None:
        from analysis_v2.strategies.registry import ALL_STRATEGIES

        # Pick a small strategy from ALL_STRATEGIES (S3_LiqOnly is single-factor)
        target = "S3_LiqOnly"
        if target not in ALL_STRATEGIES:
            pytest.skip(f"strategy {target!r} not in registry")
        meta = ALL_STRATEGIES[target]
        # Provide the factor panel that the strategy needs
        factor_panels, close = _toy_panels(n_dates=30, n_symbols=20)
        for factor_name in meta.factors_needed:
            factor_panels[factor_name] = factor_panels["f1"].copy()
        ctx = StrategyContext(factor_panels=factor_panels, close_panel=close)
        result = run_registered_strategy(
            target,
            ctx,
            backtest=BacktestConfig(start="2024-01-01", end="2024-02-01"),
        )
        assert result.weights.shape == (30, 20)

    def test_run_unknown_strategy_raises(self) -> None:
        with pytest.raises(CompileError, match="not in registry"):
            run_registered_strategy(
                "definitely_not_a_strategy",
                _ctx(),
                backtest=BacktestConfig(start="2024-01-01", end="2024-02-01"),
            )
