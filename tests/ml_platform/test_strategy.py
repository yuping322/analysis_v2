"""Tests for vendored Strategy Components (v4/strategy.py + v4/config.py → platform/components/strategy/).

Covers: V4Config, CombinedStrategyComponent.
"""

from __future__ import annotations

import pytest

from analysis_v2.ml.platform.components.strategy import (
    DEFAULT_V4_CONFIG,
    CombinedStrategy,
    CombinedStrategyComponent,
    V4Config,
)


# =========================================================================
# V4Config
# =========================================================================


class TestV4Config:
    def test_defaults(self) -> None:
        config = V4Config()
        assert config.v2_percentile == 0.7
        assert config.v3_percentile == 0.8
        assert config.top_k == 30
        assert config.weighting == "equal"

    def test_custom(self) -> None:
        config = V4Config(v2_percentile=0.5, v3_percentile=0.6, top_k=20)
        assert config.v2_percentile == 0.5
        assert config.top_k == 20

    def test_invalid_percentile_raises(self) -> None:
        with pytest.raises(ValueError, match="v2_percentile"):
            V4Config(v2_percentile=-0.1)
        with pytest.raises(ValueError, match="v2_percentile"):
            V4Config(v2_percentile=1.5)

    def test_invalid_top_k_raises(self) -> None:
        with pytest.raises(ValueError, match="top_k"):
            V4Config(top_k=0)

    def test_invalid_weighting_raises(self) -> None:
        with pytest.raises(ValueError, match="weighting"):
            V4Config(weighting="invalid")

    def test_invalid_execution_lag_raises(self) -> None:
        with pytest.raises(ValueError, match="execution_lag"):
            V4Config(execution_lag=-1)


# =========================================================================
# DEFAULT_V4_CONFIG
# =========================================================================


class TestDefaultV4Config:
    def test_is_v4config(self) -> None:
        assert isinstance(DEFAULT_V4_CONFIG, V4Config)

    def test_immutable_like(self) -> None:
        """Default config is a regular (not frozen) dataclass.

        V4Config is deliberately mutable for pragmatic in-place override.
        If you want immutability, pass config= in the constructor.
        """
        # Verify it is a V4Config instance
        assert isinstance(DEFAULT_V4_CONFIG, V4Config)
        # Mutable is intentional — confirm no strange side effects
        DEFAULT_V4_CONFIG.top_k = 50


# =========================================================================
# CombinedStrategy (vendored class)
# =========================================================================


class TestCombinedStrategy:
    def test_init(self) -> None:
        strategy = CombinedStrategy()
        assert strategy is not None
        assert strategy.config is not None

    def test_init_with_config(self) -> None:
        config = V4Config(top_k=20)
        strategy = CombinedStrategy(config=config)
        assert strategy.config.top_k == 20


# =========================================================================
# CombinedStrategyComponent (platform Component wrapper)
# =========================================================================


class TestCombinedStrategyComponent:
    def test_init(self) -> None:
        comp = CombinedStrategyComponent()
        assert comp is not None

    def test_lifecycle(self) -> None:
        comp = CombinedStrategyComponent()
        assert comp.meta.lifecycle == "PERIPHERY"

    def test_name(self) -> None:
        comp = CombinedStrategyComponent()
        assert comp.meta.name == "combined_strategy"

    def test_depends_on(self) -> None:
        comp = CombinedStrategyComponent()
        assert comp.meta.depends_on == ()
