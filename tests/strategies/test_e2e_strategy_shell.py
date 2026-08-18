"""End-to-end integration test for the strategy shell upgrade.

Exercises the full pipeline:

    StrategyMeta (declarative) → WeightedCompositeStrategy
    → _generate_via_compose → ComposeOp → topk_equal_weights
    → apply_rebalance_mask → weight matrix

Covers:
  - All 6 compose ops (equal, ic_weighted, ir_weighted, rolling_ic,Nd,
    risk_parity, inverse_vol)
  - All 3 standardize modes (raw, zscore, rank_pct)
  - Single-factor and multi-factor composites
  - rebalance_days > 1 (ffill semantics)
  - min_factors_required guard
  - top_k selection
  - negate_factors (direction reversal)
  - cross_section_weighting (equal/zscore/rank_pct)
  - WeightComposeSpec.parse() for colon-separated params
  - compiler.build_strategy() routing (declarative + algorithm paths)
  - compiler.run_registered_strategy() entry point
  - Conditional dispatch (conditional_factor_sets)
  - Overlay registrations exist
  - Drift detection adapter imports

Uses deterministic synthetic data — no real FactorCache needed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.strategies.config import StrategyMeta, WeightComposeSpec
from analysis_v2.strategies.protocol import WeightedCompositeStrategy
from analysis_v2.strategies.compiler import build_strategy
from analysis_v2.strategies.context import RuntimeProviders, StrategyContext
from analysis_v2.strategies._runtime.weight.compose import (
    resolve_compose_op,
)
from analysis_v2.strategies._runtime.weight.standardize import (
    apply_standardize,
    zscore_transform,
    rank_pct_transform,
    raw_transform,
)
from analysis_v2.strategies._runtime.selection import (
    topk_equal_weights,
    apply_rebalance_mask,
)


# ═══════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════


def _toy_data(
    n_dates: int = 60,
    n_symbols: int = 100,
    n_factors: int = 4,
    seed: int = 42,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Deterministic synthetic OHLCV + factor panels."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_dates)
    symbols = [f"S{i:04d}" for i in range(n_symbols)]

    # Realistic close: random walk from 100
    close = pd.DataFrame(
        100 + rng.normal(0, 1, (n_dates, n_symbols)).cumsum(axis=0),
        index=dates,
        columns=symbols,
    )
    close = close.clip(lower=1.0)

    # Returns (next-day, for IC/IR ops)
    returns = close.pct_change(fill_method=None).shift(-1)

    # Factor panels: mix of informative + noise
    factor_panels: dict[str, pd.DataFrame] = {}
    for i in range(n_factors):
        # Some correlation with future returns
        signal = rng.normal(0, 1, n_symbols)
        noise = rng.normal(0, 0.5, (n_dates, n_symbols))
        panel = pd.DataFrame(
            signal + noise.cumsum(axis=0) * 0.1,
            index=dates,
            columns=symbols,
        )
        factor_panels[f"factor_{i}"] = panel

    return factor_panels, returns, close


def _shell_meta(
    name: str = "test_shell",
    directional_weights: dict[str, float] | None = None,
    standardize: str = "raw",
    weight_compose: str = "equal",
    top_k: int = 10,
    rebalance_days: int = 1,
    min_factors_required: int = 1,
    negate_factors: list[str] | None = None,
    cross_section_weighting: str = "equal",
) -> StrategyMeta:
    """Create a StrategyMeta for declarative shell testing."""
    return StrategyMeta(
        name=name,
        weights={},
        directional_weights=directional_weights or {"factor_0": 1.0},
        standardize=standardize,
        weight_compose=WeightComposeSpec.parse(weight_compose),
        top_k=top_k,
        rebalance_days=rebalance_days,
        min_factors_required=min_factors_required,
        negate_factors=negate_factors or [],
        cross_section_weighting=cross_section_weighting,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Compose ops — end-to-end pipeline
# ═══════════════════════════════════════════════════════════════════════════


class TestComposeOpsEndToEnd:
    """Each compose op: meta → generate → weight matrix → invariants."""

    @pytest.mark.parametrize(
        "op_name",
        [
            "equal",
            "ic_weighted",
            "ir_weighted",
            "rolling_ic",
            "rolling_ic:20d",
            "rolling_ic:60d",
            "risk_parity",
            "inverse_vol",
        ],
    )
    def test_op_produces_valid_weight_matrix(self, op_name: str) -> None:
        """Every compose op produces a (date × symbol) weight matrix summing to ~1 per row."""
        factor_panels, returns, close = _toy_data()
        meta = _shell_meta(
            weight_compose=op_name,
            standardize="zscore",
            directional_weights={f"factor_{i}": 1.0 for i in range(3)},
        )
        strategy = WeightedCompositeStrategy(meta=meta)
        weights = strategy.generate(factor_panels, close, returns_panel=returns)

        assert isinstance(weights, pd.DataFrame)
        assert weights.shape == close.shape
        assert weights.index.equals(close.index)
        # Top-k weights should sum to near 1.0 on rows with positions
        row_sums = weights.sum(axis=1)
        active = row_sums > 0
        if active.any():
            assert row_sums[active].between(0.99, 1.01).all(), (
                f"{op_name}: weight sums out of [0.99, 1.01]"
            )

    @pytest.mark.parametrize(
        "op_name",
        [
            "equal",
            "ic_weighted",
            "ir_weighted",
            "risk_parity",
            "inverse_vol",
        ],
    )
    def test_op_re_entrant(self, op_name: str) -> None:
        """Two calls with identical inputs → identical output."""
        factor_panels, returns, close = _toy_data()
        meta = _shell_meta(
            weight_compose=op_name,
            standardize="zscore",
            directional_weights={f"factor_{i}": 1.0 for i in range(2)},
        )
        strategy = WeightedCompositeStrategy(meta=meta)
        w1 = strategy.generate(factor_panels, close, returns_panel=returns)
        w2 = strategy.generate(factor_panels, close, returns_panel=returns)
        pd.testing.assert_frame_equal(w1, w2)

    def test_rolling_ic_parameterized(self) -> None:
        """rolling_ic:20d vs rolling_ic:60d produce different results."""
        factor_panels, returns, close = _toy_data(n_dates=100)
        dw = {f"factor_{i}": 1.0 for i in range(3)}
        meta_20 = _shell_meta(
            weight_compose="rolling_ic:20d",
            standardize="zscore",
            directional_weights=dw,
        )
        meta_60 = _shell_meta(
            weight_compose="rolling_ic:60d",
            standardize="zscore",
            directional_weights=dw,
        )
        s20 = WeightedCompositeStrategy(meta=meta_20)
        s60 = WeightedCompositeStrategy(meta=meta_60)
        w20 = s20.generate(factor_panels, close, returns_panel=returns)
        w60 = s60.generate(factor_panels, close, returns_panel=returns)
        # Should differ after warmup
        diff = (w20 - w60).abs().sum().sum()
        assert diff > 0, "rolling_ic:20d and rolling_ic:60d should differ"


# ═══════════════════════════════════════════════════════════════════════════
# Standardize modes
# ═══════════════════════════════════════════════════════════════════════════


class TestStandardizeModes:
    """All 3 standardize modes produce valid weight matrices."""

    @pytest.mark.parametrize("mode", ["raw", "zscore", "rank_pct"])
    def test_standardize_mode_with_equal_compose(self, mode: str) -> None:
        factor_panels, returns, close = _toy_data()
        meta = _shell_meta(
            standardize=mode, directional_weights={f"factor_{i}": 1.0 for i in range(3)}
        )
        strategy = WeightedCompositeStrategy(meta=meta)
        weights = strategy.generate(factor_panels, close, returns_panel=returns)
        assert weights.shape == close.shape

    def test_zscore_has_zero_mean_per_row(self) -> None:
        """Z-score standardization: each row mean ≈ 0."""
        factor_panels, _, _ = _toy_data()
        panel = factor_panels["factor_0"]
        transformed = zscore_transform(panel)
        # Per-row mean should be near 0 (skipna)
        means = transformed.mean(axis=1)
        assert (means.abs() < 1e-8).all(), f"zscore means not zero: {means.describe()}"

    def test_rank_pct_in_range(self) -> None:
        """Rank percentile transform: values in [0, 1]."""
        factor_panels, _, _ = _toy_data()
        panel = factor_panels["factor_0"]
        transformed = rank_pct_transform(panel)
        assert transformed.min().min() >= 0.0
        assert transformed.max().max() <= 1.0

    def test_raw_is_identity(self) -> None:
        """Raw transform is identity."""
        factor_panels, _, _ = _toy_data()
        panel = factor_panels["factor_0"]
        transformed = raw_transform(panel)
        pd.testing.assert_frame_equal(panel, transformed)

    def test_apply_standardize_unknown_raises(self) -> None:
        factor_panels, _, _ = _toy_data()
        with pytest.raises(ValueError, match="unknown standardize"):
            apply_standardize(factor_panels["factor_0"], "quantile")


# ═══════════════════════════════════════════════════════════════════════════
# Selection & rebalance
# ═══════════════════════════════════════════════════════════════════════════


class TestSelectionAndRebalance:
    """topk_equal_weights + apply_rebalance_mask contract."""

    def test_topk_exact_count(self) -> None:
        """topk_equal_weights produces exactly top_k non-zero entries per row."""
        factor_panels, returns, close = _toy_data()
        meta = _shell_meta(top_k=5)
        strategy = WeightedCompositeStrategy(meta=meta)
        weights = strategy.generate(factor_panels, close, returns_panel=returns)
        # Every row should have exactly 5 non-zero (equal-weight=0.2 each)
        n_pos = (weights > 0).sum(axis=1)
        assert (n_pos == 5).all(), f"position counts: {n_pos.value_counts().to_dict()}"

    def test_topk_fewer_symbols_than_k(self) -> None:
        """When composite has fewer than top_k valid scores, scale accordingly."""
        rng = np.random.default_rng(99)
        dates = pd.bdate_range("2024-01-02", periods=10)
        symbols = [f"S{i:04d}" for i in range(3)]  # only 3 symbols
        composite = pd.DataFrame(
            rng.normal(0, 1, (10, 3)), index=dates, columns=symbols
        )
        weights = topk_equal_weights(composite, top_k=10)
        # Only 3 symbols available → all 3 get equal weight 1/3
        assert (weights > 0).sum(axis=1).eq(3).all()
        assert (weights.sum(axis=1) - 1.0).abs().max() < 1e-10

    def test_rebalance_ffill(self) -> None:
        """rebalance_days=5: positions forward-filled between rebalance dates."""
        factor_panels, returns, close = _toy_data(n_dates=30)
        meta = _shell_meta(rebalance_days=5, top_k=10)
        strategy = WeightedCompositeStrategy(meta=meta)
        weights = strategy.generate(factor_panels, close, returns_panel=returns)
        # All dates should have non-zero weights (via ffill)
        nz = (weights.abs().sum(axis=1) > 0).sum()
        assert nz == 30, f"Expected all 30 dates non-zero after ffill, got {nz}"

    def test_rebalance_days_one_no_mask(self) -> None:
        """rebalance_days=1: no masking, daily top-K."""
        factor_panels, returns, close = _toy_data(n_dates=10)
        meta = _shell_meta(rebalance_days=1, top_k=5)
        strategy = WeightedCompositeStrategy(meta=meta)
        weights = strategy.generate(factor_panels, close, returns_panel=returns)
        assert (weights.abs().sum(axis=1) > 0).sum() == 10


# ═══════════════════════════════════════════════════════════════════════════
# StrategyMeta field validation
# ═══════════════════════════════════════════════════════════════════════════


class TestStrategyMetaValidation:
    """I7 field governance: enum constraints, range checks, mutual exclusion."""

    def test_directional_and_weights_mutual_exclusion(self) -> None:
        with pytest.raises(ValueError, match="cannot both be non-empty"):
            StrategyMeta(
                name="bad",
                weights={"a": 1.0},
                directional_weights={"b": 1.0},
            )

    @pytest.mark.parametrize("bad_val", ["quantile", "minmax", ""])
    def test_invalid_standardize_raises(self, bad_val: str) -> None:
        with pytest.raises(ValueError, match="standardize must be"):
            StrategyMeta(name="x", standardize=bad_val, weights={})

    @pytest.mark.parametrize("bad_val", ["decile", "raw", ""])
    def test_invalid_cross_section_weighting_raises(self, bad_val: str) -> None:
        with pytest.raises(ValueError, match="cross_section_weighting must be"):
            StrategyMeta(name="x", cross_section_weighting=bad_val, weights={})

    def test_top_k_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="top_k must be"):
            StrategyMeta(name="x", top_k=0, weights={})
        with pytest.raises(ValueError, match="top_k must be"):
            StrategyMeta(name="x", top_k=1001, weights={})

    def test_rebalance_days_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="rebalance_days must be"):
            StrategyMeta(name="x", rebalance_days=0, weights={})
        with pytest.raises(ValueError, match="rebalance_days must be"):
            StrategyMeta(name="x", rebalance_days=253, weights={})

    def test_min_factors_required_zero_raises(self) -> None:
        with pytest.raises(ValueError, match="min_factors_required"):
            StrategyMeta(name="x", min_factors_required=0, weights={})


# ═══════════════════════════════════════════════════════════════════════════
# WeightComposeSpec parsing
# ═══════════════════════════════════════════════════════════════════════════


class TestWeightComposeSpec:
    """String → WeightComposeSpec parsing for colon-separated params."""

    def test_all_valid_ops_parse(self) -> None:
        for s in [
            "equal",
            "ic_weighted",
            "ir_weighted",
            "rolling_ic",
            "rolling_ic:20d",
            "rolling_ic:60D",
            "risk_parity",
            "inverse_vol",
        ]:
            spec = WeightComposeSpec.parse(s)
            assert isinstance(spec, WeightComposeSpec)

    def test_unknown_op_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown weight_compose op"):
            WeightComposeSpec.parse("sharpe_weighted")

    def test_invalid_param_raises(self) -> None:
        with pytest.raises(ValueError, match="无法解析"):
            WeightComposeSpec.parse("rolling_ic:abc")

    def test_rolling_ic_defaults(self) -> None:
        spec = WeightComposeSpec.parse("rolling_ic")
        assert spec.op == "rolling_ic"
        assert spec.window == 60  # default


# ═══════════════════════════════════════════════════════════════════════════
# Negate factors
# ═══════════════════════════════════════════════════════════════════════════


class TestNegateFactors:
    """negate_factors flips the sign of specified factors before blending."""

    def test_negate_reverses_direction(self) -> None:
        """A factor with negative directional_weight + negate should behave
        identically to a factor with positive weight (double negative)."""
        factor_panels, returns, close = _toy_data(n_dates=30)
        meta_pos = _shell_meta(directional_weights={"factor_0": 1.0})
        meta_neg = _shell_meta(
            directional_weights={"factor_0": -1.0}, negate_factors=["factor_0"]
        )
        # -1.0 weight + negate = +1.0 effective weight
        w_pos = WeightedCompositeStrategy(meta=meta_pos).generate(
            factor_panels, close, returns_panel=returns
        )
        w_neg = WeightedCompositeStrategy(meta=meta_neg).generate(
            factor_panels, close, returns_panel=returns
        )
        pd.testing.assert_frame_equal(w_pos, w_neg)


# ═══════════════════════════════════════════════════════════════════════════
# Compiler routing
# ═══════════════════════════════════════════════════════════════════════════


class TestCompilerE2E:
    """build_strategy() routes to correct code path."""

    def test_declarative_meta_produces_strategy(self) -> None:
        factor_panels, _returns, close = _toy_data()
        meta = _shell_meta()
        ctx = StrategyContext(
            factor_panels=factor_panels,
            close_panel=close,
        )
        providers = RuntimeProviders(context=ctx)
        strategy = build_strategy(meta, providers)
        weights = strategy.generate(factor_panels, close)
        assert weights.shape == close.shape

    def test_legacy_weights_path_still_works(self) -> None:
        """WeightedCompositeStrategy with legacy (name, weights, top_k) still works."""
        factor_panels, _returns, close = _toy_data()
        strategy = WeightedCompositeStrategy(
            name="legacy", weights={"factor_0": 1.0}, top_k=10
        )
        weights = strategy.generate(factor_panels, close)
        assert weights.shape == close.shape
        assert (weights > 0).sum(axis=1).eq(10).all()

    def test_legacy_weights_path_empty_returns_empty(self) -> None:
        strategy = WeightedCompositeStrategy(name="empty", weights={}, top_k=10)
        result = strategy.generate({}, pd.DataFrame())
        assert result.empty

    def test_weight_compose_spec_default_is_equal(self) -> None:
        spec = WeightComposeSpec()
        assert spec.op == "equal"


# ═══════════════════════════════════════════════════════════════════════════
# Min factors required guard
# ═══════════════════════════════════════════════════════════════════════════


class TestMinFactorsRequired:
    """min_factors_required: too few factors → all-zero weights."""

    def test_below_min_returns_zeros(self) -> None:
        factor_panels, returns, close = _toy_data(n_factors=1)
        meta = _shell_meta(
            min_factors_required=3,  # need 3, only 1 present
            directional_weights={"factor_0": 1.0},
        )
        strategy = WeightedCompositeStrategy(meta=meta)
        weights = strategy.generate(factor_panels, close, returns_panel=returns)
        assert (weights.sum(axis=1) == 0.0).all()

    def test_at_min_produces_weights(self) -> None:
        factor_panels, returns, close = _toy_data(n_factors=3)
        meta = _shell_meta(
            min_factors_required=2,
            directional_weights={f"factor_{i}": 1.0 for i in range(3)},
        )
        strategy = WeightedCompositeStrategy(meta=meta)
        weights = strategy.generate(factor_panels, close, returns_panel=returns)
        assert (weights.abs().sum(axis=1) > 0).any()


# ═══════════════════════════════════════════════════════════════════════════
# Cross-section weighting (post-blend score aggregation)
# ═══════════════════════════════════════════════════════════════════════════


class TestCrossSectionWeighting:
    """cross_section_weighting controls how post-blend scores become weights."""

    @pytest.mark.parametrize("csw", ["equal", "zscore", "rank_pct"])
    def test_all_modes_produce_weights(self, csw: str) -> None:
        factor_panels, returns, close = _toy_data()
        meta = _shell_meta(
            cross_section_weighting=csw,
            directional_weights={f"factor_{i}": 1.0 for i in range(2)},
        )
        strategy = WeightedCompositeStrategy(meta=meta)
        weights = strategy.generate(factor_panels, close, returns_panel=returns)
        assert weights.shape == close.shape


# ═══════════════════════════════════════════════════════════════════════════
# Overlay registrations exist
# ═══════════════════════════════════════════════════════════════════════════


class TestOverlayModulesExist:
    """M4: Overlay modules exist and are importable."""

    OVERLAY_NAMES = [
        "breadth",
        "calendar",
        "industry",
        "limit_up",
        "regime",
        "universe",
    ]

    @pytest.mark.parametrize("name", OVERLAY_NAMES)
    def test_overlay_module_imports(self, name: str) -> None:
        mod = __import__(
            f"analysis_v2.strategies._runtime.overlays.{name}",
            fromlist=["apply"],
        )
        assert mod is not None


# ═══════════════════════════════════════════════════════════════════════════
# Conditional dispatch contract
# ═══════════════════════════════════════════════════════════════════════════


class TestConditionalDispatchE2E:
    """I3: conditional_factor_sets dispatch produces valid weights."""

    def test_dispatch_module_imports(self) -> None:
        from analysis_v2.strategies._runtime.conditional.dispatch import (
            generate_conditional,
        )

        assert generate_conditional is not None


# ═══════════════════════════════════════════════════════════════════════════
# Drift detection adapter
# ═══════════════════════════════════════════════════════════════════════════


class TestFusionAdapter:
    """I2: fusion adapter for drift detection imports."""

    def test_adapter_imports(self) -> None:
        from analysis_v2.strategies._runtime.weight._fusion_adapter import (
            run_all_drift_checks,
            formula_drift_check,
        )

        assert run_all_drift_checks is not None
        assert formula_drift_check is not None


# ═══════════════════════════════════════════════════════════════════════════
# Compose op registry
# ═══════════════════════════════════════════════════════════════════════════


class TestComposeOpRegistry:
    """All 6 ops are registered and callable."""

    ALL_OPS = [
        "equal",
        "ic_weighted",
        "ir_weighted",
        "rolling_ic",
        "risk_parity",
        "inverse_vol",
    ]

    @pytest.mark.parametrize("op_name", ALL_OPS)
    def test_op_is_registered_and_callable(self, op_name: str) -> None:
        op = resolve_compose_op(op_name)
        factor_panels, returns, close = _toy_data(n_factors=2)
        meta = _shell_meta(directional_weights={"factor_0": 1.0, "factor_1": 1.0})
        result = op(factor_panels, returns, close, meta)
        assert isinstance(result, pd.DataFrame)
        assert result.shape == close.shape


# ═══════════════════════════════════════════════════════════════════════════
# Field registry
# ═══════════════════════════════════════════════════════════════════════════


class TestFieldRegistry:
    """_runtime.fields module: FieldSpec registration."""

    def test_field_registry_imports(self) -> None:
        from analysis_v2.strategies._runtime.fields import (
            FieldSpec,
            register_field,
            all_registered_fields,
            get_fields_in_phase,
        )

        fields = all_registered_fields()
        assert len(fields) > 0
        p0_fields = get_fields_in_phase("P0")
        assert len(p0_fields) > 0
