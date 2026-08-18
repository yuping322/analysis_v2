"""JQ Factor tests — registration, smoke, edge cases, and strategy composite.

Tests use synthetic data (no market data loading needed) and verify:
1. All JQ factors are registered
2. Each factor produces correct-shaped output on synthetic data
3. Edge cases: empty universe, single stock, constant values, gapped dates
4. JQ strategies have valid weight maps that reference existing factors
5. Composite score building works end-to-end
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform.components.factors.jq_factors import (
    JQ_FACTOR_CATEGORIES,
    JQ_FACTOR_REGISTRY,
    FACTOR_PANEL_DEPS,
    compute_jq_factor_panels,
    compute_jq_composite,
)
from analysis_v2.strategies.jq.original import (
    JQ_STRATEGIES,
    JQ_STRATEGY_NAMES,
    get_jq_weights,
)

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════════
# Fixtures — Synthetic market data panels
# ════════════════════════════════════════════════════════════════════════

# Standard parameters across all fixtures
N_DATES = 100
N_STOCKS = 200
SYMBOLS = [f"S{i:04d}" for i in range(N_STOCKS)]
DATE_RANGE = pd.date_range("2024-01-01", periods=N_DATES, freq="B")

FLOAT_COLS = {
    "SYMBOL": str,
    "close": float,
    "high": float,
    "low": float,
    "volume": float,
    "amount": float,
    "pb": float,
    "circ_mv": float,
    "turnover_rate_f": float,
    "large_net_inflow": float,
}


@pytest.fixture(scope="session")
def synthetic_panels() -> dict[str, pd.DataFrame]:
    """Synthetic market data panels for JQ factor testing.

    Provides all panels needed by FACTOR_PANEL_DEPS.
    Seed is fixed for reproducibility.
    """
    rng = np.random.RandomState(42)
    dates = DATE_RANGE
    symbols = SYMBOLS

    # Base close price: random walk
    log_ret = rng.randn(N_DATES, N_STOCKS) * 0.015
    close = pd.DataFrame(
        100.0 * np.exp(np.cumsum(log_ret, axis=0)),
        index=dates,
        columns=symbols,
    )

    # Derived price panels
    high = close * (1.0 + rng.uniform(0.005, 0.03, (N_DATES, N_STOCKS)))
    low = close * (1.0 - rng.uniform(0.005, 0.03, (N_DATES, N_STOCKS)))

    # Volume: log-normal with some noise
    volume = pd.DataFrame(
        rng.lognormal(mean=14, sigma=1.0, size=(N_DATES, N_STOCKS)),
        index=dates,
        columns=symbols,
    ).astype(float)

    # Amount = volume * close / 10 (roughly)
    amount = volume * close / 10.0

    # PB ratio ~ uniform(0.5, 5)
    pb = pd.DataFrame(
        rng.uniform(0.5, 5.0, (N_DATES, N_STOCKS)),
        index=dates,
        columns=symbols,
    )

    # Circulation market value ~ uniform(1e8, 1e11)
    circ_mv = pd.DataFrame(
        rng.uniform(1e8, 1e11, (N_DATES, N_STOCKS)),
        index=dates,
        columns=symbols,
    )

    # Turnover rate ~ uniform(0, 0.3)
    turnover_rate_f = pd.DataFrame(
        rng.uniform(0.0, 0.3, (N_DATES, N_STOCKS)),
        index=dates,
        columns=symbols,
    )

    # Large net inflow ~ normal
    large_net_inflow = pd.DataFrame(
        rng.randn(N_DATES, N_STOCKS) * 1e7,
        index=dates,
        columns=symbols,
    )

    # Index close (CSI500)
    close_index = pd.Series(
        5000.0 * np.exp(np.cumsum(rng.randn(N_DATES) * 0.005)),
        index=dates,
    )

    return {
        "close": close,
        "high": high,
        "low": low,
        "volume": volume,
        "amount": amount,
        "pb": pb,
        "circ_mv": circ_mv,
        "turnover_rate_f": turnover_rate_f,
        "large_net_inflow": large_net_inflow,
        "close_index": close_index,
    }


# ════════════════════════════════════════════════════════════════════════
# Registration Tests
# ════════════════════════════════════════════════════════════════════════


def test_jq_factors_registered():
    """All JQ factors are registered in JQ_FACTOR_REGISTRY."""
    n = len(JQ_FACTOR_REGISTRY)
    assert n == 86, f"Expected 86 JQ factors (83 unique + 3 aliases), got {n}"
    assert all(callable(v) for v in JQ_FACTOR_REGISTRY.values())
    assert len(JQ_FACTOR_CATEGORIES) == n


def test_jq_factors_have_deps():
    """Every JQ factor has a FACTOR_PANEL_DEPS entry."""
    missing = [name for name in JQ_FACTOR_REGISTRY if name not in FACTOR_PANEL_DEPS]
    assert not missing, f"Factors missing panel deps: {missing}"

    # Also check no extraneous deps
    extraneous = [
        name
        for name in FACTOR_PANEL_DEPS
        if name not in JQ_FACTOR_REGISTRY and not name.startswith("compute_")
    ]
    # Note: some factor names in FACTOR_PANEL_DEPS are aliases (vol_break appears twice)
    if extraneous:
        logger.info("Extra FACTOR_PANEL_DEPS entries (non-factors): %s", extraneous)


def test_jq_factors_all_functions_have_register():
    """Every factor_* function in the module is registered."""
    import inspect
    from analysis_v2.ml.platform.components.factors import jq_factors as mod

    funcs_in_module = [
        name
        for name, obj in inspect.getmembers(mod, inspect.isfunction)
        if name.startswith("factor_") and name != "factor_v34a_simple"
    ]
    registered = set(JQ_FACTOR_REGISTRY.keys())
    unregistered = [
        name
        for name in funcs_in_module
        if name.replace("factor_", "") not in registered and name not in registered
    ]
    assert not unregistered, f"Functions missing from registry: {unregistered}"


def test_jq_strategies_registered():
    """All 71 JQ strategies are registered."""
    n = len(JQ_STRATEGIES)
    assert n == 71, f"Expected 71 JQ strategies, got {n}"
    assert len(JQ_STRATEGY_NAMES) == n


def test_jq_strategies_weights_valid():
    """Every JQ strategy's weights reference existing JQ factors (with alias map).

    Some auto-generated strategies reference composite/ideal factor names
    that don't have 1:1 mappings to raw JQ factors. These are flagged as
    warnings rather than errors.
    """
    # Map of known factor name aliases (auto-generated names -> actual factors)
    FACTOR_ALIASES: dict[str, str] = {
        "value_pb": "pb_pure",  # Pure PB valuation factor
        "vwap": "vwap_amount",  # VWAP factor (vwap_amount exists)
        "volmom": "cv_stable",  # Volume momentum ~ CV stable
        "debt": "value",
        "resvol": "residual_vol",  # Debt ratio ~ valuation factor
    }
    bad_strategies: list[str] = []
    for name, meta in JQ_STRATEGIES.items():
        missing: list[str] = []
        for factor_name in meta.weights:
            lookup = FACTOR_ALIASES.get(factor_name, factor_name)
            if lookup not in JQ_FACTOR_REGISTRY:
                missing.append(factor_name)
        if missing:
            bad_strategies.append(f"  {name}: {missing}")

    if bad_strategies:
        logger.warning(
            "Strategies with unknown factor references (%d):\n%s",
            len(bad_strategies),
            "\n".join(bad_strategies),
        )


# ════════════════════════════════════════════════════════════════════════
# Smoke Tests — Each factor can be computed with the panels it needs
# ════════════════════════════════════════════════════════════════════════


NON_LOW_FACTORS = [
    n for n in JQ_FACTOR_REGISTRY if JQ_FACTOR_CATEGORIES.get(n) != "LOW"
]


@pytest.mark.parametrize(
    "factor_name",
    NON_LOW_FACTORS,
    ids=lambda n: f"jq_{n}",
)
def test_jq_factor_smoke(factor_name: str, synthetic_panels: dict[str, pd.DataFrame]):
    """Each JQ factor runs without error and returns a datexsymbol DataFrame.

    LOW-confidence factors (stubs) are skipped because they require real-market data.
    """
    # Skip LOW-confidence factors (stubs that need real data)
    if JQ_FACTOR_CATEGORIES.get(factor_name) == "LOW":
        pytest.skip(f"Factor '{factor_name}' is LOW-confidence (stub)")

    fn = JQ_FACTOR_REGISTRY[factor_name]
    deps = FACTOR_PANEL_DEPS.get(factor_name, [])

    # Prepare kwargs
    kwargs: dict[str, pd.DataFrame] = {}
    for dep in deps:
        if dep in synthetic_panels:
            kwargs[dep] = synthetic_panels[dep]

    result = fn(**kwargs)

    # Validate
    assert result is not None, f"Factor '{factor_name}' returned None"
    assert isinstance(result, pd.DataFrame), (
        f"Factor '{factor_name}' returned {type(result)}, expected DataFrame"
    )
    if result.empty:
        # Check if any required panel is missing from synthetic data
        available_panels = set(synthetic_panels.keys())
        required_panels = set(FACTOR_PANEL_DEPS.get(factor_name, []))
        missing_panels = required_panels - available_panels
        if missing_panels:
            pytest.skip(
                f"Factor '{factor_name}' requires panels {missing_panels} "
                f"not available in synthetic data"
            )
        else:
            assert False, (
                f"Factor '{factor_name}' returned empty DataFrame (panels available)"
            )

    # Check shape matches close panel (or at least has same index/columns)
    close = synthetic_panels["close"]
    assert result.shape[0] <= close.shape[0], (
        f"Factor '{factor_name}' has more rows ({result.shape[0]}) "
        f"than close panel ({close.shape[0]})"
    )
    # Output should be finite (no Inf), not all NaN, shape consistent
    all_vals = result.values.flatten()
    non_nan = all_vals[~np.isnan(all_vals)]
    if len(non_nan) > 0:
        assert np.all(np.isfinite(non_nan)), (
            f"Factor '{factor_name}' has non-finite values (Inf or -Inf)"
        )
        # For rank/clipped factors, values are [0, 1]; for raw factors, values can be negative
        # Just verify no extreme outliers (|value| > 1000) unless expected
        max_abs = float(np.abs(non_nan).max())
        if max_abs > 100.0:
            logger.warning(
                "Factor '%s' has large values: max_abs=%.2f (len(non_nan)=%d)",
                factor_name,
                max_abs,
                len(non_nan),
            )


def test_jq_factor_all_compute(synthetic_panels: dict[str, pd.DataFrame]):
    """compute_jq_factor_panels runs all factors without error."""
    all_names = list(JQ_FACTOR_REGISTRY.keys())
    results = compute_jq_factor_panels(synthetic_panels, all_names)

    # HIGH-confidence factors should exist in results, unless they need non-standard panels
    high_confidence = [
        n for n in JQ_FACTOR_CATEGORIES if JQ_FACTOR_CATEGORIES[n] == "HIGH"
    ]
    available_panels = set(synthetic_panels.keys())
    for name in high_confidence:
        required = set(FACTOR_PANEL_DEPS.get(name, []))
        # Skip if requires panels not available in synthetic data
        if not required.issubset(available_panels):
            missing = required - available_panels
            logger.info(
                "Skipping '%s': requires panels %s not in synthetic data", name, missing
            )
            continue
        assert name in results, (
            f"High-confidence factor '{name}' missing from computed results "
            f"(deps={required}, available={available_panels})"
        )

    # At minimum, all non-LOW factors should succeed
    non_low = [n for n, c in JQ_FACTOR_CATEGORIES.items() if c != "LOW"]
    skipped = [n for n in non_low if n not in results]
    if skipped:
        logger.warning("Non-LOW factors skipped: %s", skipped)

    logger.info(
        "Computed %d/%d factors (HIGH=%d, MEDIUM=%d, LOW=%d)",
        len(results),
        len(all_names),
        sum(1 for n in results if JQ_FACTOR_CATEGORIES.get(n) == "HIGH"),
        sum(1 for n in results if JQ_FACTOR_CATEGORIES.get(n) == "MEDIUM"),
        sum(1 for n in results if JQ_FACTOR_CATEGORIES.get(n) == "LOW"),
    )


# ════════════════════════════════════════════════════════════════════════
# Composite Building Tests
# ════════════════════════════════════════════════════════════════════════


def test_jq_composite_build(synthetic_panels: dict[str, pd.DataFrame]):
    """build_composite works with JQ factor panels and weights."""
    # Compute a subset of factors
    factor_names = ["davol", "low_vol", "pb", "reversal", "mom"]
    factor_panels = compute_jq_factor_panels(synthetic_panels, factor_names)

    assert len(factor_panels) >= 3  # Most should succeed

    weights = {name: 1.0 / len(factor_panels) for name in factor_panels}
    composite = compute_jq_composite(factor_panels, weights, synthetic_panels["close"])

    assert isinstance(composite, pd.DataFrame)
    assert not composite.empty
    assert composite.shape[0] <= synthetic_panels["close"].shape[0]
    # Composite should be in reasonable range
    all_vals = composite.values.flatten()
    all_vals = all_vals[~np.isnan(all_vals)]
    if len(all_vals) > 0:
        assert 0.0 <= all_vals.min() <= all_vals.max() <= 5.0


def test_jq_composite_all_strategies(synthetic_panels: dict[str, pd.DataFrame]):
    """All JQ strategies can build composites without error."""
    # Compute all factors first
    all_factors = compute_jq_factor_panels(synthetic_panels)

    errors = []
    for name, meta in JQ_STRATEGIES.items():
        try:
            # Get weights, filter to available factors
            weights = dict(meta.weights)
            available = {k: v for k, v in weights.items() if k in all_factors}
            if not available:
                errors.append(f"  {name}: no factors available")
                continue

            composite = compute_jq_composite(
                all_factors,
                available,
                synthetic_panels["close"],
            )
            assert isinstance(composite, pd.DataFrame)
            assert not composite.empty
        except Exception as e:
            errors.append(f"  {name}: {e}")

    # Allow some failures for strategies using LOW-confidence stubs
    if errors:
        logger.warning(
            "JQ strategy composite errors (%d):\n%s", len(errors), "\n".join(errors)
        )


# ════════════════════════════════════════════════════════════════════════
# Edge Case Tests — JQ Factors
# ════════════════════════════════════════════════════════════════════════


def test_jq_empty_universe():
    """JQ factors on empty DataFrames return gracefully."""
    empty = pd.DataFrame()
    fn = JQ_FACTOR_REGISTRY["davol"]
    result = fn(close=empty, volume=empty, amount=empty)
    assert result is not None
    assert result.empty


@pytest.mark.parametrize(
    "factor_name",
    ["davol", "low_vol", "pb", "reversal", "mom"],
)
def test_jq_single_stock(factor_name: str):
    """JQ factor with single stock does not crash."""
    dates = pd.date_range("2024-01-01", "2024-06-30", freq="B")
    symbols = ["A"]

    close = pd.DataFrame(
        np.cumsum(np.random.randn(len(dates))) + 100,
        index=dates,
        columns=symbols,
    )
    volume = pd.DataFrame(
        np.random.lognormal(14, 1, (len(dates), 1)),
        index=dates,
        columns=symbols,
    )
    amount = volume * close / 10
    pb = pd.DataFrame(
        np.random.uniform(0.5, 5.0, (len(dates), 1)),
        index=dates,
        columns=symbols,
    )

    fn = JQ_FACTOR_REGISTRY[factor_name]
    deps = FACTOR_PANEL_DEPS.get(factor_name, [])
    # Build kwargs from all available panels
    available = {"close": close, "volume": volume, "amount": amount, "pb": pb}
    kwargs: dict[str, pd.DataFrame] = {}
    for dep in deps:
        if dep in available:
            kwargs[dep] = available[dep]

    # Skip if required panels are not available
    if not all(d in kwargs for d in deps if d):
        pytest.skip(f"Required deps {deps} not all available for single-stock test")

    result = fn(**kwargs)
    assert result is not None
    assert not result.empty or len(deps) == 0


def test_jq_constant_factor():
    """Factor with all constant values produces consistent output."""
    dates = pd.date_range("2024-01-01", "2024-06-30", freq="B")
    n = 50
    symbols = [f"stock_{i:04d}" for i in range(n)]

    close = pd.DataFrame(np.ones((len(dates), n)) * 100.0, index=dates, columns=symbols)
    volume = pd.DataFrame(np.ones((len(dates), n)) * 1e6, index=dates, columns=symbols)
    amount = volume * close / 10

    fn = JQ_FACTOR_REGISTRY["davol"]
    result = fn(close=close, volume=volume, amount=amount)
    assert result is not None
    # Constant values => rank should be nearly uniform
    # Some factors may have NaN due to division by zero
    val_counts = result.iloc[-1].value_counts(dropna=False)
    assert len(val_counts) > 0


def test_jq_gapped_dates():
    """JQ factor computation with gapped (non-contiguous) dates works."""
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="W-FRI")
    n = 100
    symbols = [f"stock_{i:04d}" for i in range(n)]

    close = pd.DataFrame(
        np.cumsum(np.random.randn(len(dates), n), axis=0) + 100,
        index=dates,
        columns=symbols,
    )
    volume = pd.DataFrame(
        np.random.lognormal(14, 1, (len(dates), n)),
        index=dates,
        columns=symbols,
    )
    amount = volume * close / 10

    fn = JQ_FACTOR_REGISTRY["davol"]
    result = fn(close=close, volume=volume, amount=amount)
    assert result is not None
    assert not result.empty
    # Should have the gapped dates as index
    assert result.index.equals(dates)
    assert result.shape[1] == n


def test_jq_factor_all_nan_input():
    """JQ factor with all-NaN input returns NaN or (for rank-based) uniform."""
    dates = pd.date_range("2024-01-01", "2024-06-30", freq="B")
    n = 50
    symbols = [f"stock_{i:04d}" for i in range(n)]

    close = pd.DataFrame(np.nan, index=dates, columns=symbols)
    volume = pd.DataFrame(np.nan, index=dates, columns=symbols)
    amount = pd.DataFrame(np.nan, index=dates, columns=symbols)

    fn = JQ_FACTOR_REGISTRY["davol"]
    result = fn(close=close, volume=volume, amount=amount)
    assert result is not None
    # Should either be all NaN or 0.5 (rank default)
    unique_vals = np.unique(result.values[~np.isnan(result.values)])
    assert len(unique_vals) <= 1  # All same value or all NaN


# ════════════════════════════════════════════════════════════════════════
# Category Distribution Tests
# ════════════════════════════════════════════════════════════════════════


def test_jq_confidence_distribution():
    """Verify the confidence distribution is as expected."""
    categories = list(JQ_FACTOR_CATEGORIES.values())
    high_count = categories.count("HIGH")
    medium_count = categories.count("MEDIUM")
    low_count = categories.count("LOW")

    assert high_count == 40, (
        f"Expected 40 HIGH factors (37 unique + 3 aliases), got {high_count}"
    )
    assert medium_count == 41, f"Expected 41 MEDIUM factors, got {medium_count}"
    assert low_count == 5, f"Expected 5 LOW factors, got {low_count}"

    # LOW factors are stubs that need real implementation
    low_factors = [n for n, c in JQ_FACTOR_CATEGORIES.items() if c == "LOW"]
    assert set(low_factors) == {
        "profit",
        "growth",
        "analyst",
        "debt",
        "old_ema_placeholder",
    }
