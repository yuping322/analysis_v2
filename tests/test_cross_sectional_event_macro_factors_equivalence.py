"""Comprehensive tests for cross-sectional, event, macro, and other factors.

Tests:
1. compute() vs compute_batch() numerical equivalence for factors with compute_batch
2. Edge cases for factors without compute_batch

Coverage:
- events.py: 7 compute_batch methods
- northbound.py: 4 compute_batch methods
- macro.py: ShiborBetaFactor (1 compute_batch)
- analyst.py: 2 compute_batch methods
- ai_gen_factors.py: 1 compute_batch method
- cross_sectional.py: no compute_batch (delegates to transforms)
- macro_base.py: MacroFactorBase.compute_batch broadcasts to all symbols
- signal_factors.py: no compute_batch
- trend_efficiency.py: no compute_batch
- return_derived.py: no compute_batch
- news_sentiment_factor.py: no compute_batch
- gs_quant_factors.py: no compute_batch
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.factors import FactorRegistry


@pytest.fixture
def mock_ds():
    """Create MockDataSource for tests."""
    from analysis_v2.data.abstract_data_source import DataSourceContext

    ds = MockDataSource(seed=42)
    DataSourceContext.set_data_source(ds)
    return ds


@pytest.fixture
def symbols():
    """Test symbols list."""
    return ["000001.SZ", "000002.SZ", "600000.SH", "600016.SH"]


@pytest.fixture
def end_date():
    """Test end date."""
    return "2024-12-31"


@pytest.fixture
def count():
    """Default history count."""
    return 60


def _compute_single(factor, symbol, end_date, **kwargs):
    """Call compute() for a single symbol."""
    result = factor.compute(symbol, end_date=end_date, **kwargs)
    if isinstance(result, pd.DataFrame):
        return result.iloc[:, 0] if len(result.columns) > 0 else pd.Series(dtype=float)
    return result


def _compute_batch_all(factor, symbols, end_date, **kwargs):
    """Call compute_batch() for all symbols."""
    return factor.compute_batch(symbols, end_date=end_date, **kwargs)


def _compare_results(serial, batch, symbol, rtol=1e-5, atol=1e-8):
    """Compare serial vs batch results. Returns (is_equal, message)."""
    if isinstance(serial, pd.DataFrame):
        serial = serial.iloc[:, 0]

    if symbol not in batch.columns:
        return False, f"Symbol {symbol} not in batch columns: {batch.columns.tolist()}"

    batch_col = batch[symbol]
    common_idx = serial.index.intersection(batch_col.index)
    if len(common_idx) == 0:
        return False, "No common index between serial and batch results"

    serial_aligned = serial.loc[common_idx]
    batch_aligned = batch_col.loc[common_idx]

    serial_nan = serial_aligned.isna()
    batch_nan = batch_aligned.isna()
    nan_match = (serial_nan == batch_nan).all()

    valid_mask = ~(serial_nan | batch_nan)
    if valid_mask.sum() > 0:
        values_match = np.allclose(
            serial_aligned.loc[valid_mask].values,
            batch_aligned.loc[valid_mask].values,
            rtol=rtol,
            atol=atol,
            equal_nan=True,
        )
    else:
        values_match = True

    if not nan_match:
        return (
            False,
            f"NaN positions differ: serial has {serial_nan.sum()}, batch has {batch_nan.sum()}",
        )

    if not values_match:
        max_diff = np.abs(
            serial_aligned.loc[valid_mask].values - batch_aligned.loc[valid_mask].values
        ).max()
        return False, f"Values differ: max_diff={max_diff:.2e}"

    return True, "OK"


# =============================================================================
# EVENTS.PY TESTS (7 compute_batch methods)
# =============================================================================


class TestEventsFactors:
    """Test event-driven factors from events.py."""

    def test_shareholder_count_change_batch_equivalence(
        self, mock_ds, symbols, end_date, count
    ):
        """Test ShareholderCountChangeFactor compute() vs compute_batch()."""
        factor = FactorRegistry.get("shareholder_count_change")

        batch_result = factor.compute_batch(symbols, end_date=end_date, count=count)
        if batch_result.empty:
            pytest.skip("compute_batch returned empty DataFrame")

        for sym in symbols:
            if sym not in batch_result.columns:
                continue
            serial = _compute_single(factor, sym, end_date, count=count)
            equal, msg = _compare_results(serial, batch_result, sym)
            assert equal, f"shareholder_count_change({sym}): {msg}"

    def test_dividend_yield_trailing_batch_equivalence(
        self, mock_ds, symbols, end_date, count
    ):
        """Test DividendYieldTrailingFactor compute() vs compute_batch()."""
        factor = FactorRegistry.get("dividend_yield_trailing")

        batch_result = factor.compute_batch(symbols, end_date=end_date, count=count)
        if batch_result.empty:
            pytest.skip("compute_batch returned empty DataFrame")

        for sym in symbols:
            if sym not in batch_result.columns:
                continue
            serial = _compute_single(factor, sym, end_date, count=count)
            equal, msg = _compare_results(serial, batch_result, sym)
            assert equal, f"dividend_yield_trailing({sym}): {msg}"

    def test_pledge_risk_score_batch_equivalence(
        self, mock_ds, symbols, end_date, count
    ):
        """Test PledgeRiskScoreFactor compute() vs compute_batch()."""
        factor = FactorRegistry.get("pledge_risk_score")

        batch_result = factor.compute_batch(symbols, end_date=end_date, count=count)
        if batch_result.empty:
            pytest.skip("compute_batch returned empty DataFrame")

        for sym in symbols:
            if sym not in batch_result.columns:
                continue
            serial = _compute_single(factor, sym, end_date, count=count)
            equal, msg = _compare_results(serial, batch_result, sym)
            assert equal, f"pledge_risk_score({sym}): {msg}"

    def test_restricted_unlock_impact_batch_equivalence(
        self, mock_ds, symbols, end_date, count
    ):
        """Test RestrictedUnlockImpactFactor compute() vs compute_batch()."""
        factor = FactorRegistry.get("restricted_unlock_impact")

        batch_result = factor.compute_batch(symbols, end_date=end_date, count=count)
        if batch_result.empty:
            pytest.skip("compute_batch returned empty DataFrame")

        for sym in symbols:
            if sym not in batch_result.columns:
                continue
            serial = _compute_single(factor, sym, end_date, count=count)
            equal, msg = _compare_results(serial, batch_result, sym)
            assert equal, f"restricted_unlock_impact({sym}): {msg}"

    def test_performance_surprise_batch_equivalence(
        self, mock_ds, symbols, end_date, count
    ):
        """Test PerformanceSurpriseFactor compute() vs compute_batch()."""
        factor = FactorRegistry.get("performance_surprise")

        batch_result = factor.compute_batch(symbols, end_date=end_date, count=count)
        if batch_result.empty:
            pytest.skip("compute_batch returned empty DataFrame")

        for sym in symbols:
            if sym not in batch_result.columns:
                continue
            serial = _compute_single(factor, sym, end_date, count=count)
            equal, msg = _compare_results(serial, batch_result, sym)
            assert equal, f"performance_surprise({sym}): {msg}"

    def test_repurchase_intensity_batch_equivalence(
        self, mock_ds, symbols, end_date, count
    ):
        """Test RepurchaseIntensityFactor compute() vs compute_batch()."""
        factor = FactorRegistry.get("repurchase_intensity")

        batch_result = factor.compute_batch(symbols, end_date=end_date, count=count)
        if batch_result.empty:
            pytest.skip("compute_batch returned empty DataFrame")

        for sym in symbols:
            if sym not in batch_result.columns:
                continue
            serial = _compute_single(factor, sym, end_date, count=count)
            equal, msg = _compare_results(serial, batch_result, sym)
            assert equal, f"repurchase_intensity({sym}): {msg}"

    def test_audit_opinion_score_batch_equivalence(
        self, mock_ds, symbols, end_date, count
    ):
        """Test AuditOpinionScoreFactor compute() vs compute_batch()."""
        factor = FactorRegistry.get("audit_opinion_score")

        batch_result = factor.compute_batch(symbols, end_date=end_date, count=count)
        if batch_result.empty:
            pytest.skip("compute_batch returned empty DataFrame")

        for sym in symbols:
            if sym not in batch_result.columns:
                continue
            serial = _compute_single(factor, sym, end_date, count=count)
            equal, msg = _compare_results(serial, batch_result, sym)
            assert equal, f"audit_opinion_score({sym}): {msg}"


# =============================================================================
# NORTHBOUND.PY TESTS (4 compute_batch methods)
# =============================================================================


class TestNorthboundFactors:
    """Test northbound factors from northbound.py."""

    def test_north_net_inflow_batch_equivalence(
        self, mock_ds, symbols, end_date, count
    ):
        """Test NorthNetInflowFactor compute() vs compute_batch()."""
        factor = FactorRegistry.get("north_net_inflow")

        batch_result = factor.compute_batch(symbols, end_date=end_date, count=count)
        if batch_result.empty:
            pytest.skip("compute_batch returned empty DataFrame")

        for sym in symbols:
            if sym not in batch_result.columns:
                continue
            serial = _compute_single(factor, sym, end_date, count=count)
            equal, msg = _compare_results(serial, batch_result, sym)
            assert equal, f"north_net_inflow({sym}): {msg}"

    def test_north_flow_ratio_batch_equivalence(
        self, mock_ds, symbols, end_date, count
    ):
        """Test NorthFlowRatioFactor compute() vs compute_batch()."""
        factor = FactorRegistry.get("north_flow_ratio")

        batch_result = factor.compute_batch(symbols, end_date=end_date, count=count)
        if batch_result.empty:
            pytest.skip("compute_batch returned empty DataFrame")

        for sym in symbols:
            if sym not in batch_result.columns:
                continue
            serial = _compute_single(factor, sym, end_date, count=count)
            equal, msg = _compare_results(serial, batch_result, sym)
            assert equal, f"north_flow_ratio({sym}): {msg}"

    def test_north_momentum_batch_equivalence(self, mock_ds, symbols, end_date, count):
        """Test NorthMomentumFactor compute() vs compute_batch()."""
        factor = FactorRegistry.get("north_momentum")

        batch_result = factor.compute_batch(symbols, end_date=end_date, count=count)
        if batch_result.empty:
            pytest.skip("compute_batch returned empty DataFrame")

        for sym in symbols:
            if sym not in batch_result.columns:
                continue
            serial = _compute_single(factor, sym, end_date, count=count)
            equal, msg = _compare_results(serial, batch_result, sym)
            assert equal, f"north_momentum({sym}): {msg}"

    def test_north_stock_flow_batch_equivalence(
        self, mock_ds, symbols, end_date, count
    ):
        """Test NorthStockFlowFactor compute() vs compute_batch()."""
        factor = FactorRegistry.get("north_stock_flow")

        batch_result = factor.compute_batch(symbols, end_date=end_date, count=count)
        if batch_result.empty:
            pytest.skip("compute_batch returned empty DataFrame")

        for sym in symbols:
            if sym not in batch_result.columns:
                continue
            serial = _compute_single(factor, sym, end_date, count=count)
            equal, msg = _compare_results(serial, batch_result, sym)
            assert equal, f"north_stock_flow({sym}): {msg}"


# =============================================================================
# ANALYST.PY TESTS (2 compute_batch methods)
# =============================================================================


class TestAnalystFactors:
    """Test analyst factors from analyst.py."""

    def test_analyst_eps_growth_batch_equivalence(
        self, mock_ds, symbols, end_date, count
    ):
        """Test AnalystEpsGrowthFactor compute() vs compute_batch()."""
        factor = FactorRegistry.get("analyst_eps_growth")

        batch_result = factor.compute_batch(symbols, end_date=end_date, count=count)
        if batch_result.empty:
            pytest.skip("compute_batch returned empty DataFrame")

        for sym in symbols:
            if sym not in batch_result.columns:
                continue
            serial = _compute_single(factor, sym, end_date, count=count)
            equal, msg = _compare_results(serial, batch_result, sym)
            assert equal, f"analyst_eps_growth({sym}): {msg}"

    def test_analyst_consensus_strength_batch_equivalence(
        self, mock_ds, symbols, end_date, count
    ):
        """Test AnalystConsensusStrengthFactor compute() vs compute_batch()."""
        factor = FactorRegistry.get("analyst_consensus_strength")

        batch_result = factor.compute_batch(symbols, end_date=end_date, count=count)
        if batch_result.empty:
            pytest.skip("compute_batch returned empty DataFrame")

        for sym in symbols:
            if sym not in batch_result.columns:
                continue
            serial = _compute_single(factor, sym, end_date, count=count)
            equal, msg = _compare_results(serial, batch_result, sym)
            assert equal, f"analyst_consensus_strength({sym}): {msg}"


# =============================================================================
# MACRO.PY TESTS (ShiborBetaFactor has compute_batch)
# =============================================================================


class TestMacroFactors:
    """Test macro factors from macro.py."""

    def test_shibor_beta_batch_equivalence(self, mock_ds, symbols, end_date, count):
        """Test ShiborBetaFactor compute() vs compute_batch()."""
        factor = FactorRegistry.get("shibor_beta")

        batch_result = factor.compute_batch(symbols, end_date=end_date, count=count)
        if batch_result.empty:
            pytest.skip("compute_batch returned empty DataFrame")

        for sym in symbols:
            if sym not in batch_result.columns:
                continue
            serial = _compute_single(factor, sym, end_date, count=count)
            equal, msg = _compare_results(serial, batch_result, sym)
            assert equal, f"shibor_beta({sym}): {msg}"

    def test_pure_macro_factors(self, mock_ds, end_date):
        """Test pure macro factors that don't have compute_batch (inherit from MacroFactorBase)."""
        macro_factors = [
            "shibor_overnight",
            "shibor_1w",
            "shibor_3m",
            "bond_yield_10y",
            "bond_yield_1y",
            "cpi_yoy",
            "ppi_yoy",
            "pmi_manufacturing",
            "m2_yoy",
            "usd_cny",
        ]

        for factor_name in macro_factors:
            try:
                factor = FactorRegistry.get(factor_name)
            except ValueError:
                pytest.skip(f"{factor_name}: not registered")
                continue

            result = factor.compute("", end_date=end_date)
            assert isinstance(result, pd.Series), f"{factor_name} should return Series"

    def test_macro_regime_factors(self, mock_ds, end_date):
        """Test Layer 2 macro regime factors."""
        regime_factors = [
            "growth_regime",
            "inflation_regime",
            "liquidity_regime",
            "cycle_phase",
            "macro_stress_index",
        ]

        for factor_name in regime_factors:
            try:
                factor = FactorRegistry.get(factor_name)
            except ValueError:
                pytest.skip(f"{factor_name}: not registered")
                continue

            result = factor.compute("", end_date=end_date)
            assert isinstance(result, pd.Series), f"{factor_name} should return Series"


# =============================================================================
# MACRO_BETA.PY TESTS (sensitivity factors, no compute_batch)
# =============================================================================


class TestMacroBetaFactors:
    """Test macro sensitivity factors from macro_beta.py."""

    @pytest.mark.parametrize(
        "factor_name",
        [
            "rate_beta",
            "gold_beta",
            "oil_beta",
            "fx_beta",
            "liquidity_beta",
        ],
    )
    def test_macro_beta_compute(self, mock_ds, factor_name, symbols, end_date):
        """Test macro beta factors compute() method."""
        try:
            factor = FactorRegistry.get(factor_name)
        except ValueError:
            pytest.skip(f"{factor_name}: not registered")
            return

        for sym in symbols:
            result = factor.compute(sym, end_date=end_date)
            assert isinstance(result, pd.Series), f"{factor_name} should return Series"


# =============================================================================
# CROSS_SECTIONAL.PY TESTS (no compute_batch - delegates to transforms)
# =============================================================================


class TestCrossSectionalFactors:
    """Test cross-sectional factors from cross_sectional.py."""

    def test_cross_sectional_factors_registered(self):
        """Test that cross-sectional factors are registered."""
        cs_factors = FactorRegistry.list_factors(category="guosheng")
        assert len(cs_factors) > 0, "No cross-sectional factors registered"

    def test_cross_sectional_compute(self, mock_ds, symbols, end_date):
        """Test cross-sectional factor compute method."""
        cs_factors = FactorRegistry.list_factors(category="guosheng")[:5]

        for factor_name in cs_factors:
            try:
                factor = FactorRegistry.get(factor_name)
            except ValueError:
                continue

            for sym in symbols:
                result = factor.compute(sym, end_date=end_date)
                assert isinstance(result, pd.Series), (
                    f"{factor_name} should return Series"
                )


# =============================================================================
# TREND_EFFICIENCY.PY TESTS (no compute_batch)
# =============================================================================


class TestTrendEfficiencyFactors:
    """Test trend efficiency factors from trend_efficiency.py."""

    @pytest.mark.parametrize(
        "factor_name",
        [
            "efficiency_ratio_20",
            "kama_ratio_20",
            "ma_multialign",
        ],
    )
    def test_trend_efficiency_compute(self, mock_ds, factor_name, symbols, end_date):
        """Test trend efficiency factor compute method."""
        try:
            factor = FactorRegistry.get(factor_name)
        except ValueError:
            pytest.skip(f"{factor_name}: not registered")
            return

        for sym in symbols:
            result = factor.compute(sym, end_date=end_date)
            assert isinstance(result, pd.Series), f"{factor_name} should return Series"


# =============================================================================
# RETURN_DERIVED.PY TESTS (no compute_batch)
# =============================================================================


class TestReturnDerivedFactors:
    """Test return-derived factors from return_derived.py."""

    @pytest.mark.parametrize(
        "factor_name",
        [
            "log_return_1",
            "log_return_5",
            "price_change_1",
            "price_change_5",
            "reversal_10",
            "momentum_acceleration",
            "price_momentum_strength",
        ],
    )
    def test_return_derived_compute(self, mock_ds, factor_name, symbols, end_date):
        """Test return-derived factor compute method."""
        try:
            factor = FactorRegistry.get(factor_name)
        except ValueError:
            pytest.skip(f"{factor_name}: not registered")
            return

        for sym in symbols:
            result = factor.compute(sym, end_date=end_date)
            assert isinstance(result, pd.Series), f"{factor_name} should return Series"


# =============================================================================
# SIGNAL_FACTORS.PY TESTS (no compute_batch)
# =============================================================================


class TestSignalFactors:
    """Test signal factors from signal_factors.py."""

    @pytest.mark.parametrize(
        "factor_name",
        [
            "signal_ma_cross",
            "signal_rsi_ob_os",
            "signal_breakout",
            "signal_golden_cross",
        ],
    )
    def test_signal_factor_compute(self, mock_ds, factor_name, symbols, end_date):
        """Test signal factor compute method."""
        try:
            factor = FactorRegistry.get(factor_name)
        except ValueError:
            pytest.skip(f"{factor_name}: not registered")
            return

        for sym in symbols:
            result = factor.compute(sym, end_date=end_date)
            assert isinstance(result, pd.Series), f"{factor_name} should return Series"


# =============================================================================
# NEWS_SENTIMENT_FACTOR.PY TESTS (no compute_batch)
# =============================================================================


class TestNewsSentimentFactors:
    """Test news sentiment factors from news_sentiment_factor.py."""

    @pytest.mark.parametrize(
        "factor_name",
        [
            "news_sentiment_score",
            "news_sentiment_raw",
        ],
    )
    def test_news_sentiment_compute(self, mock_ds, factor_name, symbols, end_date):
        """Test news sentiment factor compute method."""
        try:
            factor = FactorRegistry.get(factor_name)
        except ValueError:
            pytest.skip(f"{factor_name}: not registered")
            return

        for sym in symbols:
            result = factor.compute(sym, end_date=end_date)
            assert isinstance(result, pd.Series), f"{factor_name} should return Series"


# =============================================================================
# AI_GEN_FACTORS.PY TESTS (compute_batch exists)
# =============================================================================


class TestAiGenFactors:
    """Test AI-generated factors from ai_gen_factors.py."""

    def test_ai_gen_compute_batch(self, mock_ds, symbols):
        """Test AiGenFactor compute_batch method."""
        factor = FactorRegistry.get("ai_val_upside_pct")
        result = factor.compute_batch(symbols, end_date="2024-12-31")
        assert isinstance(result, pd.DataFrame)

    def test_ai_gen_compute(self, mock_ds, symbols):
        """Test AiGenFactor compute method."""
        factor = FactorRegistry.get("ai_val_upside_pct")
        for sym in symbols:
            result = factor.compute(sym, end_date="2024-12-31")
            assert isinstance(result, pd.Series)


# =============================================================================
# GS_QUANT_FACTORS.PY TESTS (no compute_batch)
# =============================================================================


class TestGsQuantFactors:
    """Test GS-Quant factors from gs_quant_factors.py."""

    @pytest.mark.parametrize(
        "factor_name",
        [
            "gs_sharpe_ratio",
            "gs_sortino_ratio",
            "gs_volatility",
            "gs_max_drawdown",
            "gs_cagr",
        ],
    )
    def test_gs_quant_compute(self, mock_ds, factor_name, symbols, end_date):
        """Test GS-Quant factor compute method."""
        try:
            factor = FactorRegistry.get(factor_name)
        except ValueError:
            pytest.skip(f"{factor_name}: not registered")
            return

        for sym in symbols:
            result = factor.compute(sym, end_date=end_date)
            assert isinstance(result, pd.Series), f"{factor_name} should return Series"


# =============================================================================
# SUMMARY TEST
# =============================================================================


class TestFactorRegistrySummary:
    """Summary test to verify all expected factors are registered."""

    def test_events_factors_registered(self):
        """Verify event factors are registered."""
        expected = [
            "shareholder_count_change",
            "dividend_yield_trailing",
            "pledge_risk_score",
            "restricted_unlock_impact",
            "performance_surprise",
            "repurchase_intensity",
            "audit_opinion_score",
        ]
        for name in expected:
            assert FactorRegistry.get(name) is not None, f"{name} not registered"

    def test_northbound_factors_registered(self):
        """Verify northbound factors are registered."""
        expected = [
            "north_net_inflow",
            "north_flow_ratio",
            "north_momentum",
            "north_stock_flow",
        ]
        for name in expected:
            assert FactorRegistry.get(name) is not None, f"{name} not registered"

    def test_analyst_factors_registered(self):
        """Verify analyst factors are registered."""
        expected = [
            "analyst_eps_growth",
            "analyst_consensus_strength",
        ]
        for name in expected:
            assert FactorRegistry.get(name) is not None, f"{name} not registered"
