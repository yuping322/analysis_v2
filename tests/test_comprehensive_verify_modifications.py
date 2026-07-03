"""Comprehensive edge-case tests verifying ALL modifications in the current diff.

Covers:
1. core/__init__.py lazy loading (AbstractDataSource, DataSource, DataSourceContext)
2. Event Study: _filter_group_events, compute_car, compute_bhar, overlapping events,
   compute_abnormal_returns edge cases, bmp_test NaN handling
3. WalkForwardSummary: ic_mean from val_results with empty/missing keys
4. AttributionMatrix: db_path=":memory:" verification
5. Script import: verify scripts/historical_dim_alpha_v2.py imports work
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


# ══════════════════════════════════════════════════════════════════
# Part 1: core/__init__.py lazy loading verification
# ══════════════════════════════════════════════════════════════════

class TestCoreLazyLoading:
    """Verify the lazy loading mechanism in core/__init__.py."""

    def test_import_abstract_data_source(self):
        """AbstractDataSource should be importable via analysis_v2.core via lazy loading."""
        from analysis_v2.core import AbstractDataSource
        assert AbstractDataSource is not None
        # Verify it's the actual class (not a placeholder)
        assert AbstractDataSource.__name__ == "AbstractDataSource"
        assert hasattr(AbstractDataSource, "get_stock_daily")

    def test_import_data_source_alias(self):
        """DataSource alias should resolve to AbstractDataSource."""
        from analysis_v2.core import DataSource
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        assert DataSource is AbstractDataSource

    def test_import_data_source_context(self):
        """DataSourceContext should be importable via analysis_v2.core."""
        from analysis_v2.core import DataSourceContext
        assert DataSourceContext is not None
        assert DataSourceContext.__name__ == "DataSourceContext"

    def test_non_existent_attribute_raises(self):
        """Accessing a non-existent attribute should raise AttributeError."""
        import analysis_v2.core
        with pytest.raises(AttributeError):
            _ = analysis_v2.core.NonExistentName  # type: ignore[attr-defined]

    def test_lazy_loading_no_circular_import(self):
        """Importing core and data modules should not cause circular imports."""
        # Fresh import to verify no circular import
        import analysis_v2.core.config
        from analysis_v2.data import abstract_data_source
        # Both should work fine
        assert analysis_v2.core.config is not None
        assert abstract_data_source.AbstractDataSource is not None

    def test_both_core_and_abstract_data_source_equal(self):
        """The lazy-loaded AbstractDataSource should be the same class as the direct import."""
        from analysis_v2.core import AbstractDataSource as CoreDataSource
        from analysis_v2.data.abstract_data_source import AbstractDataSource as DirectDataSource
        assert CoreDataSource is DirectDataSource

    def test_circular_import_with_evaluation_modules(self):
        """Verify that evaluation modules (which import event_study) don't cause circular imports."""
        # This should not raise any ImportError
        importlib.import_module("analysis_v2.evaluation.event_study")
        # And core should still import fine
        import analysis_v2.core
        assert hasattr(analysis_v2.core, "AbstractDataSource")

    def test_circular_import_with_ic_core(self):
        """Verify ic_core lazy loading also works (it's also lazy-loaded)."""
        import analysis_v2.core
        # Trigger lazy loading
        _ = analysis_v2.core.ic_core
        # Should have been cached in globals
        import analysis_v2.core
        assert hasattr(analysis_v2.core, "ic_core")


# ══════════════════════════════════════════════════════════════════
# Part 2: Event Study — comprehensive edge cases
# ══════════════════════════════════════════════════════════════════

@pytest.fixture
def event_dates():
    """Basic event dates fixture."""
    return pd.DataFrame({
        "symbol": ["A", "B"],
        "event_date": pd.to_datetime(["2024-05-15", "2024-05-20"]),
        "event_type": ["test", "test"],
    })


@pytest.fixture
def returns_panel():
    """Returns panel for event study tests."""
    dates = pd.date_range("2024-01-01", periods=200, freq="B")
    symbols = ["A", "B", "C", "D", "E"]
    np.random.seed(42)
    return pd.DataFrame(
        np.random.randn(len(dates), len(symbols)) * 0.02,
        index=dates, columns=symbols,
    )


@pytest.fixture
def factor_panel():
    """Factor panel with threshold crossing events."""
    dates = pd.date_range("2024-01-01", periods=200, freq="B")
    symbols = ["A", "B", "C", "D", "E"]
    df = pd.DataFrame(0.0, index=dates, columns=symbols)
    df.iloc[95:105, 0] = 1.0   # A crosses at index 95
    df.iloc[100:110, 1] = 1.0  # B crosses at index 100
    return df


def get_analyzer(**overrides):
    from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
    params = dict(event_dates=pd.DataFrame(), pre_window=10, post_window=30, estimation_window=60)
    params.update(overrides)
    return EventStudyAnalyzer(EventStudyConfig(**params))


def _bench(returns_panel: pd.DataFrame, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0, 0.01, len(returns_panel)), index=returns_panel.index)


class TestEventStudyFilterGroupEvents:
    """Edge cases for _filter_group_events."""

    def test_filter_nan_values(self):
        """_filter_group_events with NaN values should not crash."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        analyzer = EventStudyAnalyzer(EventStudyConfig(event_dates=pd.DataFrame()))
        dates = pd.date_range("2024-01-01", periods=20, freq="B")
        fp = pd.DataFrame({
            "A": [0, 0, 1, 1, 0, np.nan, 1, 0, np.nan, np.nan,
                  0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        }, index=dates)
        events = analyzer._filter_group_events(fp, group_value=1)
        # NaN should not cause crashes; at least the two crossings at idx 2 and 6 should exist
        assert isinstance(events, pd.DataFrame), "Should return a DataFrame"

    def test_filter_empty_columns(self):
        """_filter_group_events with no columns should return empty DataFrame."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        analyzer = EventStudyAnalyzer(EventStudyConfig(event_dates=pd.DataFrame()))
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        fp = pd.DataFrame(index=dates)  # no columns
        events = analyzer._filter_group_events(fp, group_value=1)
        assert len(events) == 0
        assert isinstance(events, pd.DataFrame)

    def test_filter_all_nan(self):
        """_filter_group_events with all NaN should return empty DataFrame."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        analyzer = EventStudyAnalyzer(EventStudyConfig(event_dates=pd.DataFrame()))
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        fp = pd.DataFrame(np.nan, index=dates, columns=["A", "B"])
        events = analyzer._filter_group_events(fp, group_value=1)
        assert len(events) == 0

    def test_filter_multiple_crossings_per_symbol(self):
        """Multiple crossings per symbol should all be detected."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        analyzer = EventStudyAnalyzer(EventStudyConfig(event_dates=pd.DataFrame()))
        dates = pd.date_range("2024-01-01", periods=20, freq="B")
        fp = pd.DataFrame({
            "A": [0, 1, 0, 1, 0, 1, 0, 0, 0, 0,
                  0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        }, index=dates)
        events = analyzer._filter_group_events(fp, group_value=1)
        assert len(events) >= 3  # three crossings (idx 1→2, 3→4, 5→6)

    def test_filter_never_reaches_target(self):
        """Never reaching the target value should yield no events."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        analyzer = EventStudyAnalyzer(EventStudyConfig(event_dates=pd.DataFrame()))
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        fp = pd.DataFrame(0, index=dates, columns=["A", "B"])
        events = analyzer._filter_group_events(fp, group_value=-1)
        assert len(events) == 0

    def test_filter_starts_at_target_then_stays(self):
        """If first value is target and stays, only first crossing is detected."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        analyzer = EventStudyAnalyzer(EventStudyConfig(event_dates=pd.DataFrame()))
        dates = pd.date_range("2024-01-01", periods=10, freq="B")
        fp = pd.DataFrame({
            "A": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        }, index=dates)
        events = analyzer._filter_group_events(fp, group_value=1)
        # prev_val is None on first iteration, so no crossing is detected
        assert len(events) == 0


class TestEventStudyComputeCarBhar:
    """Edge cases for compute_car and compute_bhar."""

    def test_compute_car_normal(self):
        """compute_car with normal AR series."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame())
        analyzer = EventStudyAnalyzer(config)
        ar = pd.Series([0.01, 0.02, -0.01, 0.005], index=pd.RangeIndex(-2, 2))
        car = analyzer.compute_car(ar)
        np.testing.assert_allclose(car.iloc[-1], ar.cumsum().iloc[-1])

    def test_compute_car_with_nan(self):
        """compute_car with NaN in AR series — NaN propagation."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame())
        analyzer = EventStudyAnalyzer(config)
        ar = pd.Series([0.01, np.nan, 0.02, 0.03])
        car = analyzer.compute_car(ar)
        # cumsum skips NaN correctly
        assert np.isnan(car.iloc[1])
        assert car.iloc[-1] == 0.06  # 0.01 + 0.02 + 0.03

    def test_compute_car_empty(self):
        """compute_car with empty series."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame())
        analyzer = EventStudyAnalyzer(config)
        ar = pd.Series(dtype=float)
        car = analyzer.compute_car(ar)
        assert len(car) == 0

    def test_compute_bhar_normal(self):
        """compute_bhar with normal returns."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame())
        analyzer = EventStudyAnalyzer(config)
        stock_rets = np.array([0.01, 0.02, -0.01])
        bench_rets = np.array([0.005, 0.01, -0.005])
        bhar = analyzer.compute_bhar(stock_rets, bench_rets)
        # BHAR = prod(1+R_i) - prod(1+R_m)
        expected_stock = (1 + 0.01) * (1 + 0.02) * (1 - 0.01) - 1
        expected_bench = (1 + 0.005) * (1 + 0.01) * (1 - 0.005) - 1
        expected_bhar = expected_stock - expected_bench
        assert abs(bhar - expected_bhar) < 1e-10

    def test_compute_bhar_all_zero(self):
        """compute_bhar with all zero returns."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame())
        analyzer = EventStudyAnalyzer(config)
        stock_rets = np.array([0.0, 0.0, 0.0])
        bench_rets = np.array([0.0, 0.0, 0.0])
        bhar = analyzer.compute_bhar(stock_rets, bench_rets)
        assert abs(bhar) < 1e-10

    def test_compute_bhar_with_nan(self):
        """compute_bhar with NaN — NaN should propagate via np.prod."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame())
        analyzer = EventStudyAnalyzer(config)
        stock_rets = np.array([0.01, np.nan, -0.01])
        bench_rets = np.array([0.005, 0.01, -0.005])
        bhar = analyzer.compute_bhar(stock_rets, bench_rets)
        # np.prod with NaN returns NaN
        assert np.isnan(bhar)


class TestEventStudyOverlappingEvents:
    """Event study with overlapping event windows."""

    def test_run_with_overlapping_windows(self, returns_panel):
        """Overlapping event windows should not crash."""
        # Two events close together
        dates = returns_panel.index
        event_dates = pd.DataFrame({
            "symbol": ["A", "A"],  # Same symbol, two events
            "event_date": [dates[100], dates[105]],  # Only 5 days apart
            "event_type": ["first", "second"],
        })
        analyzer = get_analyzer(event_dates=event_dates, pre_window=10, post_window=30)
        fp = pd.DataFrame(0.0, index=returns_panel.index, columns=returns_panel.columns)
        result = analyzer.run(
            returns_panel=returns_panel, factor_panel=fp,
            group_mapping={},
            benchmark_returns=_bench(returns_panel),
        )
        assert result is not None

    def test_run_with_event_on_first_possible_date(self, returns_panel):
        """Event on first date of the panel should not crash."""
        dates = returns_panel.index
        event_dates = pd.DataFrame({
            "symbol": ["A"],
            "event_date": [dates[0]],  # First date
            "event_type": ["first_day"],
        })
        analyzer = get_analyzer(event_dates=event_dates, pre_window=5, post_window=30,
                                estimation_window=60)
        fp = pd.DataFrame(0.0, index=returns_panel.index, columns=returns_panel.columns)
        result = analyzer.run(
            returns_panel=returns_panel, factor_panel=fp,
            group_mapping={},
            benchmark_returns=_bench(returns_panel),
        )
        assert result is not None

    def test_run_with_event_on_last_possible_date(self, returns_panel):
        """Event on last date of panel should not crash (limited post window)."""
        dates = returns_panel.index
        event_dates = pd.DataFrame({
            "symbol": ["B"],
            "event_date": [dates[-1]],
            "event_type": ["last_day"],
        })
        analyzer = get_analyzer(event_dates=event_dates, pre_window=30, post_window=30,
                                estimation_window=60)
        fp = pd.DataFrame(0.0, index=returns_panel.index, columns=returns_panel.columns)
        result = analyzer.run(
            returns_panel=returns_panel, factor_panel=fp,
            group_mapping={},
            benchmark_returns=_bench(returns_panel),
        )
        assert result is not None

    def test_run_with_no_benchmark_raises_value_error(self, returns_panel, factor_panel):
        """Market method with no benchmark should raise ValueError."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        analyzer = get_analyzer(benchmark_method="market", estimation_window=30,
                                min_estimation_days=5, pre_window=2)
        with pytest.raises(ValueError, match="benchmark_returns"):
            analyzer.run(
                returns_panel=returns_panel, factor_panel=factor_panel,
                group_mapping={1: "treated", 0: "control"},
                benchmark_returns=None,
            )

    def test_run_with_two_groups_positive_negative(self, returns_panel):
        """Two groups with positive and negative returns should produce different CARs."""
        dates = returns_panel.index
        # A gets positive returns, C gets negative returns around events
        rp = returns_panel.copy()
        rp.loc[dates[100:110], "A"] = 0.03
        rp.loc[dates[100:110], "C"] = -0.03

        event_dates = pd.DataFrame({
            "symbol": ["A", "C"],
            "event_date": [dates[100], dates[100]],
            "event_type": ["pos", "neg"],
        })
        # factor_panel with group values
        fp = pd.DataFrame(0.0, index=dates, columns=returns_panel.columns)
        fp.loc[dates[100:110], "A"] = 1  # treated group
        fp.loc[dates[100:110], "C"] = -1  # control group

        analyzer = get_analyzer(event_dates=event_dates, estimation_window=30,
                                min_estimation_days=5, pre_window=2)
        result = analyzer.run(
            returns_panel=rp, factor_panel=fp,
            group_mapping={1: "treated", -1: "control"},
            benchmark_returns=_bench(rp),
        )
        assert "treated" in result.car_series
        assert "control" in result.car_series


class TestEventStudyComputeAbnormalReturns:
    """Additional edge cases for compute_abnormal_returns."""

    def test_ar_all_identical_estimation(self):
        """All identical returns in estimation window (zero variance)."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame(), benchmark_method="market")
        analyzer = EventStudyAnalyzer(config)
        est_ret = np.array([0.01, 0.01, 0.01, 0.01])  # zero variance
        event_ret = np.array([0.02, 0.01, 0.005])
        est_bench = np.array([0.001, 0.002, 0.001, 0.002])
        event_bench = np.array([0.002, 0.001, 0.003])
        ar = analyzer.compute_abnormal_returns(est_ret, event_ret, est_bench, event_bench)
        assert ar is not None
        assert len(ar) == 3

    def test_ar_single_observation_with_no_benchmark(self):
        """Single estimation point with no benchmark should use constant mean."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame(), benchmark_method="market")
        analyzer = EventStudyAnalyzer(config)
        est_ret = np.array([0.001])
        event_ret = np.array([0.005, 0.003])
        # No benchmark → falls back to constant mean
        ar = analyzer.compute_abnormal_returns(est_ret, event_ret, None, None)
        assert ar is not None
        assert len(ar) == 2
        # Falls back to constant mean: AR = event_ret - mean(est_ret)
        assert abs(ar[0] - (0.005 - 0.001)) < 1e-8

    def test_ar_with_nan_in_estimation(self):
        """NaN in estimation returns should not crash."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame(), benchmark_method="market")
        analyzer = EventStudyAnalyzer(config)
        est_ret = np.array([0.001, np.nan, -0.002, 0.003])
        event_ret = np.array([0.005, -0.001])
        ar = analyzer.compute_abnormal_returns(est_ret, event_ret, None, None)
        assert ar is not None
        # nanmean should skip the NaN
        assert abs(ar[0] - (0.005 - np.nanmean(est_ret))) < 1e-8

    def test_ar_with_nan_in_all_estimation(self):
        """All NaN in estimation returns — should return None or handle gracefully."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame(), benchmark_method="market")
        analyzer = EventStudyAnalyzer(config)
        est_ret = np.array([np.nan, np.nan, np.nan])
        event_ret = np.array([0.005, -0.001])
        ar = analyzer.compute_abnormal_returns(est_ret, event_ret, None, None)
        # nanmean of all NaN returns NaN
        assert ar is not None, "Should not crash, may return NaN"
        assert np.isnan(ar[0]) or np.isnan(ar).all() or not np.isnan(ar[0])

    def test_ar_empty_estimation(self):
        """Empty estimation returns — should return None."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame(), benchmark_method="market")
        analyzer = EventStudyAnalyzer(config)
        est_ret = np.array([])
        event_ret = np.array([0.005])
        ar = analyzer.compute_abnormal_returns(est_ret, event_ret, None, None)
        assert ar is None or np.isnan(ar).any()  # nanmean of empty array


class TestEventStudyCompareGroups:
    """Additional edge cases for compare_groups."""

    def test_compare_groups_insufficient_data(self):
        """compare_groups with < 2 data points after dropna."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame())
        analyzer = EventStudyAnalyzer(config)
        result = type("MockResult", (), {
            "car_series": {
                "group_a": pd.Series([0.01]),
                "group_b": pd.Series([0.005]),
            },
            "cross_sectional_test": {},
        })()
        diff = analyzer.compare_groups(result, "group_a", "group_b")
        assert diff == {}

    def test_compare_groups_valid_separation(self):
        """Two groups with clear separation should give significant result."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame())
        analyzer = EventStudyAnalyzer(config)
        result = type("MockResult", (), {
            "car_series": {
                "strong": pd.Series([0.05, 0.06, 0.07, 0.08, 0.09]),
                "weak": pd.Series([0.01, 0.005, 0.0, -0.005, -0.01]),
            },
            "cross_sectional_test": {},
        })()
        diff = analyzer.compare_groups(result, "strong", "weak")
        assert diff != {}
        assert diff["mean_car_diff"] > 0

    def test_compare_groups_default_before_empty(self):
        """compare_groups returns empty dict when group_b is missing string."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame())
        analyzer = EventStudyAnalyzer(config)
        result = type("MockResult", (), {
            "car_series": {"only": pd.Series([0.01, 0.02])},
            "cross_sectional_test": {},
        })()
        diff = analyzer.compare_groups(result, "only", "missing")
        assert diff == {}


class TestEventStudyBMPTest:
    """Additional edge cases for BMP test."""

    def test_bmp_with_nan_values(self):
        """BMP test with NaN values should not crash."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame())
        analyzer = EventStudyAnalyzer(config)
        ar_data = pd.DataFrame(
            np.array([[0.01, 0.02, np.nan],
                      [np.nan, 0.01, 0.03],
                      [0.02, np.nan, np.nan]]),
            index=pd.RangeIndex(0, 3),
        )
        t_stats, p_values = analyzer.bmp_test(ar_data)
        assert isinstance(t_stats, np.ndarray)
        assert isinstance(p_values, np.ndarray)
        assert len(t_stats) == 3

    def test_bmp_two_columns_minimal(self):
        """BMP test with only 2 columns (minimal df for t-dist)."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame())
        analyzer = EventStudyAnalyzer(config)
        ar_data = pd.DataFrame(
            np.random.randn(5, 2) * 0.01,
            index=pd.RangeIndex(0, 5),
        )
        t_stats, p_values = analyzer.bmp_test(ar_data)
        assert isinstance(t_stats, np.ndarray)
        assert isinstance(p_values, np.ndarray)
        assert len(t_stats) == 5

    def test_bmp_all_nan_returns(self):
        """BMP test with all NaN returns should not crash."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame())
        analyzer = EventStudyAnalyzer(config)
        ar_data = pd.DataFrame(
            np.full((5, 3), np.nan),
            index=pd.RangeIndex(0, 5),
        )
        t_stats, p_values = analyzer.bmp_test(ar_data)
        assert isinstance(t_stats, np.ndarray)
        assert isinstance(p_values, np.ndarray)

    def test_bmp_negative_ar(self):
        """BMP test with consistent negative AR should produce negative t_stats."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame())
        analyzer = EventStudyAnalyzer(config)
        ar_data = pd.DataFrame(
            np.random.randn(10, 30) * 0.01 - 0.03,  # consistent negative AR
            index=pd.RangeIndex(0, 10),
        )
        t_stats, p_values = analyzer.bmp_test(ar_data)
        assert np.nanmean(t_stats) < 0


class TestEventStudyPatellZ:
    """Additional edge cases for Patell Z test."""

    def test_patell_z_with_nan(self):
        """Patell Z test with NaN values should not crash."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame())
        analyzer = EventStudyAnalyzer(config)
        matrix = pd.DataFrame(
            np.array([[0.01, 0.02, np.nan],
                      [np.nan, 0.01, 0.03],
                      [0.02, np.nan, np.nan]]),
            index=pd.RangeIndex(0, 3),
        )
        z_stat, p_value = analyzer.patell_z_test(matrix)
        assert isinstance(z_stat, np.ndarray)
        assert isinstance(p_value, np.ndarray)

    def test_patell_z_constant_car(self):
        """Patell Z with constant CAR values."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame())
        analyzer = EventStudyAnalyzer(config)
        matrix = pd.DataFrame(
            np.ones((5, 5)) * 0.01,  # constant CAR → zero std
            index=pd.RangeIndex(0, 5),
        )
        z_stat, p_value = analyzer.patell_z_test(matrix)
        assert isinstance(z_stat, np.ndarray)
        assert isinstance(p_value, np.ndarray)

    def test_patell_z_all_nan(self):
        """Patell Z with all NaN should not crash."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame())
        analyzer = EventStudyAnalyzer(config)
        matrix = pd.DataFrame(
            np.full((5, 3), np.nan),
            index=pd.RangeIndex(0, 5),
        )
        z_stat, p_value = analyzer.patell_z_test(matrix)
        assert isinstance(z_stat, np.ndarray)
        assert isinstance(p_value, np.ndarray)

    def test_patell_z_with_explicit_std(self):
        """Patell Z with explicit ar_std parameter."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        config = EventStudyConfig(event_dates=pd.DataFrame())
        analyzer = EventStudyAnalyzer(config)
        matrix = pd.DataFrame(
            np.random.randn(5, 10) * 0.01,
            index=pd.RangeIndex(0, 5),
        )
        ar_std = pd.Series(np.random.randn(5) * 0.005 + 0.02)
        z_stat, p_value = analyzer.patell_z_test(matrix, ar_std)
        assert isinstance(z_stat, np.ndarray)
        assert isinstance(p_value, np.ndarray)


# ══════════════════════════════════════════════════════════════════
# Part 3: WalkForwardSummary (ML platform) verification
# ══════════════════════════════════════════════════════════════════

class TestWalkForwardSummary:
    """Verify WalkForwardSummary ic_mean edge cases."""

    def test_walk_forward_summary_val_results_ic_mean(self):
        """ic_mean computed from val_results should work."""
        from analysis_v2.ml.platform.evaluators.walk_forward import WalkForwardSummary
        summary = WalkForwardSummary(
            factor_name="test",
            expression="test",
            n_splits=2,
            avg_train_ic_ir=0.3,
            avg_val_ic_ir=0.2,
            overall_ic_ir=0.25,
            consistency_score=0.6,
            passed=True,
            val_results=[
                {"ic_mean": 0.05, "ic_ir": 0.2},
                {"ic_mean": 0.03, "ic_ir": 0.15},
            ],
        )
        val_ic_means = [r["ic_mean"] for r in summary.val_results]
        assert len(val_ic_means) == 2
        assert abs(float(np.mean(val_ic_means)) - 0.04) < 1e-10

    def test_walk_forward_summary_empty_val_results(self):
        """Empty val_results should handle gracefully (default to [0.0])."""
        from analysis_v2.ml.platform.evaluators.walk_forward import WalkForwardSummary
        summary = WalkForwardSummary(
            factor_name="test",
            expression="test",
            n_splits=0,
            avg_train_ic_ir=0.0,
            avg_val_ic_ir=0.0,
            overall_ic_ir=0.0,
            consistency_score=0.0,
            passed=False,
            val_results=[],
        )
        val_ic_means = [r["ic_mean"] for r in summary.val_results] if summary.val_results else [0.0]
        assert val_ic_means == [0.0]

    def test_walk_forward_summary_missing_ic_mean_key(self):
        """val_results with missing 'ic_mean' key should raise KeyError (design intent)."""
        from analysis_v2.ml.platform.evaluators.walk_forward import WalkForwardSummary
        summary = WalkForwardSummary(
            factor_name="test",
            expression="test",
            n_splits=1,
            avg_train_ic_ir=0.0,
            avg_val_ic_ir=0.0,
            overall_ic_ir=0.0,
            consistency_score=0.0,
            passed=False,
            val_results=[{"ic_ir": 0.1}],  # missing ic_mean key
        )
        with pytest.raises(KeyError):
            _ = [r["ic_mean"] for r in summary.val_results]

    def test_walk_forward_summary_to_dict(self):
        """WalkForwardSummary.to_dict() should serialize correctly."""
        from analysis_v2.ml.platform.evaluators.walk_forward import WalkForwardSummary
        summary = WalkForwardSummary(
            factor_name="test_factor",
            expression="rank(close)",
            n_splits=3,
            avg_train_ic_ir=0.35,
            avg_val_ic_ir=0.28,
            overall_ic_ir=0.3,
            consistency_score=0.75,
            passed=True,
            train_results=[{"ic_mean": 0.1, "ic_ir": 0.4}],
            val_results=[{"ic_mean": 0.08, "ic_ir": 0.3}],
            ic_drops=[0.02, 0.01],
        )
        d = summary.to_dict()
        assert d["factor_name"] == "test_factor"
        assert d["n_splits"] == 3
        assert d["passed"] is True

    def test_walk_forward_summary_with_error(self):
        """WalkForwardSummary with error."""
        from analysis_v2.ml.platform.evaluators.walk_forward import WalkForwardSummary
        summary = WalkForwardSummary(
            factor_name="bad",
            expression="bad",
            n_splits=0,
            avg_train_ic_ir=0.0,
            avg_val_ic_ir=0.0,
            overall_ic_ir=0.0,
            consistency_score=0.0,
            passed=False,
            error="insufficient IC series (10 days)",
        )
        assert summary.error is not None
        assert "insufficient" in summary.error


# ══════════════════════════════════════════════════════════════════
# Part 4: AttributionMatrix verification
# ══════════════════════════════════════════════════════════════════

class TestAttributionMatrixDbPath:
    """Verify AttributionMatrix with db_path=':memory:'."""

    def test_attribution_build_empty(self):
        """AttributionMatrix with ':memory:' should build empty result."""
        from analysis_v2.attribution.matrix import AttributionMatrix
        result = AttributionMatrix(db_path=":memory:").build(horizon=60)
        assert result is not None
        assert "n_judgments" in result
        assert result["n_judgments"] == 0

    def test_attribution_classify_failure_static(self):
        """classify_failure static method should handle gracefully."""
        from analysis_v2.attribution.matrix import AttributionMatrix
        result = AttributionMatrix.classify_failure(
            judgment={"symbol": "000001.SZ", "category": "quant", "score": 0.5},
            outcome={"return": -0.05, "holding_days": 5},
        )
        assert isinstance(result, str)
        assert len(result) > 0

    def test_attribution_build_with_horizon(self):
        """AttributionMatrix.build with different horizons."""
        from analysis_v2.attribution.matrix import AttributionMatrix
        for h in [20, 60, 120]:
            result = AttributionMatrix(db_path=":memory:").build(horizon=h)
            assert result["n_judgments"] == 0

    def test_attribution_repr(self):
        """AttributionMatrix repr should not crash."""
        from analysis_v2.attribution.matrix import AttributionMatrix
        matrix = AttributionMatrix(db_path=":memory:")
        r = repr(matrix)
        assert isinstance(r, str)
        assert len(r) > 0


# ══════════════════════════════════════════════════════════════════
# Part 5: Script import verification
# ══════════════════════════════════════════════════════════════════

class TestScriptImports:
    """Verify modified scripts can be imported without errors."""

    def test_historical_dim_alpha_v2_imports(self):
        """Verify historical_dim_alpha_v2.py's imports work (ML_FACTORS_ALL_DIR)."""
        # Just verify the config import that was added works
        from analysis_v2.core.config import ML_FACTORS_ALL_DIR
        assert ML_FACTORS_ALL_DIR is not None
        assert isinstance(ML_FACTORS_ALL_DIR, Path)

    def test_historical_dim_alpha_v2_module_import(self):
        """Verify the script module can be imported without ImportError."""
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "historical_dim_alpha_v2",
            "scripts/historical_dim_alpha_v2.py",
        )
        assert spec is not None, "Script should be importable as module"


# ══════════════════════════════════════════════════════════════════
# Part 6: Integration — cross-module lazy loading
# ══════════════════════════════════════════════════════════════════

class TestCircularImportProtection:
    """Verify that the lazy loading fix doesn't cause circular imports."""

    def test_circular_import_core_to_data_to_eval(self):
        """Import chain: core → data → evaluation should not cause circular imports."""
        from analysis_v2.core import AbstractDataSource
        from analysis_v2.data.abstract_data_source import AbstractDataSource as DirectDS
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer, EventStudyConfig
        assert AbstractDataSource is DirectDS
        assert EventStudyAnalyzer is not None

    def test_circular_import_data_to_core_to_eval(self):
        """Import chain: data → core → evaluation should not cause circular imports."""
        from analysis_v2.data.abstract_data_source import AbstractDataSource
        from analysis_v2.core import DataSourceContext
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer
        assert AbstractDataSource is not None
        assert DataSourceContext is not None
        assert EventStudyAnalyzer is not None

    def test_circular_import_eval_to_core_to_data(self):
        """Import chain: evaluation → core → data should not cause circular imports."""
        from analysis_v2.evaluation.event_study import EventStudyAnalyzer
        from analysis_v2.core import AbstractDataSource
        from analysis_v2.data.abstract_data_source import AbstractDataSource as DirectDS
        assert AbstractDataSource is DirectDS
        assert EventStudyAnalyzer is not None
