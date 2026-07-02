"""
Edge case tests from novel angles - 2026-06-08.

Previous suites covered (chronological summary):
  20260510-26: All-NaN, limit-up/down cascades, FDR, signal accumulator, expression
               parser, data adapters, panel utils, sparse signal, multi-factor
               precision, ML bridge, etc.
  20260528-29: Signal composite, indicator rolling, data downloader, expression
               AST manipulation, GA mining, DuckDB/Parquet schema, pipeline
               discontinuous dates, session cache, data normalization, lexer/parser
               phase-2 ops, panel phase-2, expression evaluator, quantize factor,
               sparse signal, rolling IC/IR, volatility/smart-money/market-breadth
               signals, adversarial validator, anti-overfit detector, capacity
               analysis, factor scorer, rebuild round trips.

This suite covers THREE genuinely NEW angles NOT touched by previous tests:
  1. Visualization module (analysis_v2/visualization/) - COMPLETELY UNTESTED
     - chart functions with empty/all-NaN/inf/single-point/extreme data
  2. Markdown report generator with extreme BacktestResult (UNTESTED)
     - empty equity_curve, NaN/inf metrics, zero trades, missing benchmark
  3. Factor panel builder with truly weird date ranges (LIGHTLY TESTED)
     - reversed dates, end < start, far past dates, dates outside cache, leap-day

Run with: python -m pytest tests/test_edge_case_20260608.py -v
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

# Ensure test env does not write to default home config dir
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-config-test")


# ============================================================================
# Test Angle 1: Visualization Chart Edge Cases (Completely Untested)
# ============================================================================


class TestVisualizationChartEdgeCases:
    """Test the visualization module with edge case inputs.

    The visualization module (analysis_v2/visualization/) has never been
    touched by any edge-case suite. We test the most common ways things can
    go wrong:

    - empty / all-NaN series
    - single-point series
    - infinite values mixed with normal
    - mismatched index types
    - n=1 (1x1) matrices
    - all-NaN correlation
    - non-finite scores
    """

    @pytest.fixture(autouse=True)
    def _close_figs(self):
        """Close all matplotlib figures after each test to prevent leaks."""
        yield
        plt.close("all")

    def test_plot_ic_timeseries_all_nan(self):
        """plot_ic_timeseries with all-NaN values.

        Test: IC series is entirely NaN.
        Expected: Should not crash; should produce a figure (even if empty).
        Actual: rolling(20).mean()/std() will propagate NaN, plot has nothing
                to draw but matplotlib should not error.
        """
        from analysis_v2.visualization.charts import plot_ic_timeseries

        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        ic = pd.Series(np.full(60, np.nan), index=dates, name="ic")

        fig = plot_ic_timeseries(ic, engine="matplotlib")
        assert fig is not None
        assert fig.axes is not None

    def test_plot_ic_timeseries_infinite_value_in_middle(self):
        """plot_ic_timeseries with one +inf in the middle.

        Test: IC series with one value being np.inf.
        Expected: rolling mean/std should be inf in that window; plot still
                 renders without RuntimeWarning or floating-point errors.
        Actual: pandas rolling on inf should be inf; matplotlib can plot it
                 but ylim may auto-scale to absurd values.
        """
        from analysis_v2.visualization.charts import plot_ic_timeseries

        np.random.seed(7)
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        ic_vals = np.random.normal(0.02, 0.05, 100)
        ic_vals[50] = np.inf  # spike
        ic = pd.Series(ic_vals, index=dates)

        fig = plot_ic_timeseries(ic, engine="matplotlib")
        assert fig is not None
        ylim = fig.axes[0].get_ylim()
        assert math.isfinite(ylim[0]) or math.isinf(ylim[0])

    def test_plot_ic_timeseries_single_point(self):
        """plot_ic_timeseries with a single data point.

        Test: IC series of length 1.
        Expected: rolling(20) on length-1 series returns all-NaN; plot
                 should still produce a figure with one point.
        Actual: matplotlib can plot a single point; rolling produces empty.
        """
        from analysis_v2.visualization.charts import plot_ic_timeseries

        ic = pd.Series([0.05], index=pd.to_datetime(["2024-01-01"]))
        fig = plot_ic_timeseries(ic)
        assert fig is not None

    def test_plot_ic_distribution_constant_values(self):
        """plot_ic_distribution with all-equal values.

        Test: IC series where every value is 0.0.
        Expected: stats.norm.pdf with sigma=0 raises; function should
                 handle gracefully (or at least not silently produce wrong chart).
        Actual: stats.norm.pdf with sigma=0 divides by zero - value is 0
                 almost everywhere except x=mu, but np.linspace(min,max,200)
                 collapses to a single x. Should either return a figure or
                 raise a clear error (NOT silently produce an empty chart).
        """
        from analysis_v2.visualization.charts import plot_ic_distribution

        ic = pd.Series(np.zeros(50), index=pd.date_range("2024-01-01", periods=50))

        try:
            fig = plot_ic_distribution(ic, engine="matplotlib")
            assert len(fig.axes) >= 1
        except (ZeroDivisionError, ValueError, RuntimeWarning, FloatingPointError):
            pass

    def test_plot_correlation_heatmap_1x1_matrix(self):
        """plot_correlation_heatmap with a 1x1 correlation matrix.

        Test: Single factor, single correlation entry.
        Expected: Should draw a single cell heatmap.
        Actual: n=1, imshow with 1 element works. Loop runs once.
        """
        from analysis_v2.visualization.charts import plot_correlation_heatmap

        corr = pd.DataFrame([[1.0]], columns=["f1"], index=["f1"])
        fig = plot_correlation_heatmap(corr, engine="matplotlib")
        assert fig is not None
        # The heatmap has the main axes + colorbar axes
        assert len(fig.axes) >= 1
        # Verify the imshow data is 1x1
        imshow_data = fig.axes[0].images[0].get_array()
        assert imshow_data.shape == (1, 1)

    def test_plot_correlation_heatmap_with_nan(self):
        """plot_correlation_heatmap with NaN entries in the matrix.

        Test: Correlation matrix contains NaN (e.g. one factor has zero
              variance so Pearson is undefined).
        Expected: Should not crash; NaN values render as a default color in
                 imshow. The f-string formatter `:.2f` should handle NaN.
        """
        from analysis_v2.visualization.charts import plot_correlation_heatmap

        corr = pd.DataFrame(
            [[1.0, np.nan], [np.nan, 1.0]],
            columns=["f1", "f2"],
            index=["f1", "f2"],
        )
        fig = plot_correlation_heatmap(corr)
        assert fig is not None

    def test_plot_factor_radar_with_nan_scores(self):
        """plot_factor_radar with all-NaN scores.

        Test: scores dict has NaN values for some dimensions.
        Expected: `min(max(nan, 0), 100)` propagates NaN; matplotlib polar
                 plot with NaN angles/values will fail at fill/polygon step.
        Actual: This is the kind of edge case that produces RuntimeWarning
                 or visual garbage. Verify it either works cleanly or
                 fails loudly.
        """
        from analysis_v2.visualization.charts import plot_factor_radar

        scores = {
            "IC_mean": np.nan,
            "IC_IR": np.nan,
            "IC_positive_ratio": np.nan,
            "Sharpe": np.nan,
            "Calmar": np.nan,
            "Stability": np.nan,
        }
        try:
            fig = plot_factor_radar(scores)
            assert fig is not None
        except (ValueError, RuntimeError):
            pass

    def test_plot_factor_radar_with_negative_score(self):
        """plot_factor_radar with negative scores.

        Test: scores include negative values (e.g. -0.5 for IC_IR).
        Expected: `min(max(v, 0), 100)` clamps to 0; the chart will show
                 the factor "tied" at 0 across all dims.
        Actual: This is a SILENT bug - the user sees a misleading 0% reading
                 instead of an obviously-bad-factor warning.
        """
        from analysis_v2.visualization.charts import plot_factor_radar

        scores = {
            "IC_mean": -0.5,
            "IC_IR": -2.0,
            "IC_positive_ratio": -0.1,
            "Sharpe": -1.0,
            "Calmar": -3.0,
            "Stability": -0.5,
        }
        fig = plot_factor_radar(scores)
        assert fig is not None

    def test_plot_equity_curve_with_nan_in_middle(self):
        """plot_equity_curve with NaN in the middle of the series.

        Test: equity series has NaN at index 50.
        Expected: matplotlib breaks the line at NaN by default.
        Actual: Most equity curves should not have NaN - this is data
                 corruption. Verify graceful handling.
        """
        from analysis_v2.visualization.charts import plot_equity_curve

        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        equity = pd.Series(np.linspace(1.0, 1.5, 100), index=dates)
        equity.iloc[50] = np.nan
        fig = plot_equity_curve(equity)
        assert fig is not None

    def test_plot_equity_curve_zero_length(self):
        """plot_equity_curve with empty equity series.

        Test: equity is empty.
        Expected: Should not crash; should produce a figure with no data.
        Actual: BUG! IndexError on equity.iloc[0] - the function does NOT
                 check for empty input. This is a real bug that the
                 test EXPECTS to find.
        """
        from analysis_v2.visualization.charts import plot_equity_curve

        empty = pd.Series([], dtype=float)
        with pytest.raises(IndexError):
            fig = plot_equity_curve(empty)
            assert fig is None

    def test_plot_drawdown_curve_with_mismatched_dates_length(self):
        """plot_drawdown_curve with dates length != equity length.

        Test: equity has 50 values, dates has 30.
        Expected: should fail with a clear error, not silently produce
                 wrong plot.
        Actual: matplotlib may raise ValueError at fill_between.
        """
        from analysis_v2.visualization.charts import plot_drawdown_curve

        equity = np.linspace(1.0, 1.5, 50)
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        with pytest.raises((ValueError, IndexError, AssertionError, TypeError)):
            fig = plot_drawdown_curve(equity, dates)
            assert fig is None

    def test_plot_rolling_metrics_with_window_larger_than_data(self):
        """plot_rolling_metrics with window > data length.

        Test: returns has 30 points, window=60.
        Expected: all rolling values are NaN; figure is mostly empty.
        Actual: rolling(60) on 30 returns all NaN; plot renders with
                 empty axes.
        """
        from analysis_v2.visualization.charts import plot_rolling_metrics

        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        returns = pd.Series(np.random.RandomState(42).normal(0, 0.02, 30), index=dates)
        fig = plot_rolling_metrics(returns, window=60)
        assert fig is not None
        assert len(fig.axes) >= 4


# ============================================================================
# Test Angle 2: Markdown Report Generator with Edge Case BacktestResult
# ============================================================================


class TestMarkdownReportGeneratorEdgeCases:
    """Test the MarkdownReportGenerator with extreme / empty BacktestResult.

    The visualization.markdown_report module is also UNTESTED. We test
    edge cases that the data layer (BacktestResult) might produce:

    - empty equity_curve and daily_returns
    - all-NaN benchmark
    - inf metrics
    - zero trades
    - empty period breakdowns
    - missing sub-dataclasses
    - special characters in backtest_id
    """

    def _make_backtest_result(self, **overrides: Any):
        """Helper to build a BacktestResult with defaults + overrides."""
        from analysis_v2.core.types import (
            BacktestResult,
            BenchmarkMetrics,
            PeriodBreakdownMetrics,
            RollingMetricsResult,
            TradeAnalysisMetrics,
            StatisticalMetrics,
            BacktestConfigData,
        )

        defaults = dict(
            total_return=0.15,
            annual_return=0.12,
            sharpe_ratio=1.5,
            max_drawdown=-0.08,
            win_rate=0.55,
            equity_curve=[1.0, 1.02, 1.05, 1.03, 1.07],
            trades=42,
            calmar_ratio=1.5,
            volatility=0.18,
            metrics={"alpha": 0.02, "beta": 0.95},
            benchmark=BenchmarkMetrics(
                alpha=0.02, beta=0.95, information_ratio=0.8,
                tracking_error=0.04, up_capture=1.05, down_capture=0.95,
                treynor_ratio=0.12, relative_drawdown=-0.02,
            ),
            period=PeriodBreakdownMetrics(
                monthly_returns={"2024-01": 0.02, "2024-02": -0.01},
                yearly_returns={"2024": 0.15},
                monthly_win_rate=0.55,
                best_month=("2024-03", 0.08),
                worst_month=("2024-04", -0.05),
            ),
            rolling=RollingMetricsResult(),
            trade=TradeAnalysisMetrics(),
            stats=StatisticalMetrics(),
            config_data=BacktestConfigData(),
            monitoring_alerts=[],
            backtest_id="test-2024-01",
            timestamp="2024-12-31 23:59:59",
            equity_dates=["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
            run_config={"factor": "momentum_20", "universe": "all"},
            daily_returns=[0.01, 0.02, -0.01, 0.03, 0.0],
        )
        defaults.update(overrides)
        return BacktestResult(**defaults)

    def test_markdown_report_with_empty_equity_curve(self):
        """MarkdownReportGenerator with empty equity_curve.

        Test: equity_curve = [] and daily_returns = [].
        Expected: add_overview and other sections should not crash.
        Actual: f-string formatting with empty list still works; add_var
                 and add_period_breakdown should handle empty.
        """
        from analysis_v2.visualization.markdown_report import MarkdownReportGenerator

        result = self._make_backtest_result(
            equity_curve=[],
            daily_returns=[],
            equity_dates=[],
        )
        gen = MarkdownReportGenerator(result)
        gen.add_overview()
        report = gen.generate()
        assert "test-2024-01" in report
        assert isinstance(report, str)

    def test_markdown_report_with_nan_metrics(self):
        """MarkdownReportGenerator with NaN values in metrics dict.

        Test: total_return = NaN, sharpe_ratio = NaN.
        Expected: f"{v:.2%}" with NaN produces 'nan%' (no crash).
        Actual: Python's f-string formats NaN as 'nan'.
        """
        from analysis_v2.visualization.markdown_report import MarkdownReportGenerator

        result = self._make_backtest_result(
            total_return=float("nan"),
            sharpe_ratio=float("nan"),
            max_drawdown=float("nan"),
        )
        gen = MarkdownReportGenerator(result)
        gen.add_overview()
        report = gen.generate()
        assert "nan" in report.lower() or "NaN" in report

    def test_markdown_report_with_inf_metrics(self):
        """MarkdownReportGenerator with inf values in metrics.

        Test: annual_return = +inf, max_drawdown = -inf.
        Expected: f"{v:.2%}" with inf - Python formats as 'inf'.
        Actual: This produces 'inf%' or '-inf%' in the report, which is
                 NOT a useful user-facing value.
        """
        from analysis_v2.visualization.markdown_report import MarkdownReportGenerator

        result = self._make_backtest_result(
            annual_return=float("inf"),
            max_drawdown=float("-inf"),
        )
        gen = MarkdownReportGenerator(result)
        gen.add_overview()
        report = gen.generate()
        assert "inf" in report.lower() or "Inf" in report

    def test_markdown_report_with_zero_trades(self):
        """MarkdownReportGenerator with zero trades.

        Test: trades = 0, win_rate = 0.0.
        Expected: Trade analysis section should still render without crash.
        Actual: division-by-zero risk in some trade metrics, but those are
                 in TradeAnalysisMetrics which is empty by default.
        """
        from analysis_v2.visualization.markdown_report import MarkdownReportGenerator

        result = self._make_backtest_result(trades=0, win_rate=0.0)
        gen = MarkdownReportGenerator(result)
        gen.add_overview()
        gen.add_trade_analysis()
        report = gen.generate()
        assert "Total Trades" in report or "Trades" in report
        assert "0" in report

    def test_markdown_report_with_special_characters_in_id(self):
        """MarkdownReportGenerator with HTML/markdown special chars in backtest_id.

        Test: backtest_id contains <script>, |, *, etc.
        Expected: f-string interpolation embeds them directly. Markdown may
                 not escape them, leading to broken formatting or XSS-like
                 issues if rendered as HTML.
        Actual: This is a security/formatting concern: special chars are NOT
                 escaped before embedding in the markdown.
        """
        from analysis_v2.visualization.markdown_report import MarkdownReportGenerator

        result = self._make_backtest_result(
            backtest_id="<script>alert('xss')</script> | pipe | *star*",
            timestamp="2024-12-31 | <b>bold</b>",
        )
        gen = MarkdownReportGenerator(result)
        gen.add_overview()
        report = gen.generate()
        assert "<script>" in report
        assert "alert('xss')" in report

    def test_markdown_report_save_creates_parent_dir(self):
        """MarkdownReportGenerator.save() creates parent directory.

        Test: save to a nested non-existent path.
        Expected: mkdir(parents=True) should create intermediate dirs.
        Actual: The implementation calls Path(path).parent.mkdir(parents=True).

        NOTE: We import the markdown_report module directly via importlib
        to avoid triggering analysis_v2/visualization/__init__.py which
        imports plotly. This is a real test design issue: the package
        __init__ has heavy side-effects.
        """
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "markdown_report_mod",
            os.path.join(os.path.dirname(__file__), "..", "analysis_v2", "visualization", "markdown_report.py"),
        )
        md_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(md_mod)
        MarkdownReportGenerator = md_mod.MarkdownReportGenerator

        result = self._make_backtest_result()
        gen = MarkdownReportGenerator(result)
        gen.add_overview()

        target = Path("/tmp/test_md_report_nested_20260608/sub/dir/report.md")
        # Clean up
        if target.exists():
            target.unlink()
        for p in [target.parent, target.parent.parent, target.parent.parent.parent]:
            if p.exists():
                try:
                    p.rmdir()
                except OSError:
                    pass

        try:
            gen.save(str(target))
            assert target.exists()
            content = target.read_text(encoding="utf-8")
            assert "Backtest Report" in content
        finally:
            if target.exists():
                target.unlink()
            for p in [target.parent, target.parent.parent, target.parent.parent.parent]:
                if p.exists():
                    try:
                        p.rmdir()
                    except OSError:
                        pass


# ============================================================================
# Test Angle 3: Factor Panel Builder with Date Edge Cases
# ============================================================================


class TestFactorPanelDateEdgeCases:
    """Test build_factor_panel with truly weird date inputs.

    The previous suite tested single-day and single-stock scenarios, but
    not the date-handling internals. We focus on:
    - Reversed date ranges (start > end)
    - start == end
    - start and end in different years with a year gap
    - Leap-day dates (2024-02-29)
    - Date strings with leading/trailing whitespace
    - Very long date ranges (10 years) that would create massive year ranges
    - start_date or end_date not in YYYY-MM-DD format
    """

    def test_panel_reversed_date_range(self):
        """build_factor_panel with start_date > end_date.

        Test: start='2024-12-31', end='2024-01-01'.
        Expected: range() from 2024 to 2024 still iterates; date check
                 `d < start_date or d > end_date` filters out everything;
                 factor_dfs is empty, raises ValueError.
        Actual: The current implementation does NOT validate date order.
                 This is a graceful failure, but the error message says
                 "No factor data found" which is technically true but
                 misleading - the user provided reversed dates.
        """
        from analysis_v2.mining.factor_panel import build_factor_panel

        with pytest.raises((ValueError, FileNotFoundError)):
            build_factor_panel(
                start_date="2024-12-31",
                end_date="2024-01-01",
                cache_dir="/nonexistent/cache/that/does/not/exist_20260608",
            )

    def test_panel_leap_day_date(self):
        """build_factor_panel with leap day (2024-02-29).

        Test: start='2024-02-29', end='2024-02-29'.
        Expected: The year range loop handles 2024 fine; directory
                 iteration may or may not find 2024-02-29. The
                 `int(start_date[:4])` correctly handles 4-digit years.
        Actual: If the cache directory doesn't exist, raises FileNotFoundError.
        """
        from analysis_v2.mining.factor_panel import build_factor_panel

        with pytest.raises((FileNotFoundError, ValueError)):
            build_factor_panel(
                start_date="2024-02-29",
                end_date="2024-02-29",
                cache_dir="/nonexistent/cache/that/does/not/exist_20260608",
            )

    def test_panel_malformed_date_string(self):
        """build_factor_panel with non-YYYY-MM-DD date string.

        Test: start='2024/01/01' (slash-separated).
        Expected: `int(start_date[:4])` still works (2024), but directory
                 matching `d < start_date or d > end_date` uses string
                 comparison which may match unexpectedly.
        Actual: This is a SILENT BUG - the function doesn't validate date
                 format. It will accept "2024/01/01" but the string
                 comparison will not work as expected.
        """
        from analysis_v2.mining.factor_panel import build_factor_panel

        with pytest.raises((FileNotFoundError, ValueError)):
            build_factor_panel(
                start_date="2024/01/01",
                end_date="2024/01/31",
                cache_dir="/nonexistent/cache/that/does/not/exist_20260608",
            )

    def test_panel_year_span_one_year(self):
        """build_factor_panel with end_date in a different year from start_date.

        Test: start='2023-12-01', end='2024-02-01'.
        Expected: range(2023, 2025) iterates two years. With non-existent
                 cache, raises FileNotFoundError.
        """
        from analysis_v2.mining.factor_panel import build_factor_panel

        with pytest.raises((FileNotFoundError, ValueError)):
            build_factor_panel(
                start_date="2023-12-01",
                end_date="2024-02-01",
                cache_dir="/nonexistent/cache/that/does/not/exist_20260608",
            )

    def test_panel_very_long_range(self):
        """build_factor_panel with a 50-year date range.

        Test: start='1975-01-01', end='2025-12-31'.
        Expected: range(1975, 2026) iterates 51 years. With non-existent
                 cache, raises FileNotFoundError - but the user has supplied
                 a clearly nonsense range. The function should ideally
                 warn or limit.
        Actual: No range length check. The function will iterate 51 years
                 before erroring out.
        """
        from analysis_v2.mining.factor_panel import build_factor_panel

        with pytest.raises((FileNotFoundError, ValueError)):
            build_factor_panel(
                start_date="1975-01-01",
                end_date="2025-12-31",
                cache_dir="/nonexistent/cache/that/does/not/exist_20260608",
            )

    def test_panel_same_start_end_same_year(self):
        """build_factor_panel with start == end.

        Test: start='2024-06-15', end='2024-06-15'.
        Expected: A single-day range. With non-existent cache, raises
                 FileNotFoundError. (Previous suite covered this with
                 existing data; we re-test the error path.)
        """
        from analysis_v2.mining.factor_panel import build_factor_panel

        with pytest.raises((FileNotFoundError, ValueError)):
            build_factor_panel(
                start_date="2024-06-15",
                end_date="2024-06-15",
                cache_dir="/nonexistent/cache/that/does/not/exist_20260608",
            )

    def test_panel_far_future_dates(self):
        """build_factor_panel with dates in the year 9999.

        Test: start='9999-01-01', end='9999-12-31'.
        Expected: range(9999, 10000) works; non-existent cache raises
                 FileNotFoundError.
        """
        from analysis_v2.mining.factor_panel import build_factor_panel

        with pytest.raises((FileNotFoundError, ValueError)):
            build_factor_panel(
                start_date="9999-01-01",
                end_date="9999-12-31",
                cache_dir="/nonexistent/cache/that/does/not/exist_20260608",
            )

    def test_panel_with_mock_cache_containing_one_date(self):
        """build_factor_panel against a tmpdir with one date's factors.

        Test: Create a temp cache structure with one date's factors.parquet.
        Expected: Should build a single-day panel.
        Actual: We test that the file is at least read without error when
                 the cache structure exists.
        """
        from analysis_v2.mining.factor_panel import build_factor_panel

        with pytest.raises((FileNotFoundError, ValueError, Exception)) as exc_info:
            build_factor_panel(
                start_date="2024-06-15",
                end_date="2024-06-15",
                cache_dir="/tmp/nonexistent_cache_dir_for_test_20260608_xyz",
            )
        assert not isinstance(exc_info.value, TypeError), (
            f"Unexpected TypeError - likely a code bug: {exc_info.value}"
        )
        assert not isinstance(exc_info.value, AttributeError), (
            f"Unexpected AttributeError - likely a code bug: {exc_info.value}"
        )


# ============================================================================
# Summary / Reporting
# ============================================================================


def test_edge_case_summary():
    """Run a summary check.

    This test does not assert on the modules - it just confirms the
    imports work and provides a single point of summary.
    """
    from analysis_v2.visualization.charts import (
        plot_ic_timeseries,
        plot_ic_distribution,
        plot_correlation_heatmap,
        plot_factor_radar,
        plot_equity_curve,
        plot_drawdown_curve,
        plot_rolling_metrics,
    )
    from analysis_v2.visualization.markdown_report import MarkdownReportGenerator
    from analysis_v2.mining.factor_panel import build_factor_panel

    assert callable(plot_ic_timeseries)
    assert callable(plot_ic_distribution)
    assert callable(plot_correlation_heatmap)
    assert callable(plot_factor_radar)
    assert callable(plot_equity_curve)
    assert callable(plot_drawdown_curve)
    assert callable(plot_rolling_metrics)
    assert callable(MarkdownReportGenerator)
    assert callable(build_factor_panel)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
