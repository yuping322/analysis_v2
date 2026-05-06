"""Smoke tests for visualization module."""
import pytest

from analysis_v2.visualization.charts import (
    plot_correlation_heatmap, plot_equity_curve, plot_ic_timeseries,
    plot_ic_decay, plot_factor_radar, plot_group_returns,
    plot_rolling_metrics, plot_ic_distribution,
)
from analysis_v2.visualization.reports import (
    FactorTearSheet, generate_comparison_report,
)


def test_plot_ic_timeseries_imports():
    assert callable(plot_ic_timeseries)


def test_plot_equity_curve_imports():
    assert callable(plot_equity_curve)


def test_plot_correlation_heatmap_imports():
    assert callable(plot_correlation_heatmap)


def test_plot_ic_decay_imports():
    assert callable(plot_ic_decay)


def test_plot_factor_radar_imports():
    assert callable(plot_factor_radar)


def test_plot_group_returns_imports():
    assert callable(plot_group_returns)


def test_plot_rolling_metrics_imports():
    assert callable(plot_rolling_metrics)


def test_plot_ic_distribution_imports():
    assert callable(plot_ic_distribution)


def test_factor_tear_sheet_imports():
    assert FactorTearSheet is not None


def test_generate_comparison_report_imports():
    assert callable(generate_comparison_report)
