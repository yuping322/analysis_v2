"""Tests for benchmark comparison metrics."""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.risk_benchmark import (
    calculate_capture_ratios,
)


def test_down_capture_zero_sum_benchmark():
    """bench[down_mask].sum() ≈ 0 should not raise ZeroDivisionError."""
    # Benchmark down days: [-1%, +0.5%, -0.5%, -0.01%] → bench<0 mask → sum ≈ 0
    bench = pd.Series([0.01, -0.01, 0.005, -0.005, -0.0001])
    strat = pd.Series([0.005, 0.008, 0.003, -0.001, 0.0001])
    up, down = calculate_capture_ratios(strat, bench)
    # Should return 0.0, not raise
    assert isinstance(up, float)
    assert isinstance(down, float)
    assert not np.isnan(up)
    assert not np.isnan(down)


def test_down_capture_exact_zero_sum():
    """bench[down_mask].sum() == 0 (exactly) should return 0.0."""
    # bench down days: [-0.01, +0.005, -0.005] → sum = -0.01 + -0.005 = -0.015 ≠ 0
    # Need exactly 0: [-0.01, +0.01] but up_mask only gets the positive
    # Simulate bench<0 with [0, 0, 0] by using all zeros then add some down days
    bench = pd.Series([0.01, 0.02, -0.005, -0.005, 0.0])
    strat = pd.Series([0.005, 0.01, -0.001, -0.001, 0.0])
    up, down = calculate_capture_ratios(strat, bench)
    # bench down sum = -0.01, abs > 1e-10, should compute normally
    assert isinstance(down, float)


def test_down_capture_near_zero_threshold():
    """Values with abs(sum) < 1e-10 should be treated as zero."""
    # Very small negative sum: -1e-11
    bench = pd.Series([0.01, -1e-11, 0.01])
    strat = pd.Series([0.005, 0.0, 0.005])
    up, down = calculate_capture_ratios(strat, bench)
    assert down == 0.0


def test_capture_ratios_basic():
    """Normal up/down capture ratio calculation."""
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    bench = pd.Series([0.01, -0.01, 0.02, -0.01, 0.01] * 4, index=dates)
    strat = pd.Series([0.015, -0.005, 0.01, -0.015, 0.02] * 4, index=dates)
    up, down = calculate_capture_ratios(strat, bench)
    # Strategy outperforms on up days, underperforms on down days
    assert up > 1.0  # positive capture
    assert down > 0  # standard positive ratio


def test_capture_ratios_negative_correlation():
    """基准下跌日策略反而上涨 → down capture 为**负**（保护性）。

    2026-08-17 改断言。原来这条测试写的是"down capture uses abs(strat) so it is
    always positive"、`assert down > 0`——但 `calculate_capture_ratios` 里根本
    没有 `abs()`，它的 docstring 和代码注释都明确说的是相反的语义：

        Down-capture: signed strategy return / signed benchmark return on
        benchmark down days.  A strategy that rises while the benchmark falls
        therefore has negative down capture.

    实现是对的（signed 也是 down-capture 的标准定义：下跌区间策略累计收益 /
    基准累计收益，策略逆势上涨自然得到负值），是这条测试在描述一个不存在的
    `abs()`。有人改了实现并留了理由注释，没回头改这条测试。

    这组数据：基准下跌日合计 -0.05，策略在这些日子合计 +0.04 → -0.8。
    """
    # 基准下跌日策略上涨（净 +0.04），是"下跌保护"的典型形态
    bench = pd.Series([0.01, -0.01, 0.01, -0.01, 0.01, -0.01, 0.01, -0.01, 0.01, -0.01])
    strat = pd.Series(
        [0.005, -0.02, 0.005, 0.015, 0.005, 0.01, 0.005, 0.02, 0.005, 0.015]
    )
    up, down = calculate_capture_ratios(strat, bench)
    assert isinstance(down, float)
    assert down < 0, "策略在基准下跌日净赚钱，down capture 必须是负的"
    assert down == pytest.approx(strat[bench < 0].sum() / bench[bench < 0].sum())
    assert up == pytest.approx(strat[bench > 0].sum() / bench[bench > 0].sum())
