"""Tests for platform primitives."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.platform.primitives import (
    ema,
    log_return,
    pct_change,
    rolling_max,
    rolling_mean,
    rolling_min,
    rolling_rank,
    rolling_std,
    rolling_sum,
    rolling_volatility,
    rolling_zscore,
    sma,
    wma,
)


@pytest.fixture
def panel() -> pd.DataFrame:
    """Simple 2-instrument × 5-day panel."""
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    idx = pd.MultiIndex.from_product(
        [["A", "B"], dates], names=["instrument", "datetime"]
    )
    return pd.DataFrame(
        {"close": [10.0, 11.0, 12.0, 13.0, 14.0, 20.0, 19.0, 21.0, 22.0, 23.0]},
        index=idx,
    )


class TestReturns:
    def test_pct_change_simple(self, panel: pd.DataFrame) -> None:
        result = pct_change(panel["close"], panel.index.get_level_values("instrument"))
        assert isinstance(result, pd.Series)
        assert result.index.equals(panel.index)
        assert np.isnan(result.iloc[0])
        assert result.iloc[1] == pytest.approx(0.1)

    def test_log_return(self, panel: pd.DataFrame) -> None:
        result = log_return(panel["close"], panel.index.get_level_values("instrument"))
        assert np.isnan(result.iloc[0])
        assert result.iloc[1] == pytest.approx(np.log(1.1))

    def test_rolling_volatility(self, panel: pd.DataFrame) -> None:
        result = rolling_volatility(
            panel["close"], panel.index.get_level_values("instrument"), window=2
        )
        assert np.isnan(result.iloc[0])


class TestRollingStats:
    def test_rolling_mean(self, panel: pd.DataFrame) -> None:
        result = rolling_mean(
            panel["close"], panel.index.get_level_values("instrument"), window=2
        )
        assert np.isnan(result.iloc[0])
        assert result.iloc[1] == pytest.approx(10.5)

    def test_rolling_std(self, panel: pd.DataFrame) -> None:
        result = rolling_std(
            panel["close"], panel.index.get_level_values("instrument"), window=2
        )
        assert np.isnan(result.iloc[0])

    def test_rolling_sum(self, panel: pd.DataFrame) -> None:
        result = rolling_sum(
            panel["close"], panel.index.get_level_values("instrument"), window=2
        )
        assert np.isnan(result.iloc[0])
        assert result.iloc[1] == pytest.approx(10 + 11)

    def test_rolling_min(self, panel: pd.DataFrame) -> None:
        result = rolling_min(
            panel["close"], panel.index.get_level_values("instrument"), window=2
        )
        assert np.isnan(result.iloc[0])
        assert result.iloc[1] == pytest.approx(10.0)

    def test_rolling_max(self, panel: pd.DataFrame) -> None:
        result = rolling_max(
            panel["close"], panel.index.get_level_values("instrument"), window=2
        )
        assert np.isnan(result.iloc[0])
        assert result.iloc[1] == pytest.approx(11.0)


class TestMA:
    def test_sma(self, panel: pd.DataFrame) -> None:
        result = sma(
            panel["close"], panel.index.get_level_values("instrument"), window=2
        )
        assert np.isnan(result.iloc[0])
        assert result.iloc[1] == pytest.approx(10.5)

    def test_ema(self, panel: pd.DataFrame) -> None:
        result = ema(
            panel["close"], panel.index.get_level_values("instrument"), window=2
        )
        # ewm(span=2) does not NaN on first obs — it uses the value itself
        assert result.iloc[0] == pytest.approx(10.0)
        assert 10.0 < result.iloc[1] < 11.0

    def test_wma(self, panel: pd.DataFrame) -> None:
        result = wma(
            panel["close"], panel.index.get_level_values("instrument"), window=2
        )
        assert np.isnan(result.iloc[0])
        assert result.iloc[1] == pytest.approx(10.0 * 1 / 3 + 11.0 * 2 / 3)


class TestPercentile:
    def test_rolling_rank(self, panel: pd.DataFrame) -> None:
        result = rolling_rank(
            panel["close"], panel.index.get_level_values("instrument"), window=3
        )
        assert np.isnan(result.iloc[0])

    def test_rolling_zscore(self, panel: pd.DataFrame) -> None:
        result = rolling_zscore(
            panel["close"], panel.index.get_level_values("instrument"), window=2
        )
        # With window=2, min_periods=2, first obs has no prior data — > std=0 → fillna(0)
        assert result.iloc[0] == pytest.approx(0.0)

    def test_cross_sectional_rank_type(self, panel: pd.DataFrame) -> None:
        from analysis_v2.ml.platform.primitives.percentile import cross_sectional_rank

        result = cross_sectional_rank(panel["close"], pct=True)
        assert isinstance(result, pd.Series)


class TestLifecycleAttachment:
    def test_primitives_have_lifecycle(self) -> None:
        assert sma.meta.lifecycle == "CORE"
        assert wma.meta.lifecycle == "EXPERIMENTAL"
        assert pct_change.meta.lifecycle == "CORE"
