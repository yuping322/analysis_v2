"""Independent checks on the Barra window, publication timing and data adapter."""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.context import DataSourceContext
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.factors.barra import BetaFactor, _asof_financial, _weighted_beta


def test_half_life_uses_trailing_pairs_and_resets_at_the_window_boundary():
    market = np.array([0.04, 0.01, -0.02, 0.04, 0.01])
    stock = np.array([0.90, 0.02, 0.01, 0.03, 0.02])
    result = _weighted_beta(stock, market, window=3, halflife=2)
    weights = np.array([0.5, np.sqrt(0.5), 1.0])
    for stop in range(3, 6):
        x, y = stock[stop - 3 : stop], market[stop - 3 : stop]
        assert result[stop - 1] == pytest.approx(weights @ (x * y) / (weights @ (y * y)))
    assert np.isnan(result[:2]).all()
    assert np.isnan(_weighted_beta(stock, np.zeros_like(market), 3, 2)).all()


def test_batch_requesting_only_latest_value_still_loads_history():
    with DataSourceContext.temporary_data_source(MockDataSource(seed=42)):
        factor = BetaFactor()
        stock = "000001.SZ"
        expected = factor.compute(stock, end_date="2026-03-31", count=1, halflife=35)
        actual = factor.compute_batch([stock], end_date="2026-03-31", count=1, halflife=35)
    assert expected.notna().all() and len(expected) == len(actual) == 1
    np.testing.assert_allclose(actual[stock], expected, atol=1e-10)


def test_weekend_publication_cannot_affect_friday():
    days = pd.to_datetime(["2025-01-03", "2025-01-06"])
    reports = pd.Series([1, 2], index=pd.to_datetime(["2024-12-31", "2025-01-04"]))
    assert _asof_financial(reports, days).tolist() == [1, 2]


@pytest.mark.parametrize("method", ["get_index_daily", "get_valuation"])
def test_seeded_history_is_consistent_for_overlapping_requests(method):
    fetch = getattr(MockDataSource(seed=100), method)
    full = fetch("000300.SH", end_date="2026-03-31")
    partial = fetch("000300.SH", start_date="2025-05-01", end_date="2025-11-28")
    pd.testing.assert_frame_equal(full.loc["2025-05-01":"2025-11-28"], partial)
