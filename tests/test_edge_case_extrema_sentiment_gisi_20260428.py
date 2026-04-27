"""Edge case tests targeting three untested angles in the signals/sentiment and
signals/divergence modules.

Angle 1: _find_local_extrema — clipping boundary and in-place mutation
  The function sets local_high.iloc[:window] = False and local_high.iloc[-window:] = False.
  When len(series) < 2*window, the positive and negative clipping ranges overlap,
  producing all-False results regardless of actual extrema. Additionally, the
  comparison (series == rolling_max) produces a new Series, but we verify the
  original input is never mutated (a prior audit flagged this as a risk).

Angle 2: Sentiment indicators with pathological mock market data
  compute_below_net_ratio, compute_fed_model, compute_crowding_ratio are called
  with get_market_spot returning DataFrames where all pb_ratio is NaN, all pe is 0,
  or amount column contains mixed NaN/inf values. These functions use try/except
  to silently swallow errors, making bugs invisible without explicit testing.

Angle 3: GISI with degenerate inputs — fewer than 5 industries, constant returns
  compute_gisi requires at least 5 industries with sufficient data. When fewer are
  available it returns an empty DataFrame, but the loop from window to len(dates)
  may encounter edge cases with constant index returns (zero variance -> NaN beta)
  or single-industry returns that are perfectly collinear with index returns.

Run with:
    python -m pytest tests/test_edge_case_extrema_sentiment_gisi_20260428.py -v
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pandas as pd
import pytest


# ── Mock heavy dependencies before any imports ───────────────────────────────

for _mod in ('akshare', 'talib', 'talib.abstract', 'talib.stream',
             'numba', 'duckdb', 'requests', 'scipy', 'sklearn'):
    if _mod not in sys.modules:
        sys.modules[_mod] = MagicMock()

# ── Real indicators (signals depend on them) ─────────────────────────────────

sys.path.insert(0, '/sessions/epic-compassionate-mendel/mnt/analysis_v2')

from analysis_v2.indicators import rsi, macd  # noqa: E402


# =============================================================================
# Angle 1: _find_local_extrema — clipping boundary & mutation safety
# =============================================================================

class TestFindLocalExtremaClipping:
    """
    Test _find_local_extrema with pathological series lengths that cause the
    positive and negative clipping ranges to overlap.
    """

    @pytest.fixture
    def find_local_extrema(self):
        from analysis_v2.signals.divergence import _find_local_extrema
        return _find_local_extrema

    def test_series_shorter_than_2x_window(self, find_local_extrema):
        """
        When len(series) < 2*window, every index is within either the
        first-window or last-window clip range. Result should be all-False.
        """
        series = pd.Series([10, 20, 30, 25, 15, 5])  # 6 elements
        local_high, local_low = find_local_extrema(series, window=5)

        # With window=5, iloc[:5] and iloc[-5:] overlap completely
        # for a 6-element series, so every position gets clipped to False.
        assert local_high.sum() == 0, (
            f"Expected all-False for series shorter than 2*window, "
            f"got {local_high.sum()} highs"
        )
        assert local_low.sum() == 0, (
            f"Expected all-False for series shorter than 2*window, "
            f"got {local_low.sum()} lows"
        )

    def test_series_exactly_2x_window(self, find_local_extrema):
        """
        When len(series) == 2*window, the clipping boundary meets in the middle.
        Only index window-1 (i.e. the last of the first half) could potentially
        escape the first clip, but it's within the last-window clip too.
        """
        # 10 elements, window=5
        series = pd.Series([1, 2, 3, 4, 100, 99, 98, 97, 96, 0])
        local_high, local_low = find_local_extrema(series, window=5)

        # With window=5 and n=10:
        # iloc[:5] clips indices 0-4, iloc[-5:] clips indices 5-9
        # All indices are clipped. No extrema should survive.
        assert local_high.sum() == 0, (
            "Expected all-False when n == 2*window, got some highs"
        )
        assert local_low.sum() == 0, (
            "Expected all-False when n == 2*window, got some lows"
        )

    def test_no_inplace_mutation_of_input(self, find_local_extrema):
        """
        Verify the original series is never mutated.
        _find_local_extrema does series == rolling_max which creates a new Series,
        but we verify this invariant holds for safety.
        """
        original = pd.Series([10, 20, 30, 25, 15, 10, 20, 30, 25, 15,
                              10, 20, 30, 25, 15, 10, 20, 30, 25, 15])
        original_copy = original.copy()

        find_local_extrema(original, window=3)

        assert original.equals(original_copy), (
            f"BUG: _find_local_extrema mutates input series. "
            f"Before: {original_copy.values.tolist()}, "
            f"After: {original.values.tolist()}"
        )

    def test_all_identical_values(self, find_local_extrema):
        """
        When all values are identical, every point equals both rolling_max and
        rolling_min. After clipping, all should be False.
        """
        series = pd.Series([50.0] * 30)
        local_high, local_low = find_local_extrema(series, window=5)

        assert local_high.sum() == 0, (
            "Constant series should produce no local highs"
        )
        assert local_low.sum() == 0, (
            "Constant series should produce no local lows"
        )

    def test_all_nan_values(self, find_local_extrema):
        """
        All-NaN series should not crash and should return all-False extrema.
        """
        series = pd.Series([np.nan] * 30)
        local_high, local_low = find_local_extrema(series, window=5)

        assert isinstance(local_high, pd.Series)
        assert isinstance(local_low, pd.Series)
        # NaN == NaN is False, so rolling comparisons should yield all False
        assert local_high.sum() == 0
        assert local_low.sum() == 0

    def test_extrema_on_monotonic_series(self, find_local_extrema):
        """
        On a strictly monotonic increasing series, there should be no local
        highs or lows in the unclipped region (since each point is always
        higher than the previous and lower than the next).
        """
        series = pd.Series(range(50))
        local_high, local_low = find_local_extrema(series, window=5)

        # Strictly increasing: no point should be both a rolling max and
        # >= its forward neighbor (shift(-1)) simultaneously in the interior.
        assert local_high.sum() == 0, (
            "Strictly increasing series should have no local highs"
        )
        assert local_low.sum() == 0, (
            "Strictly increasing series should have no local lows"
        )


# =============================================================================
# Angle 2: Sentiment indicators with pathological market data
# =============================================================================

class TestSentimentPathologicalMarketData:
    """
    Test sentiment indicator functions with pathological mock data that could
    expose bugs hidden behind try/except blocks.
    """

    def _make_mock_data_source(self, market_spot_df=None, index_valuation_df=None,
                                bond_yield_df=None):
        """Create a mock data source with controlled return values."""
        mock_ds = MagicMock()
        mock_ds.get_market_spot.return_value = market_spot_df
        mock_ds.get_index_valuation.return_value = index_valuation_df
        mock_ds.get_bond_yield.return_value = bond_yield_df
        mock_ds.get_index_daily.return_value = pd.DataFrame()
        mock_ds.get_industry_list.return_value = []
        mock_ds.get_industry_daily.return_value = pd.DataFrame()
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        return mock_ds

    def test_below_net_ratio_all_nan_pb(self):
        """
        When all pb_ratio values are NaN, the comparison df["pb_ratio"] < 1.0
        should produce all-False (NaN comparisons are False). Below net ratio
        should be 0%.
        """
        from analysis_v2.signals.sentiment import compute_below_net_ratio

        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        df = pd.DataFrame({
            "pb_ratio": [np.nan] * 100,
            "close": np.random.RandomState(42).uniform(10, 100, 100),
        }, index=[f"STOCK{i:04d}" for i in range(100)])

        mock_ds = self._make_mock_data_source(market_spot_df=df)
        result = compute_below_net_ratio(mock_ds, date="2024-01-15")

        assert isinstance(result, dict)
        assert "below_net_ratio" in result
        assert result["below_net_ratio"] == 0.0, (
            f"Expected 0% below net when all PB is NaN, got {result['below_net_ratio']}"
        )

    def test_below_net_ratio_mixed_nan_and_valid(self):
        """
        When some pb_ratio are NaN and some are valid, only valid values
        below 1.0 should count.
        """
        from analysis_v2.signals.sentiment import compute_below_net_ratio

        rng = np.random.RandomState(42)
        pb_values = rng.uniform(0.5, 2.0, 80).tolist() + [np.nan] * 20
        df = pd.DataFrame({
            "pb_ratio": pb_values,
            "close": rng.uniform(10, 100, 100),
        }, index=[f"STOCK{i:04d}" for i in range(100)])

        mock_ds = self._make_mock_data_source(market_spot_df=df)
        result = compute_below_net_ratio(mock_ds, date="2024-01-15")

        assert isinstance(result, dict)
        # NaN values should not be counted as below net
        # (NaN < 1.0 is False, so they're excluded)
        assert "below_net_ratio" in result
        assert "below_net_count" in result
        # The below_net_count should only count non-NaN values below 1.0
        assert result["below_net_count"] <= 80

    def test_fed_model_pe_is_zero(self):
        """
        When PE = 0, 1/PE is inf. safe_divide should handle this and return
        a finite fed_value (or the function should catch it via try/except).
        """
        from analysis_v2.signals.sentiment import compute_fed_model

        index_val = pd.DataFrame({
            "pe": [0.0],
            "pb": [1.0],
        }, index=pd.DatetimeIndex(["2024-01-15"]))

        bond_yield = pd.DataFrame({
            "yield_10y": [2.5],
            "yield_1y": [1.8],
        }, index=pd.DatetimeIndex(["2024-01-15"]))

        mock_ds = self._make_mock_data_source(
            index_valuation_df=index_val,
            bond_yield_df=bond_yield,
        )

        result = compute_fed_model(mock_ds, date="2024-01-15", bond_rate=0.025)

        assert isinstance(result, dict)
        assert "fed_value" in result
        fed_val = result["fed_value"]
        # 1/0 = inf, inf - 0.025 = inf — this should either be caught or
        # safe_divide(1.0, 0.0) should return a finite value
        if np.isfinite(fed_val):
            pass  # safe_divide handled it
        else:
            assert fed_val == np.inf or fed_val == -np.inf, (
                f"fed_value should be finite or +/- inf, got {fed_val}"
            )

    def test_fed_model_pe_is_negative(self):
        """
        Negative PE (loss-making company) should produce negative 1/PE,
        making fed_value even more negative.
        """
        from analysis_v2.signals.sentiment import compute_fed_model

        index_val = pd.DataFrame({
            "pe": [-10.0],
            "pb": [1.0],
        }, index=pd.DatetimeIndex(["2024-01-15"]))

        mock_ds = self._make_mock_data_source(index_valuation_df=index_val)

        result = compute_fed_model(mock_ds, date="2024-01-15", bond_rate=0.025)

        assert isinstance(result, dict)
        assert "fed_value" in result
        # 1/-10 = -0.1, -0.1 - 0.025 = -0.125
        assert result["fed_value"] < 0, (
            f"Expected negative fed_value for negative PE, got {result['fed_value']}"
        )

    def test_crowding_ratio_all_same_amount(self):
        """
        When all stocks have the same amount, the top 5% should account for
        exactly 5% of total amount (assuming equal amounts).
        """
        from analysis_v2.signals.sentiment import compute_crowding_ratio

        n = 100
        df = pd.DataFrame({
            "amount": [1e9] * n,
            "close": np.random.RandomState(42).uniform(10, 100, n),
        }, index=[f"STOCK{i:04d}" for i in range(n)])

        mock_ds = self._make_mock_data_source(market_spot_df=df)
        result = compute_crowding_ratio(mock_ds, date="2024-01-15", threshold_pct=0.05)

        assert isinstance(result, dict)
        assert "crowding_ratio" in result
        # With equal amounts, top 5% (5 stocks) account for 5% of total
        assert abs(result["crowding_ratio"] - 5.0) < 0.01, (
            f"Expected ~5% crowding for equal amounts, got {result['crowding_ratio']}"
        )

    def test_crowding_ratio_all_nan_amount(self):
        """
        When all amounts are NaN, sum() returns NaN, and safe_divide(NaN, NaN)
        should be handled gracefully.
        """
        from analysis_v2.signals.sentiment import compute_crowding_ratio

        n = 100
        df = pd.DataFrame({
            "amount": [np.nan] * n,
            "close": np.random.RandomState(42).uniform(10, 100, n),
        }, index=[f"STOCK{i:04d}" for i in range(n)])

        mock_ds = self._make_mock_data_source(market_spot_df=df)
        result = compute_crowding_ratio(mock_ds, date="2024-01-15", threshold_pct=0.05)

        assert isinstance(result, dict)
        assert "crowding_ratio" in result
        # NaN sum is NaN — the function should either return 0.0 or catch the error
        assert np.isfinite(result["crowding_ratio"]) or result["crowding_ratio"] == 0.0, (
            f"crowding_ratio should be finite or 0.0 with all-NaN amounts, "
            f"got {result['crowding_ratio']}"
        )

    def test_crowding_ratio_amount_column_missing(self):
        """
        When market spot data has no 'amount' column, the function should
        return 0.0 with an appropriate description.
        """
        from analysis_v2.signals.sentiment import compute_crowding_ratio

        df = pd.DataFrame({
            "close": [100.0] * 50,
            "volume": [1e6] * 50,
        }, index=[f"STOCK{i:04d}" for i in range(50)])

        mock_ds = self._make_mock_data_source(market_spot_df=df)
        result = compute_crowding_ratio(mock_ds, date="2024-01-15")

        assert isinstance(result, dict)
        assert result["crowding_ratio"] == 0.0
        assert "无成交额数据" in result["description"]

    def test_graham_index_with_zero_bond_rate(self):
        """
        Graham index = (1/PE) / bond_rate. When bond_rate = 0, this is
        division by zero. safe_divide should handle it.
        """
        from analysis_v2.signals.sentiment import compute_graham_index

        index_val = pd.DataFrame({
            "pe": [15.0],
            "pb": [1.5],
        }, index=pd.DatetimeIndex(["2024-01-15"]))

        mock_ds = self._make_mock_data_source(index_valuation_df=index_val)

        result = compute_graham_index(mock_ds, date="2024-01-15", bond_rate=0.0)

        assert isinstance(result, dict)
        assert "graham_index" in result
        # safe_divide should return a finite value (likely fill_value=0.0)
        assert np.isfinite(result["graham_index"]), (
            f"Graham index should be finite with bond_rate=0, "
            f"got {result['graham_index']}"
        )


# =============================================================================
# Angle 3: GISI with degenerate inputs
# =============================================================================

class TestGISIDegenerateInputs:
    """
    Test compute_gisi with inputs that cause degenerate statistical results:
    constant returns (zero variance), fewer than 5 industries, etc.
    """

    def _make_mock_data_source_for_gisi(self, index_df, industry_dfs=None,
                                         industry_list=None):
        mock_ds = MagicMock()
        mock_ds.get_index_daily.return_value = index_df
        mock_ds.get_industry_list.return_value = industry_list or []
        if industry_dfs is None:
            industry_dfs = {}

        def get_industry_daily(industry_name, **kwargs):
            return industry_dfs.get(industry_name, pd.DataFrame())

        mock_ds.get_industry_daily.side_effect = get_industry_daily
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        mock_ds.get_bond_yield.return_value = pd.DataFrame()
        mock_ds.get_index_valuation.return_value = pd.DataFrame()
        mock_ds.get_market_spot.return_value = pd.DataFrame()
        return mock_ds

    def test_gisi_fewer_than_5_industries(self):
        """
        GISI requires at least 5 industries with sufficient data.
        With fewer, it should return an empty DataFrame.
        """
        from analysis_v2.signals.sentiment import compute_gisi

        dates = pd.bdate_range("2023-01-01", periods=100)
        index_df = pd.DataFrame({
            "open": np.random.RandomState(42).uniform(3500, 4000, 100),
            "high": np.random.RandomState(43).uniform(3500, 4000, 100),
            "low": np.random.RandomState(44).uniform(3500, 4000, 100),
            "close": np.random.RandomState(45).uniform(3500, 4000, 100),
            "volume": np.random.RandomState(46).uniform(1e9, 5e9, 100).astype(int),
            "amount": np.random.RandomState(47).uniform(1e9, 5e9, 100),
        }, index=dates)

        # Only 3 industries
        ind_dates = pd.bdate_range("2023-01-01", periods=100)
        ind_df1 = pd.DataFrame({"close": np.random.RandomState(50).uniform(1000, 2000, 100)}, index=ind_dates)
        ind_df2 = pd.DataFrame({"close": np.random.RandomState(51).uniform(1000, 2000, 100)}, index=ind_dates)
        ind_df3 = pd.DataFrame({"close": np.random.RandomState(52).uniform(1000, 2000, 100)}, index=ind_dates)

        mock_ds = self._make_mock_data_source_for_gisi(
            index_df=index_df,
            industry_dfs={"行业A": ind_df1, "行业B": ind_df2, "行业C": ind_df3},
            industry_list=["行业A", "行业B", "行业C"],
        )

        result = compute_gisi(mock_ds, end_date="2023-06-01", window=35, pct_window=15)

        assert isinstance(result, pd.DataFrame)
        assert result.empty, (
            f"Expected empty DataFrame with <5 industries, got {len(result)} rows"
        )

    def test_gisi_constant_index_returns(self):
        """
        When index returns are constant (zero variance), beta = cov/var = 0/0 = NaN.
        The function should handle this gracefully.
        """
        from analysis_v2.signals.sentiment import compute_gisi

        dates = pd.bdate_range("2023-01-01", periods=100)
        # Constant close price → constant returns after pct_change (all NaN or 0)
        index_df = pd.DataFrame({
            "open": [3500.0] * 100,
            "high": [3501.0] * 100,
            "low": [3499.0] * 100,
            "close": [3500.0] * 100,  # constant!
            "volume": [1e9] * 100,
            "amount": [1e9] * 100,
        }, index=dates)

        # Create 10 industries with varying data
        rng = np.random.RandomState(42)
        industry_dfs = {}
        for i in range(10):
            ind_close = rng.uniform(1000, 2000, 100) + np.cumsum(rng.normal(0, 0.01, 100))
            ind_df = pd.DataFrame({"close": ind_close}, index=dates)
            industry_dfs[f"行业{i}"] = ind_df

        mock_ds = self._make_mock_data_source_for_gisi(
            index_df=index_df,
            industry_dfs=industry_dfs,
            industry_list=[f"行业{i}" for i in range(10)],
        )

        # Should not crash
        result = compute_gisi(mock_ds, end_date="2023-06-01", window=35, pct_window=15)

        assert isinstance(result, pd.DataFrame)
        # The result may be empty or contain NaN GISI values — either is acceptable
        # as long as it doesn't crash

    def test_gisi_single_day_index_data(self):
        """
        When index data has only 1 day, pct_change produces all NaN,
        and the GISI calculation should return empty.
        """
        from analysis_v2.signals.sentiment import compute_gisi

        index_df = pd.DataFrame({
            "open": [3500.0],
            "high": [3501.0],
            "low": [3499.0],
            "close": [3500.0],
            "volume": [1e9],
            "amount": [1e9],
        }, index=pd.DatetimeIndex(["2023-01-15"]))

        mock_ds = self._make_mock_data_source_for_gisi(
            index_df=index_df,
            industry_list=["行业A"],
        )

        result = compute_gisi(mock_ds, end_date="2023-01-15", window=35, pct_window=15)

        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_gisi_empty_industry_list(self):
        """
        When no industries are available, GISI should return empty DataFrame.
        """
        from analysis_v2.signals.sentiment import compute_gisi

        dates = pd.bdate_range("2023-01-01", periods=100)
        index_df = pd.DataFrame({
            "open": np.random.RandomState(42).uniform(3500, 4000, 100),
            "high": np.random.RandomState(43).uniform(3500, 4000, 100),
            "low": np.random.RandomState(44).uniform(3500, 4000, 100),
            "close": np.random.RandomState(45).uniform(3500, 4000, 100),
            "volume": np.random.RandomState(46).uniform(1e9, 5e9, 100).astype(int),
            "amount": np.random.RandomState(47).uniform(1e9, 5e9, 100),
        }, index=dates)

        mock_ds = self._make_mock_data_source_for_gisi(
            index_df=index_df,
            industry_list=[],
        )

        result = compute_gisi(mock_ds, end_date="2023-06-01", window=35, pct_window=15)

        assert isinstance(result, pd.DataFrame)
        assert result.empty


# =============================================================================
# Angle 4 (Bonus): Signal strength validation for sentiment signals
# =============================================================================

class TestSentimentSignalStrengthBounds:
    """
    Verify that all sentiment signal classes produce strength values within
    the expected [0, 1] range, even with pathological inputs.
    """

    def _make_mock_data_source(self, **kwargs):
        mock_ds = MagicMock()
        for key, value in kwargs.items():
            getattr(mock_ds, key).return_value = value
        # Default empty returns for unmocked methods
        mock_ds.get_stock_daily.return_value = pd.DataFrame()
        mock_ds.get_index_valuation.return_value = pd.DataFrame()
        mock_ds.get_bond_yield.return_value = pd.DataFrame()
        mock_ds.get_index_daily.return_value = pd.DataFrame()
        mock_ds.get_industry_list.return_value = []
        mock_ds.get_industry_daily.return_value = pd.DataFrame()
        return mock_ds

    def test_crowding_ratio_signal_strength_bounds(self):
        """
        CrowdingRatioSignal strength = (crowding - 60) / 40 or (40 - crowding) / 40.
        When crowding is extreme (e.g., 100 or 0), strength should be capped at 1.0.
        """
        from analysis_v2.signals.sentiment import CrowdingRatioSignal

        # Test extreme crowding = 100%
        df = pd.DataFrame({
            "amount": [1e9] * 100,
            "close": np.random.RandomState(42).uniform(10, 100, 100),
        }, index=[f"STOCK{i:04d}" for i in range(100)])

        mock_ds = self._make_mock_data_source(
            get_market_spot=MagicMock(return_value=df),
        )

        signal = CrowdingRatioSignal(threshold_pct=0.01, data_source=mock_ds)
        result = signal.detect("TEST", end_date="2024-01-15")

        assert isinstance(result, pd.DataFrame)
        if not result.empty:
            assert 'strength' in result.columns
            assert np.isfinite(result['strength']).all(), (
                f"Non-finite strength in crowding signal: {result['strength'].values}"
            )
            assert (result['strength'] >= 0).all()
            assert (result['strength'] <= 1.0).all(), (
                f"Crowding signal strength > 1.0: max={result['strength'].max()}"
            )

    def test_graham_index_signal_no_strength_for_overvalued(self):
        """
        GrahamIndexSignal only emits signals for graham > 1 (undervalued or fair).
        When graham < 0 (impossible with safe_divide, but test the boundary),
        there should be no crash and no signal (or a sell signal for 0 < graham < 1).
        """
        from analysis_v2.signals.sentiment import GrahamIndexSignal

        # PE very large → graham index very small but positive
        index_val = pd.DataFrame({
            "pe": [1e6],  # extremely large PE
            "pb": [100.0],
        }, index=pd.DatetimeIndex(["2024-01-15"]))

        mock_ds = self._make_mock_data_source(
            get_index_valuation=MagicMock(return_value=index_val),
        )

        signal = GrahamIndexSignal(data_source=mock_ds)
        result = signal.detect("TEST", end_date="2024-01-15")

        assert isinstance(result, pd.DataFrame)
        if not result.empty:
            assert 'strength' in result.columns
            assert (result['strength'] >= 0).all()
            assert (result['strength'] <= 1.0).all()

    def test_fed_model_signal_extreme_pe(self):
        """
        FED model with PE → 0 (1/PE → inf) should produce a very large fed_value,
        but the signal strength should still be capped at 1.0.
        """
        from analysis_v2.signals.sentiment import FedModelSignal

        index_val = pd.DataFrame({
            "pe": [0.001],  # extremely small PE → 1/PE = 1000
            "pb": [0.1],
        }, index=pd.DatetimeIndex(["2024-01-15"]))

        mock_ds = self._make_mock_data_source(
            get_index_valuation=MagicMock(return_value=index_val),
            get_bond_yield=MagicMock(return_value=pd.DataFrame({
                "yield_10y": [2.5],
            }, index=pd.DatetimeIndex(["2024-01-15"]))),
        )

        signal = FedModelSignal(data_source=mock_ds)
        result = signal.detect("TEST", end_date="2024-01-15")

        assert isinstance(result, pd.DataFrame)
        if not result.empty:
            assert 'strength' in result.columns
            assert np.isfinite(result['strength']).all(), (
                f"Non-finite strength in fed model signal: {result['strength'].values}"
            )
            assert (result['strength'] >= 0).all()
            assert (result['strength'] <= 1.0).all(), (
                f"FED model signal strength > 1.0: max={result['strength'].max()}"
            )


# =============================================================================
# Angle 5 (Bonus): RSI/MACD divergence with degenerate OHLCV
# =============================================================================

class TestDivergenceDegenerateOHLCV:
    """
    Test RSI and MACD divergence signals with OHLCV data that produces
    degenerate indicator values (all NaN RSI, all-zero MACD histogram).
    """

    def _make_ohlcv(self, n=60, seed=42, close_values=None):
        rng = np.random.RandomState(seed)
        dates = pd.bdate_range(start="2024-01-01", periods=n)
        if close_values is not None:
            close = pd.Series(close_values, index=dates)
        else:
            returns = rng.normal(0, 0.02, n)
            close = pd.Series(100 * np.cumprod(1 + returns), index=dates)

        high = close * 1.01
        low = close * 0.99
        open_price = close.shift(1).fillna(close.iloc[0])
        volume = pd.Series(rng.randint(1e5, 1e7, n), index=dates).astype(float)

        return pd.DataFrame({
            'open': open_price,
            'high': high,
            'low': low,
            'close': close,
            'volume': volume,
        })

    def test_rsi_divergence_all_constant_prices(self):
        """
        When all close prices are identical, RSI is all NaN (no price changes).
        Divergence detection should return empty result without crashing.
        """
        from analysis_v2.signals.divergence import RSIDivergenceSignal

        n = 60
        close = [100.0] * n
        df = self._make_ohlcv(n=n, close_values=close)

        signal = RSIDivergenceSignal(window=14, lookback=30)

        with patch('analysis_v2.signals.divergence.get_ohlcv', return_value=df):
            result = signal.detect("TEST")

        assert isinstance(result, pd.DataFrame)
        assert result.empty, (
            f"Expected empty result for constant prices, got {len(result)} signals"
        )

    def test_macd_divergence_all_constant_prices(self):
        """
        Same as above but for MACD divergence.
        """
        from analysis_v2.signals.divergence import MACDDivergenceSignal

        n = 80
        close = [100.0] * n
        df = self._make_ohlcv(n=n, close_values=close)

        signal = MACDDivergenceSignal(lookback=30)

        with patch('analysis_v2.signals.divergence.get_ohlcv', return_value=df):
            result = signal.detect("TEST")

        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_rsi_divergence_only_two_extrema(self):
        """
        Construct data where the _find_local_extrema window clipping
        ensures exactly 2 extrema points exist, but they don't form
        a divergence pattern. This tests the "less than 2 extrema" branch.
        """
        from analysis_v2.signals.divergence import RSIDivergenceSignal

        # Create data with a clear peak and trough in the middle
        # that won't be clipped by the window=5 boundary
        base = [100] * 5  # clipped
        peak = [100, 101, 102, 103, 104, 105, 104, 103, 102]  # peak at 105
        middle = [100, 99, 98, 97, 96, 95, 96, 97, 98]  # trough at 95
        end = [100] * 10  # clipped
        close = base + peak + middle + end

        df = self._make_ohlcv(n=len(close), close_values=close)

        signal = RSIDivergenceSignal(window=14, lookback=30)

        with patch('analysis_v2.signals.divergence.get_ohlcv', return_value=df):
            result = signal.detect("TEST")

        assert isinstance(result, pd.DataFrame)
        # Either empty (no divergence) or has valid signals with correct schema
        if not result.empty:
            expected_cols = {'date', 'type', 'direction', 'strength', 'metadata'}
            actual_cols = set(result.columns)
            assert expected_cols.issubset(actual_cols), (
                f"Missing columns in result: {expected_cols - actual_cols}"
            )

    def test_divergence_signal_schema_on_valid_data(self):
        """
        When a divergence IS detected, verify the result has the expected
        columns and all values are valid (no NaN in critical fields).
        """
        from analysis_v2.signals.divergence import RSIDivergenceSignal

        # Create a synthetic series with a clear top divergence pattern
        # Price makes higher highs, RSI makes lower highs
        rng = np.random.RandomState(42)
        n = 100
        dates = pd.bdate_range(start="2024-01-01", periods=n)

        # Price: goes up, dips, goes up higher
        close = np.zeros(n)
        close[0] = 100
        for i in range(1, 35):
            close[i] = close[i-1] + rng.uniform(0.5, 2.0)  # first rise
        for i in range(35, 50):
            close[i] = close[i-1] - rng.uniform(0.5, 2.0)  # dip
        for i in range(50, 85):
            close[i] = close[i-1] + rng.uniform(0.5, 2.0)  # second rise (higher)
        for i in range(85, n):
            close[i] = close[i-1] + rng.uniform(-1, 1)

        close = pd.Series(close, index=dates)
        high = close * 1.01
        low = close * 0.99
        open_price = close.shift(1).fillna(close.iloc[0])
        volume = pd.Series(rng.randint(1e6, 1e7, n), index=dates).astype(float)

        df = pd.DataFrame({
            'open': open_price,
            'high': high,
            'low': low,
            'close': close,
            'volume': volume,
        })

        signal = RSIDivergenceSignal(window=14, lookback=50)

        with patch('analysis_v2.signals.divergence.get_ohlcv', return_value=df):
            result = signal.detect("TEST")

        assert isinstance(result, pd.DataFrame)
        if not result.empty:
            # Verify signal values are valid
            assert result['strength'].notna().all(), "Signal has NaN strength"
            assert (result['strength'] >= 0).all(), "Signal strength is negative"
            assert (result['strength'] <= 1.0).all(), "Signal strength exceeds 1.0"
            assert result['direction'].isin(['buy', 'sell']).all(), (
                f"Unexpected direction values: {result['direction'].unique()}"
            )
