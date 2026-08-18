"""Tests for core/panel.py — 5 panel utility functions.

Verifies the canonical implementation that was moved from
evaluation/panel_utils.py and is now the source of truth.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.core.panel import (
    align_panels,
    build_factor_panel,
    build_returns_panel,
    multiindex_to_panel,
    panel_to_multiindex,
)


# ── helpers ──────────────────────────────────────────────────────────


def _panel(n_dates=20, n_symbols=10, seed=42):
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    return pd.DataFrame(
        np.random.randn(n_dates, n_symbols), index=dates, columns=symbols
    )


def _close(n_dates=25, n_symbols=10, seed=42):
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    log_rets = np.random.randn(n_dates, n_symbols) * 0.02
    log_prices = np.cumsum(log_rets, axis=0)
    return pd.DataFrame(100.0 * np.exp(log_prices), index=dates, columns=symbols)


# ══════════════════════════════════════════════════════════════════════
# build_factor_panel
# ══════════════════════════════════════════════════════════════════════


class TestBuildFactorPanel:
    def test_dict_input_with_factor_name(self):
        """Dict of DataFrames + matching factor name → returns the correct panel."""
        df1 = _panel(seed=1)
        df2 = _panel(seed=2)
        data = {"alpha": df1, "beta": df2}
        result = build_factor_panel(data, factor_name="beta")
        pd.testing.assert_frame_equal(result, df2)

    def test_dict_input_missing_factor_name(self):
        """Dict without factor_name → raises ValueError."""
        data = {"alpha": _panel()}
        with pytest.raises(ValueError, match="factor_name required"):
            build_factor_panel(data)

    def test_dict_input_key_error(self):
        """Dict with wrong factor_name → raises KeyError."""
        data = {"alpha": _panel()}
        with pytest.raises(KeyError, match="not found"):
            build_factor_panel(data, factor_name="beta")

    def test_dataframe_input_passthrough(self):
        """Plain DataFrame → returned as-is."""
        df = _panel()
        result = build_factor_panel(df)
        pd.testing.assert_frame_equal(result, df)

    def test_dataframe_multiindex_columns_with_name(self):
        """MultiIndex columns + factor_name → selects the right sub-column."""
        df = _panel(seed=1)
        inner = _panel(seed=99)
        multi = pd.concat({"raw": df, "norm": inner}, axis=1)
        result = build_factor_panel(multi, factor_name="norm")
        pd.testing.assert_frame_equal(result, inner)

    def test_multiindex_series(self):
        """MultiIndex Series (date, symbol) → unstacked DataFrame (values match)."""
        df = _panel()
        series = df.stack()
        series.index.names = ["date", "asset"]
        result = build_factor_panel(series)
        # unstack keeps values but may change index/column names
        pd.testing.assert_frame_equal(
            result.reset_index(drop=True),
            df.reset_index(drop=True),
            check_index_type=False,
            check_column_type=False,
            check_names=False,
        )

    def test_unsupported_type_raises(self):
        """int / list → raises TypeError."""
        with pytest.raises(TypeError, match="Unsupported input"):
            build_factor_panel(42)
        with pytest.raises(TypeError, match="Unsupported input"):
            build_factor_panel([1, 2, 3])


# ══════════════════════════════════════════════════════════════════════
# build_returns_panel
# ══════════════════════════════════════════════════════════════════════


class TestBuildReturnsPanel:
    def test_single_period_shape(self):
        """Single-period returns panel has expected shape."""
        close = _close(seed=1)
        rp = build_returns_panel(close, periods=[1])
        assert 1 in rp
        assert rp[1].shape[1] == close.shape[1]  # same symbols
        assert rp[1].shape[0] == close.shape[0] - 1  # last period shifted

    def test_multiple_periods(self):
        """Multiple periods give correct shapes."""
        close = _close(n_dates=30, seed=1)
        rp = build_returns_panel(close, periods=[1, 5, 10])
        assert set(rp.keys()) == {1, 5, 10}
        assert rp[1].shape[0] == 29
        assert rp[5].shape[0] == 25
        assert rp[10].shape[0] == 20

    def test_returns_calculation_correctness(self):
        """Forward return = close[t+1] / close[t] - 1."""
        close = pd.DataFrame(
            {"A": [100.0, 105.0, 110.0, 108.0]},
            index=pd.date_range("2024-01-01", periods=4, freq="D"),
        )
        rp = build_returns_panel(close, periods=[1])
        expected = pd.Series([0.05, 0.047619, -0.018182], name="A")
        pd.testing.assert_series_equal(
            rp[1].iloc[:, 0].reset_index(drop=True),
            expected.reset_index(drop=True),
            atol=1e-5,
        )

    def test_no_inf_in_output(self):
        """No inf/-inf in returns (replaced with NaN)."""
        close = _close(seed=1)
        rp = build_returns_panel(close, periods=[1])
        assert not np.any(np.isinf(rp[1].values))

    def test_empty_close(self):
        """Empty close → empty returns panel."""
        close = pd.DataFrame(index=pd.DatetimeIndex([]))
        rp = build_returns_panel(close, periods=[1])
        assert rp[1].empty


# ══════════════════════════════════════════════════════════════════════
# align_panels
# ══════════════════════════════════════════════════════════════════════


class TestAlignPanels:
    def test_aligned_basic(self):
        """Factor & returns with same dates/symbols → correctly aligned."""
        fp = _panel(n_dates=20, n_symbols=10, seed=1)
        rp = _panel(n_dates=20, n_symbols=10, seed=2)
        ff, rr = align_panels(fp, rp, min_stocks=5, min_dates=5)
        assert ff is not None
        assert ff.shape[0] >= 5
        assert ff.columns.tolist() == rr.columns.tolist()
        pd.testing.assert_index_equal(ff.index, rr.index)

    def test_aligned_dict_returns(self):
        """dict of return panels → each period aligned (constrained to min dates)."""
        fp = _panel(n_dates=20, n_symbols=10, seed=1)
        rp1 = _panel(n_dates=20, n_symbols=10, seed=2)
        rp5 = _panel(n_dates=16, n_symbols=10, seed=3)
        ff, rr = align_panels(fp, {1: rp1, 5: rp5}, min_stocks=5, min_dates=5)
        assert ff is not None
        assert set(rr.keys()) == {1, 5}
        # Both return panels are constrained to the same index (min of all)
        assert rr[1].index.equals(rr[5].index)
        # Factor index should align with return index
        assert ff.index.equals(rr[1].index)

    def test_insufficient_overlap_returns_none(self):
        """Not enough overlapping stocks → (None, None)."""
        fp = _panel(n_dates=10, n_symbols=5, seed=1)
        # Use many more symbols in returns so that after filtering,
        # factor columns that are in returns is highly constrained.
        # Make factor columns a subset of returns columns.
        fp.columns = [f"S{i:04d}" for i in range(5)]  # 5 stocks
        rp = _panel(n_dates=10, n_symbols=5, seed=2)  # also 5 stocks
        rp.columns = [f"S{i:04d}" for i in range(5)]
        # They DO overlap (both S0000-S0004), but we pass min_dates=100
        ff, rr = align_panels(fp, rp, min_stocks=1, min_dates=100)
        assert ff is None
        assert rr is None

    def test_align_panels_empty_factor(self):
        """Empty factor panel → (None, None)."""
        fp = _panel(n_dates=0, n_symbols=0, seed=1)
        rp = _panel(n_dates=10, n_symbols=5, seed=2)
        ff, rr = align_panels(fp, rp, min_stocks=2, min_dates=2)
        assert ff is None
        assert rr is None

    def test_align_panels_empty_returns_dict(self):
        """Empty returns dict → (None, None)."""
        fp = _panel(n_dates=10, n_symbols=5, seed=1)
        ff, rr = align_panels(fp, {}, min_stocks=2, min_dates=2)
        assert ff is None
        assert rr is None

    def test_align_panels_no_overlapping_columns(self):
        """No overlapping columns → empty-aligned panels."""
        fp = _panel(n_dates=10, n_symbols=5, seed=1)
        fp.columns = [f"X{i}" for i in range(5)]
        rp = _panel(n_dates=10, n_symbols=5, seed=2)
        rp.columns = [f"Y{i}" for i in range(5)]
        ff, rr = align_panels(fp, rp, min_stocks=1, min_dates=1)
        # With 0 overlapping columns, align_panels returns empty DataFrames
        # (not None), because the intersection code creates a 0-column result
        assert ff is not None
        assert rr is not None
        assert ff.shape[1] == 0  # no overlapping columns
        assert rr.shape[1] == 0


# ══════════════════════════════════════════════════════════════════════
# panel_to_multiindex / multiindex_to_panel
# ══════════════════════════════════════════════════════════════════════


class TestPanelMultiindex:
    def test_round_trip(self):
        """panel → multiindex → panel preserves values (rough shape)."""
        fp = _panel(n_dates=10, n_symbols=5, seed=1)
        s = panel_to_multiindex(fp, "test")
        restored = multiindex_to_panel(s)
        # NaN rows dropped then re-expanded; same number of symbols
        assert restored.shape[1] == fp.shape[1]
        # Non-NaN values survive
        common_idx = restored.index.intersection(fp.index)
        if len(common_idx):
            r = restored.loc[common_idx].reindex(columns=fp.columns, fill_value=np.nan)
            f = fp.loc[common_idx]
            pd.testing.assert_frame_equal(
                r.fillna(0),
                f.fillna(0),
                check_index_type=False,
                check_column_type=False,
            )

    def test_panel_to_multiindex_name(self):
        """panel_to_multiindex sets the series name correctly."""
        fp = _panel(n_dates=5, n_symbols=3, seed=1)
        s = panel_to_multiindex(fp, "momentum")
        assert s.name == "momentum"

    def test_panel_to_multiindex_index_names(self):
        """Index has correct names (date, asset)."""
        fp = _panel(n_dates=5, n_symbols=3, seed=1)
        s = panel_to_multiindex(fp)
        assert s.index.names == ["date", "symbol"]

    def test_panel_to_multiindex_removes_nan(self):
        """NaN values are dropped."""
        fp = _panel(n_dates=5, n_symbols=3, seed=1)
        fp.iloc[0, 0] = np.nan
        fp.iloc[2, 1] = np.nan
        s = panel_to_multiindex(fp, "test")
        assert not s.isna().any()

    def test_panel_to_multiindex_all_nan(self):
        """All NaN → empty series."""
        dates = pd.date_range("2024-01-01", periods=5)
        fp = pd.DataFrame(np.nan, index=dates, columns=["A", "B", "C"])
        s = panel_to_multiindex(fp, "test")
        assert s.empty

    def test_multiindex_to_panel_empty(self):
        """Empty series → empty DataFrame."""
        idx = pd.MultiIndex.from_tuples([], names=["date", "symbol"])
        s = pd.Series([], dtype=float, index=idx)
        panel = multiindex_to_panel(s)
        assert panel.empty

    def test_multiindex_to_panel_single_value(self):
        """Single non-NaN value → 1×1 DataFrame."""
        idx = pd.MultiIndex.from_tuples([("2024-01-01", "A")], names=["date", "symbol"])
        s = pd.Series([3.14], index=idx)
        panel = multiindex_to_panel(s)
        assert panel.shape == (1, 1)
        assert panel.loc["2024-01-01", "A"] == 3.14


# ══════════════════════════════════════════════════════════════════════
# align_panels — dict 分支边缘场景
# ══════════════════════════════════════════════════════════════════════


class TestAlignPanelsDictEdge:
    def test_dict_single_period(self):
        """Single period in dict → aligns correctly."""
        fp = _panel(n_dates=20, n_symbols=10, seed=1)
        rp = _panel(n_dates=20, n_symbols=10, seed=2)
        ff, rr = align_panels(fp, {1: rp}, min_stocks=2, min_dates=2)
        assert ff is not None
        assert list(rr.keys()) == [1]
        assert ff.index.equals(rr[1].index)
        assert ff.columns.tolist() == rr[1].columns.tolist()

    def test_dict_no_common_dates(self):
        """No date overlap between factor and returns → (None, None)."""
        fp = _panel(n_dates=10, n_symbols=5, seed=1)
        dates = pd.date_range("2030-01-01", periods=10, freq="D")
        rp = pd.DataFrame(np.random.randn(10, 5), index=dates, columns=fp.columns)
        ff, rr = align_panels(fp, {1: rp}, min_stocks=1, min_dates=1)
        assert ff is None
        assert rr is None

    def test_dict_no_common_symbols(self):
        """No overlapping symbols between factor and returns → (None, None)."""
        fp = _panel(n_dates=10, n_symbols=5, seed=1)
        rp = _panel(n_dates=10, n_symbols=5, seed=2)
        rp.columns = [f"T{i:04d}" for i in range(5)]
        ff, rr = align_panels(fp, {1: rp}, min_stocks=1, min_dates=1)
        assert ff is None
        assert rr is None

    def test_dict_fewer_dates_than_min_dates(self):
        """Fewer common dates than min_dates → (None, None)."""
        fp = _panel(n_dates=5, n_symbols=10, seed=1)
        rp = _panel(n_dates=5, n_symbols=10, seed=2)
        ff, rr = align_panels(fp, {1: rp}, min_stocks=1, min_dates=10)
        assert ff is None
        assert rr is None

    def test_dict_exactly_min_dates(self):
        """Exactly min_dates → passes (boundary)."""
        fp = _panel(n_dates=10, n_symbols=10, seed=1)
        rp = _panel(n_dates=10, n_symbols=10, seed=2)
        ff, _rr = align_panels(fp, {1: rp}, min_stocks=1, min_dates=10)
        assert ff is not None
        assert len(ff) == 10

    def test_dict_nan_factor_filters_dates(self):
        """NaN in factor → those dates filtered via min_stocks."""
        fp = _panel(n_dates=10, n_symbols=5, seed=1)
        rp = _panel(n_dates=10, n_symbols=5, seed=2)
        # First 3 dates: only stock S0004 has data (< min_stocks=2)
        fp.iloc[0:3, :4] = np.nan
        ff, rr = align_panels(fp, {1: rp}, min_stocks=2, min_dates=5)
        assert ff is not None
        # 10 dates - 3 filtered = 7 survive
        assert len(ff) == 7
        assert rr[1].index.equals(ff.index)

    def test_dict_custom_periods(self):
        """Custom periods parameter selects a subset of dict keys."""
        fp = _panel(n_dates=20, n_symbols=10, seed=1)
        rp1 = _panel(n_dates=20, n_symbols=10, seed=2)
        rp5 = _panel(n_dates=16, n_symbols=10, seed=3)
        rp20 = _panel(n_dates=5, n_symbols=10, seed=4)
        ff, rr = align_panels(
            fp,
            {1: rp1, 5: rp5, 20: rp20},
            min_stocks=5,
            min_dates=5,
            periods=[1, 5],
        )
        assert ff is not None
        assert set(rr.keys()) == {1, 5}  # only selected periods
        assert 20 not in rr
        # Both periods constrained to same index (min of 1 and 5 = 16 dates)
        assert rr[1].index.equals(rr[5].index)
        assert len(rr[1]) == 16

    def test_dict_non_overlapping_date_ranges(self):
        """Two periods with completely different date ranges → (None, None)."""
        fp = _panel(n_dates=10, n_symbols=5, seed=1)
        dates1 = pd.date_range("2024-01-01", periods=10, freq="D")
        dates2 = pd.date_range("2025-01-01", periods=10, freq="D")
        rp1 = pd.DataFrame(np.random.randn(10, 5), index=dates1, columns=fp.columns)
        rp2 = pd.DataFrame(np.random.randn(10, 5), index=dates2, columns=fp.columns)
        # rp1 and rp2 share no dates with each other
        # common_dates across all = fp ∩ rp1 ∩ rp2 = 2024 dates ∩ 2024 dates ∩ 2025 dates = empty
        ff, rr = align_panels(fp, {1: rp1, 5: rp2}, min_stocks=1, min_dates=1)
        assert ff is None
        assert rr is None


# ══════════════════════════════════════════════════════════════════════
# align_panels — DataFrame 分支边缘场景
# ══════════════════════════════════════════════════════════════════════


class TestAlignPanelsDfEdge:
    def test_df_fewer_dates_than_min_dates(self):
        """After valid_dates filter, fewer dates than min_dates → (None, None)."""
        fp = _panel(n_dates=10, n_symbols=5, seed=1)
        rp = _panel(n_dates=10, n_symbols=5, seed=2)
        ff, rr = align_panels(fp, rp, min_stocks=1, min_dates=100)
        assert ff is None
        assert rr is None

    def test_df_exactly_min_dates(self):
        """Exactly min_dates → passes (boundary)."""
        fp = _panel(n_dates=10, n_symbols=5, seed=1)
        rp = _panel(n_dates=10, n_symbols=5, seed=2)
        ff, rr = align_panels(fp, rp, min_stocks=1, min_dates=10)
        assert ff is not None
        assert rr is not None
        assert len(ff) == 10
        assert len(rr) == 10

    def test_df_one_less_than_min_dates(self):
        """One less than min_dates → (None, None) (boundary)."""
        fp = _panel(n_dates=9, n_symbols=5, seed=1)
        rp = _panel(n_dates=9, n_symbols=5, seed=2)
        ff, rr = align_panels(fp, rp, min_stocks=1, min_dates=10)
        assert ff is None
        assert rr is None

    def test_df_empty_returns_panel(self):
        """Empty returns DataFrame (index but no columns) → empty aligned DataFrames."""
        fp = _panel(n_dates=10, n_symbols=5, seed=1)
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        rp = pd.DataFrame(index=dates)
        ff, rr = align_panels(fp, rp, min_stocks=1, min_dates=1)
        # rp has no common columns → intersection produces 0-column result
        assert ff is not None
        assert rr is not None
        assert ff.shape[1] == 0  # no common columns
        assert rr.shape[1] == 0

    def test_df_nan_columns_survive(self):
        """NaN column names in factor/returns -> alignment doesn't crash (NaN survives intersection)."""
        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        cols = ["A", "B", float("nan"), "D", "E"]
        fp = pd.DataFrame(np.random.randn(20, 5), index=dates, columns=cols)
        rp = pd.DataFrame(np.random.randn(20, 5), index=dates, columns=cols)
        ff, rr = align_panels(fp, rp, min_stocks=2, min_dates=2)
        assert ff is not None
        assert rr is not None
        assert ff.shape[1] == 5  # all 5 columns survive
        assert (
            float("nan") in ff.columns
        )  # NaN survives pandas intersection when both sides have it
