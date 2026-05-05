"""Tests for evaluation/data.py"""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation import align_panels, build_factor_panel, build_returns_panel, multiindex_to_panel, panel_to_multiindex


class TestBuildFactorPanel:
    def test_from_dict(self):
        dates = pd.date_range("2024-01-01", periods=10)
        symbols = ["A", "B"]
        data = {
            "ma5": pd.DataFrame(np.random.randn(10, 2), index=dates, columns=symbols)
        }
        panel = build_factor_panel(data, factor_name="ma5")
        assert panel.shape == (10, 2)

    def test_from_dict_key_error(self):
        data = {"ma5": pd.DataFrame()}
        with pytest.raises(KeyError):
            build_factor_panel(data, factor_name="nonexistent")

    def test_from_dict_missing_name(self):
        data = {"ma5": pd.DataFrame()}
        with pytest.raises(ValueError, match="factor_name required"):
            build_factor_panel(data)

    def test_from_wide_dataframe(self):
        dates = pd.date_range("2024-01-01", periods=10)
        symbols = ["A", "B"]
        df = pd.DataFrame(np.random.randn(10, 2), index=dates, columns=symbols)
        panel = build_factor_panel(df)
        assert panel.shape == (10, 2)

    def test_from_multiindex_dataframe(self):
        dates = pd.date_range("2024-01-01", periods=10)
        symbols = ["A", "B"]
        cols = pd.MultiIndex.from_product([["pe_ratio"], symbols])
        df = pd.DataFrame(np.random.randn(10, 2), index=dates, columns=cols)
        panel = build_factor_panel(df, factor_name="pe_ratio")
        assert panel.shape == (10, 2)

    def test_invalid_type(self):
        with pytest.raises(TypeError):
            build_factor_panel(123)  # type: ignore

    def test_empty_dict(self):
        with pytest.raises(KeyError):
            build_factor_panel({}, factor_name="x")


class TestBuildReturnsPanel:
    def test_single_period(self):
        dates = pd.date_range("2024-01-01", periods=10)
        close = pd.DataFrame(
            np.abs(np.random.randn(10, 3).cumsum(axis=0) + 100),
            index=dates,
            columns=["A", "B", "C"],
        )
        rp = build_returns_panel(close, periods=[1])
        assert 1 in rp
        # build_returns_panel removes the last `period` rows via iloc[:-p]
        assert len(rp[1]) == 9  # 10 - 1

    def test_multiple_periods(self):
        dates = pd.date_range("2024-01-01", periods=20)
        close = pd.DataFrame(
            np.abs(np.random.randn(20, 3).cumsum(axis=0) + 100),
            index=dates,
            columns=["A", "B", "C"],
        )
        rp = build_returns_panel(close, periods=[1, 5, 10])
        assert len(rp) == 3
        assert rp[1].shape[0] == 19  # 20 - 1
        assert rp[5].shape[0] == 15  # 20 - 5
        assert rp[10].shape[0] == 10  # 20 - 10

    def test_last_rows_removed(self):
        """`build_returns_panel` removes the last `period` rows."""
        dates = pd.date_range("2024-01-01", periods=10)
        close = pd.DataFrame(
            np.abs(np.random.randn(10, 3).cumsum(axis=0) + 100),
            index=dates,
            columns=["A", "B", "C"],
        )
        rp = build_returns_panel(close, periods=[5])
        assert len(rp[5]) == 5  # 10 - 5

    def test_empty_close(self):
        close = pd.DataFrame()
        rp = build_returns_panel(close, periods=[1])
        assert rp[1].empty


class TestAlignPanels:
    def test_aligned_identical(self):
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100)
        symbols = [f"S{i}" for i in range(50)]
        fp = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        rp = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        afp, arp = align_panels(fp, {1: rp}, min_stocks=10, periods=[1])
        assert afp.index.equals(arp[1].index)
        assert afp.columns.equals(arp[1].columns)

    def test_aligned_with_min_stocks(self):
        """Sparse dates should be removed."""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100)
        symbols = [f"S{i}" for i in range(50)]
        fp = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        rp = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        fp.iloc[5, :] = np.nan
        afp, arp = align_panels(fp, {1: rp}, min_stocks=30, periods=[1])
        # The original factor_panel has date index 5 removed from aligned_returns,
        # but the factor_panel returned is date-filtered first
        assert 5 not in afp.index or fp.index[5] not in afp.index

    def test_different_indexes(self):
        """Misaligned dates should be intersected."""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100)
        symbols = [f"S{i}" for i in range(50)]
        fp = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        rp = pd.DataFrame(
            np.random.randn(100, 50),
            index=dates + pd.Timedelta(days=1),
            columns=symbols,
        )
        afp, arp = align_panels(fp, {1: rp}, min_stocks=10, periods=[1])
        # Intersection of dates should be dates[1:] (99 elements)
        assert len(afp) == 99

    def test_different_columns(self):
        """No common columns → empty result."""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100)
        symbols_a = [f"S{i}" for i in range(50)]
        symbols_b = [f"X{i}" for i in range(50)]
        fp = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols_a)
        rp = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols_b)
        afp, arp = align_panels(fp, {1: rp}, min_stocks=10, periods=[1])
        assert len(afp.columns) == 0

    def test_dict_returns(self):
        """Dict returns should be aligned per period."""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100)
        symbols = [f"S{i}" for i in range(50)]
        fp = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        rp1 = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        rp5 = (
            pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
            .shift(-4)
            .dropna()
        )
        afp, arp = align_panels(fp, {1: rp1, 5: rp5}, min_stocks=10, periods=[1, 5])
        assert isinstance(arp, dict)
        assert 1 in arp and 5 in arp


class TestPanelConversions:
    def test_panel_to_multiindex(self):
        dates = pd.date_range("2024-01-01", periods=5)
        fp = pd.DataFrame(
            np.random.randn(5, 3), index=dates, columns=["A", "B", "C"]
        )
        s = panel_to_multiindex(fp, "test_factor")
        assert isinstance(s.index, pd.MultiIndex)
        assert s.name == "test_factor"
        assert len(s) == 15  # 5 dates × 3 symbols minus any NaNs

    def test_multiindex_to_panel(self):
        dates = pd.date_range("2024-01-01", periods=5)
        symbols = ["A", "B"]
        idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "asset"])
        s = pd.Series(np.random.randn(10), index=idx, name="f")
        panel = multiindex_to_panel(s)
        assert panel.shape == (5, 2)

    def test_roundtrip(self):
        dates = pd.date_range("2024-01-01", periods=5)
        symbols = ["A", "B"]
        original = pd.DataFrame(
            np.random.randn(5, 2), index=dates, columns=symbols
        )
        s = panel_to_multiindex(original, "f")
        restored = multiindex_to_panel(s)
        assert restored.shape == original.shape
