import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation import QualityGate, align_panels, build_factor_panel, build_returns_panel


class TestDataFormats:
    def test_numpy_array_input_quality_gate(self):
        arr = np.random.randn(100, 50)
        dates = pd.date_range("2024-01-01", periods=100)
        symbols = [f"S{i:04d}" for i in range(50)]
        close = pd.DataFrame(
            np.abs(np.random.randn(100, 50).cumsum(axis=0) + 100),
            index=dates, columns=symbols,
        )
        rp = build_returns_panel(close, periods=[1])
        qg = QualityGate()
        with pytest.raises(AttributeError):
            qg.validate_factor(arr, rp)

    def test_dict_of_series_input(self):
        dates = pd.date_range("2024-01-01", periods=50)
        data = {
            "A": pd.Series(np.random.randn(50), index=dates, name="A"),
            "B": pd.Series(np.random.randn(50), index=dates, name="B"),
        }
        with pytest.raises((ValueError, TypeError)):
            build_factor_panel(data)

    def test_multiindex_columns_extract_factor(self):
        dates = pd.date_range("2024-01-01", periods=50)
        symbols = ["A", "B", "C"]
        cols = pd.MultiIndex.from_product([["ma5", "rsi"], symbols])
        df = pd.DataFrame(np.random.randn(50, 6), index=dates, columns=cols)
        panel = build_factor_panel(df, factor_name="ma5")
        assert panel.shape == (50, 3)
        assert set(panel.columns) == {"A", "B", "C"}

    def test_multiindex_columns_missing_factor(self):
        dates = pd.date_range("2024-01-01", periods=50)
        symbols = ["A", "B"]
        cols = pd.MultiIndex.from_product([["ma5"], symbols])
        df = pd.DataFrame(np.random.randn(50, 2), index=dates, columns=cols)
        with pytest.raises(KeyError, match="nonexistent"):
            build_factor_panel(df, factor_name="nonexistent")

    def test_weekly_frequency(self):
        dates = pd.date_range("2024-01-01", periods=60, freq="W")
        symbols = [f"S{i:04d}" for i in range(50)]
        fp = pd.DataFrame(np.random.randn(60, 50), index=dates, columns=symbols)
        close = pd.DataFrame(
            np.abs(np.random.randn(60, 50).cumsum(axis=0) + 100),
            index=dates, columns=symbols,
        )
        rp = build_returns_panel(close, periods=[1])
        qg = QualityGate()
        result = qg.validate_factor(fp, rp)
        assert result.status in ("PASSED", "WARNING", "FAILED")

    def test_monthly_frequency(self):
        dates = pd.date_range("2024-01-01", periods=60, freq="ME")
        symbols = [f"S{i:04d}" for i in range(50)]
        fp = pd.DataFrame(np.random.randn(60, 50), index=dates, columns=symbols)
        close = pd.DataFrame(
            np.abs(np.random.randn(60, 50).cumsum(axis=0) + 100),
            index=dates, columns=symbols,
        )
        rp = build_returns_panel(close, periods=[1])
        qg = QualityGate()
        result = qg.validate_factor(fp, rp)
        assert result.status in ("PASSED", "WARNING", "FAILED")

    def test_non_uniform_time_intervals(self):
        dates = pd.to_datetime([
            "2024-01-02", "2024-01-03", "2024-01-05",
            "2024-01-08", "2024-01-09", "2024-01-10",
            "2024-01-12", "2024-01-15", "2024-01-16",
            "2024-01-17",
        ] + [
            f"2024-01-{d:02d}" for d in range(18, 29)
        ] + [
            f"2024-02-{d:02d}" for d in range(1, 29)
        ] + [
            f"2024-03-{d:02d}" for d in range(1, 30)
        ])
        n = len(dates)
        symbols = [f"S{i:04d}" for i in range(50)]
        fp = pd.DataFrame(np.random.randn(n, 50), index=dates, columns=symbols)
        close = pd.DataFrame(
            np.abs(np.random.randn(n, 50).cumsum(axis=0) + 100),
            index=dates, columns=symbols,
        )
        rp = build_returns_panel(close, periods=[1])
        qg = QualityGate()
        result = qg.validate_factor(fp, rp)
        assert result.status in ("PASSED", "WARNING", "FAILED")

    def test_string_date_index_build_factor_panel(self):
        dates = [f"2024-01-{d:02d}" for d in range(1, 31)]
        symbols = ["A", "B", "C"]
        df = pd.DataFrame(np.random.randn(30, 3), index=dates, columns=symbols)
        panel = build_factor_panel(df)
        assert panel.shape == (30, 3)

    def test_string_date_index_align_panels(self):
        dates = [f"2024-01-{d:02d}" for d in range(1, 31)]
        symbols = ["A", "B", "C"]
        fp = pd.DataFrame(np.random.randn(30, 3), index=dates, columns=symbols)
        rp = pd.DataFrame(np.random.randn(30, 3), index=dates, columns=symbols)
        afp, arp = align_panels(fp, rp, min_stocks=2)
        assert len(afp) > 0
        assert len(arp) > 0

    def test_single_stock_time_series(self):
        dates = pd.date_range("2024-01-01", periods=500)
        fp = pd.DataFrame(
            np.random.randn(500), index=dates, columns=["STOCK_A"],
        )
        close = pd.DataFrame(
            np.abs(np.random.randn(500).cumsum() + 100),
            index=dates, columns=["STOCK_A"],
        )
        rp = build_returns_panel(close, periods=[1])
        qg = QualityGate({"min_periods": 30, "groups": 2})
        result = qg.validate_factor(fp, rp)
        assert result.status in ("PASSED", "WARNING", "FAILED")

    def test_integer_column_names_align_panels(self):
        dates = pd.date_range("2024-01-01", periods=100)
        symbols = list(range(50))
        fp = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        rp = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        afp, arp = align_panels(fp, rp, min_stocks=10)
        assert len(afp.columns) == 50
        assert len(arp.columns) == 50

    def test_integer_column_names_build_returns_panel(self):
        dates = pd.date_range("2024-01-01", periods=50)
        symbols = list(range(20))
        close = pd.DataFrame(
            np.abs(np.random.randn(50, 20).cumsum(axis=0) + 100),
            index=dates, columns=symbols,
        )
        rp = build_returns_panel(close, periods=[1, 5])
        assert 1 in rp
        assert 5 in rp
        assert rp[1].columns.tolist() == symbols

    def test_wide_data_1000_cols_10_rows(self):
        dates = pd.date_range("2024-01-01", periods=10)
        symbols = [f"S{i:04d}" for i in range(1000)]
        fp = pd.DataFrame(np.random.randn(10, 1000), index=dates, columns=symbols)
        close = pd.DataFrame(
            np.abs(np.random.randn(10, 1000).cumsum(axis=0) + 100),
            index=dates, columns=symbols,
        )
        rp = build_returns_panel(close, periods=[1])
        qg = QualityGate({"min_periods": 5})
        result = qg.validate_factor(fp, rp)
        assert result.status in ("PASSED", "WARNING", "FAILED")

    def test_tall_data_10_cols_5000_rows(self):
        dates = pd.date_range("2020-01-01", periods=5000)
        symbols = [f"S{i:04d}" for i in range(10)]
        fp = pd.DataFrame(np.random.randn(5000, 10), index=dates, columns=symbols)
        close = pd.DataFrame(
            np.abs(np.random.randn(5000, 10).cumsum(axis=0) + 100),
            index=dates, columns=symbols,
        )
        rp = build_returns_panel(close, periods=[1])
        qg = QualityGate({"min_periods": 30})
        result = qg.validate_factor(fp, rp)
        assert result.status in ("PASSED", "WARNING", "FAILED")

    def test_empty_returns_panel_align(self):
        """全 NaN 收益面板 → 对齐后应为空（无有效数据可对齐）。"""
        dates = pd.date_range("2024-01-01", periods=100)
        symbols = [f"S{i:04d}" for i in range(50)]
        fp = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        rp = pd.DataFrame(index=dates, columns=symbols, dtype=float)
        afp, arp = align_panels(fp, rp, min_stocks=10)
        assert len(afp) == 0
        assert len(arp) == 0

    def test_typed_dict_factor_result_simulation(self):
        dates = pd.date_range("2024-01-01", periods=50)
        symbols = ["A", "B", "C"]
        factor_df = pd.DataFrame(np.random.randn(50, 3), index=dates, columns=symbols)
        factor_result_data = {"ma5": factor_df}
        panel = build_factor_panel(factor_result_data, factor_name="ma5")
        assert panel.shape == (50, 3)
        pd.testing.assert_frame_equal(panel, factor_df)
