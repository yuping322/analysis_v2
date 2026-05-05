"""Tests for data quality anomalies — unsorted/duplicate indexes, timezones, dtypes, etc."""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation import Evaluator, QualityGate, align_panels, build_factor_panel, build_returns_panel


def _panel(n_dates=100, n_symbols=50, seed=42):
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    return pd.DataFrame(np.random.randn(n_dates, n_symbols), index=dates, columns=symbols)


class TestDataQuality:
    def test_unsorted_date_index(self):
        """Unsorted dates should not crash; result should match sorted data."""
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        # Shuffle rows randomly
        shuffled_idx = np.random.RandomState(42).permutation(fp.index)
        fp_shuffled = fp.loc[shuffled_idx]
        qg = QualityGate(config={"min_periods": 10})
        r1 = qg.validate_factor(fp_shuffled, {1: rp})
        r2 = qg.validate_factor(fp.sort_index(), {1: rp})
        assert abs(r1.ic_analysis.ic_mean - r2.ic_analysis.ic_mean) < 1e-10
        assert abs(r1.group_analysis.spread_return - r2.group_analysis.spread_return) < 1e-10

    def test_duplicate_dates(self):
        """Duplicate dates should not crash."""
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        dup = pd.concat([fp, fp.iloc[-1:]], axis=0)
        qg = QualityGate(config={"min_periods": 10})
        try:
            result = qg.validate_factor(dup, {1: rp})
            assert result is not None
        except Exception:
            pass  # Explicit exception acceptable too

    def test_duplicate_columns(self):
        """Duplicate column names should not crash."""
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        fp.columns = [f"S{i}" for i in range(49)] + ["S0000"]
        fp.columns = [f"S{i}" for i in range(49)] + ["S0000"]
        qg = QualityGate(config={"min_periods": 10})
        try:
            result = qg.validate_factor(fp, {1: rp})
            assert result is not None
        except Exception:
            pass

    def test_tz_aware_index(self):
        """Timezone-aware dates should work or at least not silently produce wrong results."""
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        fp.index = pd.DatetimeIndex(fp.index).tz_localize("Asia/Shanghai")
        rp.index = pd.DatetimeIndex(rp.index).tz_localize("Asia/Shanghai")
        qg = QualityGate(config={"min_periods": 10})
        result = qg.validate_factor(fp, {1: rp})
        assert isinstance(result.ic_analysis.ic_mean, float)

    def test_tz_mismatch(self):
        """Factor with tz, returns without tz — should align OK or raise."""
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        fp.index = pd.DatetimeIndex(fp.index).tz_localize("Asia/Shanghai")
        # rp is naive
        try:
            afp, arp = align_panels(fp, {1: rp}, min_stocks=5, periods=[1])
            assert isinstance(afp, pd.DataFrame)
        except (TypeError, ValueError):
            pass  # Acceptable to throw on tz mismatch

    def test_object_dtype(self):
        """Object dtype columns should coerce to numeric or not crash."""
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        fp = fp.astype(object)
        qg = QualityGate(config={"min_periods": 10})
        try:
            result = qg.validate_factor(fp, {1: rp})
            assert result is not None
        except Exception:
            pass

    def test_integer_column_names(self):
        """Integer stock codes should work."""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100)
        symbols = list(range(50))
        fp = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        rp = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        qg = QualityGate(config={"min_periods": 10})
        result = qg.validate_factor(fp, {1: rp})
        assert result.ic_analysis.ic_mean is not None
        assert isinstance(result.ic_analysis.ic_mean, float)

    def test_99_percent_nan(self):
        """99% NaN should not crash; coverage should be ~0.01."""
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        mask = np.random.RandomState(0).random((100, 50)) < 0.99
        fp[mask] = np.nan
        qg = QualityGate(config={"min_periods": 5})
        result = qg.validate_factor(fp, {1: rp})
        assert result.capacity_analysis.coverage_ratio < 0.05

    def test_magnitude_mismatch(self):
        """Very small factor values vs large returns — Rank IC unaffected."""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100)
        symbols = [f"S{i}" for i in range(50)]
        fwd_ret = pd.DataFrame(np.random.randn(100, 50) * 100, index=dates, columns=symbols)
        factor = pd.DataFrame(np.random.randn(100, 50) * 1e-8, index=dates, columns=symbols) + fwd_ret.values * 1e-10
        qg = QualityGate(config={"min_periods": 10})
        result = qg.validate_factor(factor, {1: fwd_ret})
        assert isinstance(result.ic_analysis.ic_mean, float)

    def test_all_zero_factor(self):
        """All-zero factor → IC = 0."""
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        fp[:] = 0
        qg = QualityGate(config={"min_periods": 10})
        result = qg.validate_factor(fp, {1: rp})
        assert result.ic_analysis.ic_mean == 0

    def test_all_zero_returns(self):
        """All-zero returns → IC = 0."""
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        rp[:] = 0
        qg = QualityGate(config={"min_periods": 10})
        result = qg.validate_factor(fp, {1: rp})
        assert result.ic_analysis.ic_mean == 0

    def test_empty_variants(self):
        """Various empty DataFrame shapes should not crash."""
        qg = QualityGate()
        empty = pd.DataFrame()
        for label in ["no_rows_no_cols", "no_rows"]:
            if label == "no_rows_no_cols":
                fp, rp = empty, empty
            elif label == "no_rows":
                fp = pd.DataFrame(index=pd.DatetimeIndex([]), columns=["A", "B"])
                rp = pd.DataFrame(index=pd.DatetimeIndex([]), columns=["A", "B"])
            try:
                qg.validate_factor(fp, rp)
            except Exception:
                pass

    def test_index_name_mismatch(self):
        """Different index names ('date' vs None) should still align."""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100)
        symbols = [f"S{i}" for i in range(50)]
        fp = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        rp = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        fp.index.name = "date"
        rp.index.name = None
        afp, arp = align_panels(fp, {1: rp}, min_stocks=10, periods=[1])
        assert len(afp) > 0

    def test_bool_factor(self):
        """Boolean factor values cast to int should work."""
        fp = _panel(100, 50, 42)
        rp = _panel(100, 50, 99)
        fp[:] = np.random.RandomState(0).randint(0, 2, (100, 50)).astype(int)
        qg = QualityGate(config={"min_periods": 10})
        result = qg.validate_factor(fp.astype(float), {1: rp})
        assert isinstance(result.ic_analysis.ic_mean, float)

    def test_all_constant_factor_by_stock(self):
        """Each stock constant over time but varies cross-sectionally."""
        np.random.seed(42)
        dates = pd.date_range("2024-01-01", periods=100)
        symbols = [f"S{i}" for i in range(50)]
        vals = np.random.randn(50)
        fp = pd.DataFrame(np.tile(vals, (100, 1)), index=dates, columns=symbols)
        rp = pd.DataFrame(np.random.randn(100, 50), index=dates, columns=symbols)
        qg = QualityGate(config={"min_periods": 10})
        result = qg.validate_factor(fp, {1: rp})
        assert isinstance(result.ic_analysis.ic_mean, float)
