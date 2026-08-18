import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors.transforms import neutralize, rank, winsorize, zscore


def _series(values: list, name: str = "x") -> pd.Series:
    return pd.Series(
        values,
        index=pd.Index([f"S{i}" for i in range(len(values))], name="symbol"),
        name=name,
    )


class TestRank:
    def test_highest_rank_is_0(self):
        s = _series([1.0, 2.0, 3.0, 100.0])
        r = rank(s)
        # rankdata gives [1,2,3,4], 1 - /4 = [0.75, 0.5, 0.25, 0.0]
        assert r["S3"] == pytest.approx(0.0)  # 100 largest → rank 0
        assert r["S0"] == pytest.approx(0.75)  # 1 smallest → rank 0.75

    def test_all_nan(self):
        assert rank(_series([np.nan, np.nan])).isna().all()

    def test_mixed_nan(self):
        r = rank(_series([1.0, np.nan, 3.0, 4.0]))
        assert r.isna()["S1"]
        assert r["S3"] == pytest.approx(0.0)

    def test_ties(self):
        r = rank(_series([5.0, 5.0, 3.0]))
        assert r["S2"] == pytest.approx(1.0 - 1.0 / 3.0)  # smallest → highest rank
        assert r["S0"] == r["S1"]

    def test_single_element(self):
        """Single element: n=1 → rank 1 → 1-1/1 = 0"""
        r = rank(_series([42.0]))
        assert r["S0"] == pytest.approx(0.0)

    def test_float_dtype(self):
        assert rank(_series([1.5, 2.5, 3.5])).dtype == np.float64


class TestZScore:
    def test_standardizes(self):
        z = zscore(_series([1.0, 2.0, 3.0, 4.0, 5.0]))
        assert z.mean() == pytest.approx(0.0, abs=1e-14)
        assert z.std(ddof=0) == pytest.approx(1.0, abs=1e-14)

    def test_constant(self):
        z = zscore(_series([5.0, 5.0, 5.0, 5.0, 5.0]))
        assert (z == 0.0).all()

    def test_too_few_finite(self):
        assert zscore(_series([1.0, np.nan, np.nan, np.nan])).isna().all()

    def test_preserves_nan(self):
        z = zscore(_series([1.0, np.nan, 5.0, 9.0]))
        assert z.isna()["S1"]

    def test_float_dtype(self):
        assert zscore(_series([1.5, 2.5, 3.5])).dtype == np.float64

    def test_single_element(self):
        assert zscore(_series([42.0])).isna().all()


class TestWinsorize:
    def test_clips_extremes(self):
        s = _series([1.0, 2.0, 3.0, 100.0, 200.0])
        w = winsorize(s, limits=(0.1, 0.1))
        lo = np.quantile([1.0, 2.0, 3.0, 100.0, 200.0], 0.1)
        hi = np.quantile([1.0, 2.0, 3.0, 100.0, 200.0], 0.9)
        assert w["S0"] == pytest.approx(lo)
        assert w["S4"] == pytest.approx(hi)

    def test_all_nan(self):
        assert winsorize(_series([np.nan, np.nan])).isna().all()

    def test_preserves_nan(self):
        w = winsorize(_series([1.0, np.nan, 3.0, 100.0]))
        assert w.isna()["S1"]

    def test_middle_untouched(self):
        w = winsorize(_series([20.0, 21.0, 22.0, 23.0, 24.0]), limits=(0.1, 0.1))
        assert w["S2"] == 22.0

    def test_single_element(self):
        assert winsorize(_series([42.0]))["S0"] == 42.0


class TestNeutralize:
    def test_perfect_dependence(self):
        s = _series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        f = _series([2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0], name="f")
        n = neutralize(s, [f])
        assert n.std() < 1e-10

    def test_too_few_samples(self):
        assert neutralize(_series([1.0, 2.0]), [_series([3.0, 4.0])]).isna().all()

    def test_preserves_nan_positions(self):
        s = _series([1.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0])
        f = _series(
            [2.0, 4.0, np.nan, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0]
        )
        n = neutralize(s, [f])
        assert n.isna()["S1"]
        assert n.isna()["S2"]
        assert np.isfinite(n["S11"])

    def test_multiple_factors(self):
        s = _series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        f1 = _series(
            [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0], name="f1"
        )
        f2 = _series(
            [3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 27.0, 30.0], name="f2"
        )
        n = neutralize(s, [f1, f2])
        assert n.std() < 1e-10

    def test_empty_series(self):
        s = pd.Series([], dtype=float)
        assert neutralize(s, [s]).isna().all()
