"""Edge-case tests for expression/functions.py modifications.

Tests the FOUR key changes:
1. REF/DIFF: negative n raises ValueError
2. EVERY/EXIST: NaN-tolerant window evaluation
3. CROSS: NaN tolerance (False instead of NaN for first row)
4. Bollinger shortcut consistency
"""

import numpy as np
import pandas as pd
import pytest


class TestRefDiffValidation:
    """REF/DIFF now rejects negative lag parameters."""

    def test_ref_negative_n_raises(self):
        from analysis_v2.factors.expression.functions import REF

        s = pd.Series([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="REF: n must be >= 0"):
            REF(s, -1)

    def test_ref_zero_n_works(self):
        """REF with n=0 should return the series itself (shift 0)."""
        from analysis_v2.factors.expression.functions import REF

        s = pd.Series([1.0, 2.0, 3.0])
        result = REF(s, 0)
        pd.testing.assert_series_equal(result, s)

    def test_ref_positive_n_works(self):
        from analysis_v2.factors.expression.functions import REF

        s = pd.Series([1.0, 2.0, 3.0])
        result = REF(s, 1)
        expected = pd.Series([np.nan, 1.0, 2.0])
        pd.testing.assert_series_equal(result, expected)

    def test_diff_negative_n_raises(self):
        from analysis_v2.factors.expression.functions import DIFF

        s = pd.Series([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="DIFF: n must be >= 0"):
            DIFF(s, -1)

    def test_diff_zero_n_works(self):
        from analysis_v2.factors.expression.functions import DIFF

        s = pd.Series([1.0, 2.0, 5.0])
        result = DIFF(s, 0)
        expected = pd.Series([0.0, 0.0, 0.0])
        pd.testing.assert_series_equal(result, expected)

    def test_diff_large_n_works(self):
        """DIFF with n larger than series length should return NaN."""
        from analysis_v2.factors.expression.functions import DIFF

        s = pd.Series([1.0, 2.0, 3.0])
        result = DIFF(s, 10)
        assert result.isna().all()

    def test_ref_large_n_works(self):
        """REF with n larger than series length should return all NaN."""
        from analysis_v2.factors.expression.functions import REF

        s = pd.Series([1.0, 2.0, 3.0])
        result = REF(s, 10)
        assert result.isna().all()


class TestEveryExistNaN:
    """EVERY/EXIST are now NaN-tolerant: evaluate over valid values."""

    def test_every_all_nan_window(self):
        """EVERY with all-NaN window should return NaN."""
        from analysis_v2.factors.expression.functions import EVERY

        cond = pd.Series([np.nan, np.nan, np.nan, True, True])
        result = EVERY(cond, 3)
        # First 3: all NaN -> NaN
        assert pd.isna(result.iloc[2]), "All-NaN window should give NaN"
        # Window at index 4: [NaN, True, True] -> True
        assert result.iloc[4], "Window with valid Trues -> True"

    def test_exist_all_nan_window(self):
        from analysis_v2.factors.expression.functions import EXIST

        cond = pd.Series([np.nan, np.nan, np.nan, True, False])
        result = EXIST(cond, 3)
        assert pd.isna(result.iloc[2]), "All-NaN window -> NaN"
        # Window at index 3: [NaN, NaN, True] -> True
        assert result.iloc[3], "Window with True -> True"
        # Window at index 4: [NaN, True, False] -> True
        assert result.iloc[4], "Window at idx 4 has True"

    def test_every_mixed_nan(self):
        """EVERY with mixed NaN/True should evaluate over non-NaN."""
        from analysis_v2.factors.expression.functions import EVERY

        cond = pd.Series([True, np.nan, True, True, False])
        result = EVERY(cond, 3)
        # Window at idx 2: [True, NaN, True] -> True
        assert result.iloc[2], "Window [True, NaN, True] -> True"
        # Window at idx 4: [True, True, False] -> False
        assert not result.iloc[4]

    def test_exist_mixed_nan(self):
        from analysis_v2.factors.expression.functions import EXIST

        cond = pd.Series([False, np.nan, False, True, False])
        result = EXIST(cond, 3)
        # Window at idx 2: [False, NaN, False] -> False
        assert not result.iloc[2], "Window [False, NaN, False] -> False"
        # Window at idx 3: [NaN, False, True] -> True
        assert result.iloc[3], "Window [NaN, False, True] -> True"


class TestCrossNaNTolerance:
    """CROSS now returns False (not NaN) when shift(1) values are NaN."""

    def test_cross_first_row_is_false(self):
        """First row should be False, not NaN."""
        from analysis_v2.factors.expression.functions import CROSS

        x = pd.Series([1.0, 2.0, 3.0, 4.0])
        y = pd.Series([2.0, 2.0, 2.0, 2.0])
        result = CROSS(x, y)
        assert not result.iloc[0], "First row should be False"
        assert not result.iloc[1], "No cross at idx 1 (1 < 2, 2 == 2)"
        assert result.iloc[2], "Cross at idx 2 (3 > 2, prev 2 <= 2)"
        assert not result.iloc[3], "No cross at idx 3"
        assert result.isna().sum() == 0, "No NaN values in output"

    def test_cross_with_nan_input(self):
        """CROSS with NaN should return False for NaN rows."""
        from analysis_v2.factors.expression.functions import CROSS

        x = pd.Series([np.nan, 1.0, 2.0, 3.0])
        y = pd.Series([np.nan, 2.0, 2.0, 2.0])
        result = CROSS(x, y)
        assert not result.iloc[0], "First row NaN -> False"
        assert result.isna().sum() == 0, "No NaN values in output"
        # idx 1: 1 < 2, no cross. x_prev=nan, y_prev=nan -> False
        assert not result.iloc[1]
        # idx 2: 2 == 2, x_prev=1 < y_prev=2 -> no cross
        assert not result.iloc[2]
        # idx 3: 3 > 2, x_prev=2 <= y_prev=2 -> cross
        assert result.iloc[3]

    def test_cross_no_nan_at_end(self):
        """Last rows should not unexpectedly become NaN."""
        from analysis_v2.factors.expression.functions import CROSS

        x = pd.Series(range(10), dtype=float)
        y = pd.Series([4.0] * 10)
        result = CROSS(x, y)
        assert result.isna().sum() == 0, "No NaN values in output"
        assert result.iloc[5], "Cross at idx 5 (5 > 4, prev 4 <= 4)"
        assert not result.iloc[6], "No cross at idx 6"


class TestBollingerConsistency:
    """Bollinger shortcut consistency check."""

    def test_upper_ge_lower(self):
        from analysis_v2.factors.expression.functions import boll_upper, boll_lower

        s = pd.Series(np.random.randn(50) + 100)
        upper = boll_upper(s, 20, 2.0)
        lower = boll_lower(s, 20, 2.0)
        valid = pd.concat([upper, lower], axis=1).dropna()
        assert (valid.iloc[:, 0] >= valid.iloc[:, 1]).all(), "Upper >= Lower"

    def test_boll_reproducible(self):
        from analysis_v2.factors.expression.functions import boll_upper, boll_lower

        s = pd.Series(np.random.randn(50) + 100)
        u1 = boll_upper(s, 20, 2.0)
        u2 = boll_upper(s, 20, 2.0)
        pd.testing.assert_series_equal(u1, u2)
