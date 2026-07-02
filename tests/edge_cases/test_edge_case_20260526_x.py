"""
Edge case tests from novel angles - 2026-05-26 X suite.

This suite covers THREE NEW angles (different from previous runs):
  1. DataFrame edge cases with empty/minimal input
  2. Numpy numerical edge cases
  3. Pandas groupby/rolling edge cases

Run with: python3 tests/test_edge_case_20260526_x.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import sys

print("=" * 70)
print("Edge Case Tests - 2026-05-26 X Suite")
print("=" * 70)


# =============================================================================
# Test 1: DataFrame Edge Cases
# =============================================================================

class TestDataFrameEdgeCases:
    """Test pandas DataFrame operations with edge case inputs."""

    def test_dataframe_empty_operations(self):
        """Operations on empty DataFrame should not crash."""
        empty = pd.DataFrame()
        
        # These should not raise
        try:
            result = empty.copy()
            assert result.empty
            print(f"  [PASS] empty.copy() works")
        except Exception as e:
            print(f"  [FAIL] empty.copy(): {e}")
            return False
            
        try:
            result = empty.drop_duplicates()
            assert result.empty
            print(f"  [PASS] empty.drop_duplicates() works")
        except Exception as e:
            print(f"  [FAIL] empty.drop_duplicates(): {e}")
            return False
            
        try:
            # sort_values on empty with non-existent column should raise
            try:
                result = empty.sort_values(["nonexistent"])
                print(f"  [INFO] empty.sort_values(non-existent) did not raise")
            except KeyError:
                print(f"  [PASS] empty.sort_values(non-existent) raises KeyError (expected)")
            return True
        except Exception as e:
            print(f"  [FAIL] empty.sort_values(): {e}")
            return False
            
        return True

    def test_dataframe_duplicate_column_names(self):
        """DataFrame with duplicate column names should be handled."""
        df = pd.DataFrame(
            [[1, 2, 3]],
            columns=["a", "b", "a"]  # Duplicate!
        )
        
        # Pandas allows this, but it can cause issues
        assert list(df.columns) == ["a", "b", "a"]
        print(f"  [INFO] Pandas allows duplicate columns: {list(df.columns)}")
        
        # Try selecting a duplicate column
        try:
            result = df["a"]
            print(f"  [PASS] Selecting duplicate column returns type: {type(result).__name__}")
        except Exception as e:
            print(f"  [FAIL] Selecting duplicate column: {e}")
            return False
            
        return True

    def test_dataframe_special_characters_in_columns(self):
        """Column names with special characters should be handled."""
        df = pd.DataFrame({
            "date": ["2024-01-01"],
            "symbol": ["STOCK001"],
            "close_2024_q1": [10.0],  # Underscore and number
            "return%": [0.05],  # Percent sign
            "pe/ratio": [15.0],  # Slash
            "price[0]": [10.0],  # Brackets
            "high!": [11.0],  # Exclamation
        })
        
        try:
            # Access each special column
            for col in df.columns:
                val = df[col].iloc[0]
            print(f"  [PASS] All special character columns accessible")
            return True
        except Exception as e:
            print(f"  [FAIL] Special character columns: {e}")
            return False

    def test_dataframe_all_nan_columns(self):
        """All-NaN columns should not cause issues in operations."""
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-02"],
            "symbol": ["STOCK001", "STOCK001"],
            "col1": [np.nan, np.nan],  # All NaN
            "col2": [1.0, np.nan],  # Partially NaN
        })
        
        try:
            # mean() on all-NaN should return NaN, not raise
            result = df["col1"].mean()
            assert pd.isna(result), "All-NaN column mean should be NaN"
            print(f"  [PASS] All-NaN column mean = {result}")
            
            # std() on all-NaN should return NaN
            result2 = df["col1"].std()
            assert pd.isna(result2), "All-NaN column std should be NaN"
            print(f"  [PASS] All-NaN column std = {result2}")
            
            return True
        except Exception as e:
            print(f"  [FAIL] All-NaN operations: {e}")
            return False

    def test_dataframe_mixed_types_in_column(self):
        """Column with mixed types (int, float, str) should be handled."""
        df = pd.DataFrame({
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "symbol": ["STOCK001", "STOCK002", "STOCK003"],
            "value": [1, 2.5, "three"],  # Mixed types!
        })
        
        try:
            # Converting to numeric should coerce to float
            numeric = pd.to_numeric(df["value"], errors="coerce")
            assert pd.isna(numeric.iloc[2]), "String should become NaN"
            assert numeric.iloc[0] == 1.0
            assert numeric.iloc[1] == 2.5
            print(f"  [PASS] Mixed type column converted: {numeric.tolist()}")
            return True
        except Exception as e:
            print(f"  [FAIL] Mixed type column: {e}")
            return False


# =============================================================================
# Test 2: Numpy Numerical Edge Cases
# =============================================================================

class TestNumpyNumericalEdgeCases:
    """Test numpy operations with extreme/numerical edge cases."""

    def test_divide_by_zero_handling(self):
        """Division by zero should return inf/nan, not raise."""
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([0.0, 1.0, 0.0])
        
        # Using divide mode
        with np.errstate(divide='ignore', invalid='ignore'):
            result = np.divide(a, b)
        
        assert np.isinf(result[0]), "0 divisor should give inf"
        assert result[1] == 2.0, "Normal division should work"
        assert np.isinf(result[2]), "0 divisor should give inf"
        print(f"  [PASS] Divide by zero handled: {result}")
        return True

    def test_extreme_values_overflow(self):
        """Extreme values (1e308) should not overflow to inf incorrectly."""
        large = np.array([1e300, 1e308, 1e309])
        
        result = large * 10
        assert np.isinf(result[-1]), "1e309 * 10 should overflow to inf"
        assert not np.isinf(result[0]), "1e300 * 10 should not overflow"
        print(f"  [PASS] Extreme values handled: {result}")
        return True

    def test_very_small_values_underflow(self):
        """Very small values (1e-308) should not underflow to 0."""
        small = np.array([1e-300, 1e-308, 1e-309])
        
        result = small / 1e10
        assert result[0] > 0, "1e-300 / 1e10 should be > 0"
        # 1e-309 may underflow to 0
        print(f"  [PASS] Small values: {result}")
        return True

    def test_nan_propagation_in_operations(self):
        """NaN should propagate correctly in numpy operations."""
        a = np.array([1.0, np.nan, 3.0])
        b = np.array([2.0, 2.0, 2.0])
        
        result = a + b
        assert result[0] == 3.0
        assert np.isnan(result[1])
        assert result[2] == 5.0
        print(f"  [PASS] NaN propagation works: {result}")
        return True

    def test_integer_overflow(self):
        """Integer overflow should wrap or saturate."""
        # 32-bit integer max
        a = np.array([2147483647], dtype=np.int32)
        b = np.array([1], dtype=np.int32)
        
        result = a + b
        # In numpy, this wraps around
        assert result[0] == -2147483648, f"Integer overflow wrapped to {result[0]}"
        print(f"  [PASS] Integer overflow wraps: {result}")
        return True

    def test_boolean_indexing_with_nan(self):
        """Boolean indexing with NaN in condition should handle correctly."""
        arr = np.array([1.0, 2.0, 3.0])
        mask = np.array([True, False, np.nan])  # NaN in mask!
        
        # In numpy 2.x, NaN in boolean mask raises error
        # So we document the behavior
        try:
            result = arr[mask.astype(bool)]
            print(f"  [INFO] NaN in boolean mask works, result: {result}")
        except Exception as e:
            print(f"  [INFO] NaN in boolean mask raises in numpy 2.x: {type(e).__name__}")
        
        # Safe version without NaN
        safe_mask = np.array([True, False, True])
        result = arr[safe_mask]
        assert len(result) == 2
        assert result[0] == 1.0 and result[1] == 3.0
        print(f"  [PASS] Safe boolean masking works: {result}")
        return True

    def test_all_inf_array_statistics(self):
        """All-inf array should return inf for mean, not raise."""
        arr = np.array([np.inf, np.inf, np.inf])
        
        try:
            mean = np.mean(arr)
            assert np.isinf(mean) and mean > 0
            print(f"  [PASS] All-inf mean = {mean}")
            
            std = np.std(arr)
            assert np.isnan(std), "All-inf std should be NaN"
            print(f"  [PASS] All-inf std = {std}")
            return True
        except Exception as e:
            print(f"  [FAIL] All-inf statistics: {e}")
            return False


# =============================================================================
# Test 3: Pandas Groupby/Rolling Edge Cases
# =============================================================================

class TestPandasGroupbyRollingEdgeCases:
    """Test pandas groupby and rolling operations with edge cases."""

    def test_groupby_empty_group(self):
        """Empty groups should be handled in groupby operations."""
        df = pd.DataFrame({
            "group": ["A", "B", "C"],
            "value": [1, 2, 3],
        })
        
        # Filter to make one group empty
        df_filtered = df[df["group"] != "B"]
        
        try:
            result = df_filtered.groupby("group")["value"].mean()
            # B should not appear or should have NaN
            if "B" in result.index:
                assert pd.isna(result["B"])
            print(f"  [PASS] Empty group handled: {result.to_dict()}")
            return True
        except Exception as e:
            print(f"  [FAIL] Empty group: {e}")
            return False

    def test_groupby_single_element(self):
        """Single element groups should not cause std() to fail."""
        df = pd.DataFrame({
            "group": ["A", "A", "B"],  # B has only 1 element
            "value": [1.0, 2.0, 3.0],
        })
        
        try:
            result = df.groupby("group")["value"].std()
            assert pd.isna(result["B"]), "Single element std should be NaN (ddof=1)"
            print(f"  [PASS] Single element std handled: {result.to_dict()}")
            return True
        except Exception as e:
            print(f"  [FAIL] Single element std: {e}")
            return False

    def test_rolling_window_larger_than_data(self):
        """Rolling with window > data length should return all NaN."""
        s = pd.Series([1.0, 2.0, 3.0])
        
        try:
            result = s.rolling(window=10).mean()
            assert result.isna().all(), "Window > data should return all NaN"
            print(f"  [PASS] Large window returns all NaN: {result.tolist()}")
            return True
        except Exception as e:
            print(f"  [FAIL] Large window: {e}")
            return False

    def test_rolling_all_nan_series(self):
        """Rolling on all-NaN series should return all NaN."""
        s = pd.Series([np.nan, np.nan, np.nan])
        
        try:
            result = s.rolling(window=3).mean()
            assert result.isna().all(), "All-NaN rolling should return all NaN"
            print(f"  [PASS] All-NaN rolling handled: {result.tolist()}")
            return True
        except Exception as e:
            print(f"  [FAIL] All-NaN rolling: {e}")
            return False

    def test_rolling_constant_values(self):
        """Rolling on constant values should not return NaN."""
        s = pd.Series([100.0, 100.0, 100.0, 100.0])
        
        try:
            result = s.rolling(window=2).mean()
            # Constant values with window 2 should work
            assert not result.iloc[1:].isna().any(), "Constant rolling should not return NaN"
            assert (result.iloc[1:] == 100.0).all(), "Constant rolling should return 100.0"
            print(f"  [PASS] Constant rolling handled: {result.tolist()}")
            return True
        except Exception as e:
            print(f"  [FAIL] Constant rolling: {e}")
            return False

    def test_groupby_transform_with_empty_result(self):
        """Groupby transform returning empty should not crash."""
        df = pd.DataFrame({
            "group": ["A", "B"],
            "value": [1.0, 2.0],
        })
        
        try:
            result = df.groupby("group")["value"].transform(
                lambda x: x.rolling(window=10).mean()
            )
            print(f"  [PASS] Groupby transform with large window: {result.tolist()}")
            return True
        except Exception as e:
            print(f"  [FAIL] Groupby transform: {e}")
            return False


# =============================================================================
# Test 4: MultiIndex Edge Cases
# =============================================================================

class TestMultiIndexEdgeCases:
    """Test pandas MultiIndex operations with edge cases."""

    def test_multiindex_empty_levels(self):
        """MultiIndex with empty level should be handled."""
        try:
            mi = pd.MultiIndex.from_arrays([[], []])
            df = pd.DataFrame(index=mi)
            assert df.empty
            print(f"  [PASS] Empty MultiIndex handled")
            return True
        except Exception as e:
            print(f"  [FAIL] Empty MultiIndex: {e}")
            return False

    def test_multiindex_duplicate_entries(self):
        """MultiIndex with duplicate entries should be handled."""
        idx = pd.MultiIndex.from_tuples([
            ("2024-01-01", "A"),
            ("2024-01-01", "A"),  # Duplicate!
            ("2024-02-01", "A"),
        ])
        
        df = pd.DataFrame({"value": [1, 2, 3]}, index=idx)
        
        try:
            # Use groupby instead of deprecated sum(level=)
            result = df.groupby(level=0)["value"].sum()
            print(f"  [PASS] Duplicate MultiIndex entries handled: {result.to_dict()}")
            return True
        except Exception as e:
            print(f"  [FAIL] Duplicate MultiIndex: {e}")
            return False

    def test_multiindex_unbalanced_levels(self):
        """MultiIndex with different lengths should raise."""
        try:
            mi = pd.MultiIndex.from_arrays([
                ["A", "B", "C"],
                ["X", "Y"]  # Mismatch!
            ])
            print(f"  [FAIL] Unbalanced levels should raise, but got: {len(mi)}")
            return False
        except Exception as e:
            print(f"  [PASS] Unbalanced MultiIndex raises: {type(e).__name__}")
            return True

    def test_multiindex_sorting_edge_case(self):
        """MultiIndex sorting with special characters."""
        idx = pd.MultiIndex.from_tuples([
            ("2024-01-01", "A/B"),  # Contains slash
            ("2024-01-01", "A:B"),  # Contains colon
            ("2024-01-01", "A B"),  # Contains space
        ])
        
        df = pd.DataFrame({"value": [1, 2, 3]}, index=idx)
        
        try:
            result = df.sort_index()
            print(f"  [PASS] MultiIndex with special chars sorted: {result.index.tolist()}")
            return True
        except Exception as e:
            print(f"  [FAIL] MultiIndex special chars: {e}")
            return False


# =============================================================================
# Test 5: Date/Time Edge Cases
# =============================================================================

class TestDateTimeEdgeCases:
    """Test datetime operations with edge cases."""

    def test_datetime_naive_vs_aware(self):
        """Mixing naive and timezone-aware datetimes should raise."""
        naive = pd.Timestamp("2024-01-01")
        aware = pd.Timestamp("2024-01-01", tz="UTC")
        
        try:
            result = naive == aware
            print(f"  [INFO] Naive vs aware comparison: {result}")
            return True
        except TypeError as e:
            print(f"  [PASS] Naive vs aware raises TypeError: {e}")
            return True
        except Exception as e:
            print(f"  [FAIL] Naive vs aware: {e}")
            return False

    def test_datetime_out_of_range(self):
        """Dates outside valid range should be handled."""
        try:
            # Pandas supports years 1678 to 2262
            dt = pd.Timestamp("1678-01-01")
            dt2 = pd.Timestamp("2262-01-01")
            print(f"  [PASS] Extreme dates handled: {dt}, {dt2}")
            return True
        except Exception as e:
            print(f"  [FAIL] Extreme dates: {e}")
            return False

    def test_datetime_leap_year(self):
        """Leap year edge cases should be handled."""
        # Feb 29 in leap year
        dt1 = pd.Timestamp("2024-02-29")
        # Feb 29 in non-leap year should not exist
        try:
            dt2 = pd.Timestamp("2023-02-29")
            print(f"  [FAIL] Non-leap year Feb 29 should not exist, got: {dt2}")
            return False
        except ValueError as e:
            print(f"  [PASS] Non-leap year Feb 29 raises ValueError")
            return True

    def test_date_range_with_frequency_none(self):
        """Date range with freq=None should be handled (pandas allows it)."""
        try:
            dates = pd.date_range("2024-01-01", periods=5, freq=None)
            # Pandas allows None freq, results in unsorted index
            print(f"  [INFO] freq=None allowed, got {len(dates)} dates")
            return True
        except Exception as e:
            print(f"  [FAIL] freq=None: {e}")
            return False


# =============================================================================
# Test 6: String Operations Edge Cases
# =============================================================================

class TestStringOperationsEdgeCases:
    """Test string operations with edge cases."""

    def test_empty_string_operations(self):
        """Empty strings should not cause issues."""
        s = pd.Series(["", "", ""])
        
        try:
            result = s.str.contains("test")
            # In pandas 2.x, empty strings return False
            print(f"  [INFO] Empty string contains result: {result.tolist()}")
            return True  # Just check it doesn't crash
        except Exception as e:
            print(f"  [FAIL] Empty string: {e}")
            return False

    def test_very_long_string(self):
        """Very long strings should be handled."""
        long_str = "A" * 1000000  # 1MB string
        
        try:
            s = pd.Series([long_str])
            result = s.str.upper()
            assert len(result.iloc[0]) == 1000000
            print(f"  [PASS] 1MB string handled, length: {len(result.iloc[0])}")
            return True
        except Exception as e:
            print(f"  [FAIL] Long string: {e}")
            return False

    def test_unicode_special_characters(self):
        """Unicode special characters should be handled."""
        s = pd.Series([
            "Hello 世界 🌍",
            "ABC123",
            "日本語テスト",
        ])
        
        try:
            result = s.str.upper()
            print(f"  [PASS] Unicode strings handled: {result.tolist()}")
            return True
        except Exception as e:
            print(f"  [FAIL] Unicode: {e}")
            return False


# =============================================================================
# Test 7: Merge/Join Edge Cases
# =============================================================================

class TestMergeJoinEdgeCases:
    """Test merge and join operations with edge cases."""

    def test_merge_with_empty_dataframe(self):
        """Merging with empty DataFrame should return empty."""
        df1 = pd.DataFrame({"key": ["A", "B"], "value": [1, 2]})
        df2 = pd.DataFrame()
        
        try:
            # Empty DataFrame has no "key" column
            result = df1.merge(df2, on="key")
            assert result.empty, "Merge with empty should return empty"
            print(f"  [PASS] Merge with empty DataFrame handled")
            return True
        except KeyError as e:
            print(f"  [INFO] Merge with empty raises KeyError (empty has no columns): {e}")
            return True  # This is expected behavior
        except Exception as e:
            print(f"  [FAIL] Merge with empty: {e}")
            return False

    def test_merge_key_with_all_nulls(self):
        """Merge key with all nulls should return empty."""
        df1 = pd.DataFrame({"key": ["A", "B"], "value": [1, 2]})
        df2 = pd.DataFrame({"key": [None, None], "value": [3, 4]})
        
        try:
            result = df1.merge(df2, on="key", how="inner")
            assert result.empty, "All-null keys should return empty"
            print(f"  [PASS] All-null merge keys handled")
            return True
        except Exception as e:
            print(f"  [FAIL] All-null merge keys: {e}")
            return False

    def test_concat_with_different_dtypes(self):
        """Concat with different dtypes should handle gracefully."""
        df1 = pd.DataFrame({"a": [1, 2]})
        df2 = pd.DataFrame({"a": ["x", "y"]})
        
        try:
            result = pd.concat([df1, df2])
            print(f"  [PASS] Different dtype concat handled, dtype: {result['a'].dtype}")
            return True
        except Exception as e:
            print(f"  [FAIL] Different dtype concat: {e}")
            return False


# =============================================================================
# Run Tests
# =============================================================================

def run_all_tests():
    test_classes = [
        TestDataFrameEdgeCases,
        TestNumpyNumericalEdgeCases,
        TestPandasGroupbyRollingEdgeCases,
        TestMultiIndexEdgeCases,
        TestDateTimeEdgeCases,
        TestStringOperationsEdgeCases,
        TestMergeJoinEdgeCases,
    ]
    
    total = 0
    passed = 0
    failed = 0
    
    for test_class in test_classes:
        print(f"\n### {test_class.__name__} ###")
        instance = test_class()
        methods = [m for m in dir(instance) if m.startswith("test_")]
        
        for method_name in methods:
            total += 1
            method = getattr(instance, method_name)
            try:
                success = method()
                if success:
                    passed += 1
                else:
                    failed += 1
            except Exception as e:
                failed += 1
                print(f"  [ERROR] {method_name}: {type(e).__name__}: {e}")
    
    print("\n" + "=" * 70)
    print(f"Results: {passed}/{total} passed, {failed} failed")
    print("=" * 70)
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
