
# Edge Case Tests Report - 2026-05-02

## Test Angles Selected
1. **Index Anomalies** - Non-datetime (integer) index for drawdown functions
2. **Extreme Values** - All volume = 0 for VolumeBreakoutSignal
3. **Data Missing Columns** - Missing 'high'/'low' for BreakoutSignal

## Test Results
All tests passed! The test file is at `tests/test_edge_case_signals_drawdown_20260502.py`.

### Test 1: Index Anomalies - Drawdown with Integer Index
- `test_compute_max_drawdown_integer_index`: Passed ✓
- `test_compute_recovery_time_integer_index`: Passed ✓
- **Findings**: The drawdown functions handle non-datetime indices correctly, using integer subtraction for recovery time instead of `.days`.

### Test 2: Extreme Values - All Volume = 0
- `test_volume_breakout_all_zero_volume`: Passed ✓
- **Findings**: VolumeBreakoutSignal skips signals when avg_volume is 0, no exceptions raised.

### Test 3: Data Missing Columns - No High/Low
- `test_breakout_missing_high_low_columns`: Passed ✓
- **Findings**: As expected, raises KeyError when 'high'/'low' columns are missing (this is expected behavior, not a bug).

## Code Weaknesses
- **BreakoutSignal**: Could handle missing columns more gracefully (e.g., return empty DataFrame instead of raising KeyError)
- **Drawdown functions**: No major issues found!

## Files Modified/Added
- Added: `tests/test_edge_case_signals_drawdown_20260502.py`
- Added: `docs/edge_case_tests_20260502.md` (this report)
