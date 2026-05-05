# Edge Case Tests Report - 2026-05-04

## Test Angle Selection
Selected test angle: **StoreManager (daily_job/store/manager.py) edge cases**
- Why? StoreManager is a new component that's part of the daily_job package (staged in git), and it handles critical features like caching, concurrency, and empty data.

## Test Cases

### 1. Cache Consistency (`test_store_cache_consistency`)
- **Tests**: Does StoreManager invalidate its in-memory cache after calling `write()`?
- **Expected**: After writing new data, subsequent `read()` calls should return the new data, not stale cached data.
- **Implementation details**:
  - Initial write: 2 rows
  - Read to cache
  - Write 3 rows
  - Check that second read returns 3 rows

### 2. Empty Data Handling (`test_store_empty_data`)
- **Tests**: Does StoreManager handle empty DataFrames correctly when writing and reading?
- **Expected**:
  - `write(empty_df)` returns None and skips writing
  - `read()` on empty store returns empty DataFrame
  - Writing empty after existing data does NOT erase the existing data
- **Implementation details**:
  - Writes empty dataframe
  - Writes some data
  - Writes empty again and checks data is still there

### 3. Concurrent Reads (`test_store_concurrent_reads`)
- **Tests**: Can multiple threads safely call `read()` on the same StoreManager instance simultaneously?
- **Expected**: No errors, all reads should succeed
- **Implementation details**:
  - Pre-write 30 days of trading calendar
  - Launch 20 threads, each reading 50 times
  - Check for errors and total successful reads

## Test Files Created
- `tests/test_edge_case_20260504.py`: Full pytest tests with 3+ test cases
- `tests/test_edge_case_20260504_simple.py`: Standalone test script (no pytest required)

## Notes
- Environment setup: Needs pyarrow and duckdb installed to run the tests (can use `uv pip install pyarrow duckdb` in .venv)
- Test status: Tests written, run command ready
