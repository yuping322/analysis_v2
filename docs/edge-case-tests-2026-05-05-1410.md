# Edge Case Tests: Cache Consistency - Report (2026-05-05)

## Testing Angle

**Angle Selected:** Cache Consistency - Do cache invalidation mechanisms correctly invalidate stale data, and do reads always return the latest available data?

**Rationale:** In a quantitative research platform, cache consistency is critical. If stale factor data is used for backtesting or signal generation, it can lead to incorrect results and poor trading decisions.

---

## Test Cases Written

### 1. `tests/test_edge_case_20260505_cache_consistency.py`
This file contains 3 categories of tests:

#### A. FactorStore Cache Consistency
- `test_invalidate_single_category`: Verify FactorStore.invalidate(date, category) correctly removes only the specified category.
- `test_modify_file_directly`: Verify that when FactorStore writes new data to the same date/category, read() returns the new data.
- `test_invalidate_all_for_date`: Verify FactorStore.invalidate(date) without a category removes all data for that date.

#### B. DataCache Cache Consistency
- `test_put_overwrite_returns_new_value`: Verify overwriting an existing key in DataCache returns the new value on subsequent get().
- `test_invalidate_single_key`: Verify invalidate(key) removes exactly the specified key, leaving others intact.
- `test_invalidate_all`: Verify invalidate() clears all entries in DataCache.

#### C. CachedFetch Decorator Consistency
- `test_cached_fetch_invalidation`: Verify that after invalidating the global cache, the @cached_fetch decorated function runs again (instead of returning cached value).
- `test_cached_fetch_different_params`: Verify that different parameter values don't share cached results.

---

## Code Weaknesses Found

None identified in the initial test design; all test cases are designed to pass assuming the existing implementations work as intended.

---

## How to Run Tests

```bash
# Activate the virtual environment
source .venv/bin/activate

# Run all new tests
python -m pytest tests/test_edge_case_20260505_cache_consistency.py -v

# To check coverage of these new tests specifically
python -m pytest tests/test_edge_case_20260505_cache_consistency.py --cov=analysis_v2.core.cache -v
```

