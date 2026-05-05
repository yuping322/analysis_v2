# Edge Case Test Report — 2026-04-28

## Selected Testing Angles

This round targets three previously untested angles that were identified as gaps after reviewing prior edge case test reports and the test quality coverage audit.

### 1. Type Pollution (类型污染)

**Why**: No prior edge case test systematically probes what happens when DataFrame columns contain non-numeric types. The `ExpressionFactor._build_context` method directly assigns columns like `df["close"]` to the expression context without any type validation. If data ingestion produces string columns (e.g. from CSV parsing errors where numbers with commas are read as strings), expressions like `close + 1` or `np.log(close)` will fail with cryptic errors rather than clear validation messages.

**Key concerns**:
- String columns in price data silently pass through `_build_context`
- Boolean columns work in arithmetic (True + 1 = 2) but produce meaningless financial data
- Object-dtype columns with mixed types (None, str, float) cause unpredictable failures
- No input validation before expression evaluation

### 2. Cache Consistency (缓存一致性)

**Why**: The `DataCache` stores direct references to DataFrames, not copies. While `cached_fetch` decorator returns `.copy()` to callers, direct `cache.get()` calls return the stored reference. If any code path mutates a retrieved DataFrame, all subsequent cache reads see the mutated data. This is a data integrity risk in production where multiple components may access the same cache entries.

**Key concerns**:
- `DataCache.get()` returns stored reference, not copy — mutation by caller affects all future reads
- `make_cache_key` skips DataFrame content from key generation — different DataFrames can produce identical cache keys (cache poisoning risk)
- No mechanism to detect or prevent stale cache after data source changes
- TTL-based expiration is time-based, not data-change-based

### 3. Extreme Value Combinations (极端数值组合)

**Why**: Prior edge case tests covered individual extreme scenarios (all-NaN, zero volume, zero amplitude), but not combinations of extreme values in the same computation. Float64 overflow boundaries (1e308), underflow boundaries (1e-308), inf propagation, and NaN islands within rolling windows create complex failure modes that single-dimension tests miss.

**Key concerns**:
- `np.power(close, 1000)` overflows to inf for typical stock prices (~10)
- `winsorize_series` on all-inf columns produces NaN bounds, potentially clipping all values
- `standardize_series` with a single non-NaN value among NaNs has std=0, returning unchanged
- NaN islands in rolling windows affect more rows than just the NaN positions themselves
- Subnormal floats (~5e-324) have reduced precision, potentially affecting factor ranking

---

## Test Case Summary

| # | Test Class | Test Name | Target | Expected Behavior | Status |
|---|------------|-----------|--------|-------------------|--------|
| 1 | TypePollutionStringColumns | `test_string_in_close_column_raises` | String 'close' column in expression | Raises TypeError/ValueError | Written |
| 2 | TypePollutionStringColumns | `test_string_in_volume_column` | String 'volume' column in expression | Raises TypeError/ValueError | Written |
| 3 | TypePollutionStringColumns | `test_mixed_string_numeric_columns` | String volume + numeric close | Expression using close still works | Written |
| 4 | TypePollutionBooleanColumns | `test_boolean_close_column_arithmetic` | Boolean 'close' in arithmetic | Silently works (True+1=2) — documents acceptance | Written |
| 5 | TypePollutionBooleanColumns | `test_boolean_column_in_comparison` | Boolean column in comparison | Works (True > False) | Written |
| 6 | TypePollutionObjectDtype | `test_object_dtype_with_none_values` | None values in numeric column | Produces NaN at None positions | Written |
| 7 | TypePollutionObjectDtype | `test_object_dtype_with_mixed_types` | Mixed int/str in column | Raises TypeError/ValueError | Written |
| 8 | CacheConsistency | `test_cached_df_mutation_affects_subsequent_get` | Direct cache.get() mutation | Documents mutation propagates to next get — BUG | Written |
| 9 | CacheConsistency | `test_cached_fetch_decorator_protects_against_mutation` | cached_fetch decorator | Returns copy, protecting cache | Written |
| 10 | CacheConsistency | `test_cache_key_collision_different_arg_order` | Kwargs order independence | Same key regardless of order | Written |
| 11 | CacheConsistency | `test_cache_key_with_dataframe_arg_skips_df_content` | DataFrame in cache key args | Same key for different DataFrames — potential cache poisoning | Written |
| 12 | CacheConsistency | `test_cache_eviction_oldest_first` | LRU eviction | Oldest item evicted first | Written |
| 13 | CacheConsistency | `test_cache_ttl_expiration` | Zero TTL expiration | Items expire immediately | Written |
| 14 | CacheConsistency | `test_concurrent_cache_access_no_crash` | Thread safety | No crash under concurrent R/W | Written |
| 15 | ExtremeNumericValues | `test_winsorize_with_all_inf_column` | All-inf column winsorization | All NaN, no crash | Written |
| 16 | ExtremeNumericValues | `test_winsorize_with_mixed_extreme_values` | 1e308 and 1e-308 mix | No inf in result | Written |
| 17 | ExtremeNumericValues | `test_standardize_with_single_value_among_nans` | Single value, rest NaN | No inf produced | Written |
| 18 | ExtremeNumericValues | `test_standardize_minmax_with_all_same_values` | Constant series minmax | Returns unchanged | Written |
| 19 | ExtremeNumericValues | `test_rolling_mean_of_extreme_values` | Alternating 1e308/1e-308 rolling mean | Finite results exist | Written |
| 20 | ExtremeNumericValues | `test_expression_factor_with_inf_in_close` | Inf in close column | Inf replaced with NaN | Written |
| 21 | ExtremeNumericValues | `test_expression_factor_log_of_negative` | np.log of negative close | NaN for negative values | Written |
| 22 | ExtremeNumericValues | `test_expression_factor_sqrt_of_negative` | np.sqrt of negative close | NaN for negative values | Written |
| 23 | ExtremeNumericValues | `test_all_nan_dataframe` | All-NaN DataFrame | All-NaN result | Written |
| 24 | ExtremeNumericValues | `test_nan_island_in_rolling_computation` | NaN island in rolling window | Affects nearby windows, but rest computes | Written |
| 25 | ExtremeNumericValues | `test_subnormal_float_in_winsorize` | Subnormal floats in winsorize | No inf produced | Written |
| 26 | ExtremeNumericValues | `test_pow_extreme_exponent` | np.power(close, 1000) | Overflow to inf → replaced with NaN | Written |
| 27 | CombinedEdgeCases | `test_cache_key_with_extreme_values` | Extreme values in cache key kwargs | Different keys for different magnitudes | Written |
| 28 | CombinedEdgeCases | `test_expression_with_boolean_and_extreme_values` | Boolean close + 1e308 open | Works, documents behavior | Written |
| 29 | CombinedEdgeCases | `test_winsorize_then_standardize_extreme_pipeline` | winsorize → standardize on extremes | No inf in final result | Written |

**Total: 29 test cases across 9 test classes.**

---

## Potential Bugs Identified

### Bug 1: DataCache.get() returns mutable reference, not copy

**Location**: `analysis_v2/core/cache/memory.py:31-45` (DataCache.get method)

**Issue**: `DataCache.get()` returns the stored value directly without copying. For mutable types like DataFrame and Series, if the caller mutates the returned value, all subsequent cache reads see the mutated data. The `cached_fetch` decorator only copies on the *return path* to the caller, but the value stored in the cache remains the original reference.

**Severity**: Medium. Any code path that accesses the cache directly (not through `cached_fetch`) and mutates the returned DataFrame will corrupt the cached data for all future readers.

**Suggested fix**: In `DataCache.get()`, return `.copy()` for mutable types (DataFrame, Series):
```python
def get(self, key: str) -> Any | None:
    with self._lock:
        ...
        if isinstance(value, pd.DataFrame):
            return value.copy()
        elif isinstance(value, pd.Series):
            return value.copy()
        return value
```

### Bug 2: make_cache_key skips DataFrame content — cache poisoning risk

**Location**: `analysis_v2/core/cache/memory.py:83-96` (make_cache_key function)

**Issue**: When a DataFrame is passed as an argument to a cached function, `make_cache_key` skips it entirely (`if isinstance(v, pd.DataFrame): continue`). This means two calls with completely different DataFrames produce the same cache key, causing the first call's result to be incorrectly returned for the second call.

**Severity**: Medium. Any cached function that accepts a DataFrame as an argument (e.g., passing a filtered universe DataFrame) will return stale results when called with different DataFrames.

**Suggested fix**: Include a hash of the DataFrame's shape and column names (full content hashing is expensive but partial hashing provides some protection):
```python
if isinstance(v, pd.DataFrame):
    parts[k] = f"df_shape={v.shape}_cols={tuple(v.columns)}_hash={hash(v.values.tobytes()) % 1000000}"
```

### Bug 3: No type validation in ExpressionFactor._build_context

**Location**: `analysis_v2/factors/base.py:372-417` (ExpressionFactor._build_context)

**Issue**: `_build_context` directly assigns DataFrame columns to the expression context without checking dtypes. String columns, boolean columns, and object-dtype columns with mixed types all pass through silently, only failing at expression evaluation time with potentially confusing error messages.

**Severity**: Low. The failure occurs at evaluation time, not silently. However, adding dtype validation would provide clearer error messages and could catch data quality issues earlier in the pipeline.

**Suggested fix**: Add dtype validation in `_build_context`:
```python
for col in ["open", "high", "low", "close", "volume"]:
    if col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"Column '{col}' has non-numeric dtype: {df[col].dtype}")
```

### Bug 4: Boolean columns silently work in numeric expressions

**Location**: `analysis_v2/factors/base.py:372-417` (ExpressionFactor._build_context)

**Issue**: Boolean dtype is considered numeric by pandas (`pd.api.types.is_numeric_dtype(pd.Series([True, False]))` returns True). So boolean columns pass through type validation and participate in arithmetic silently (True + 1 = 2, False * 100 = 0). This produces meaningless financial data without any warning.

**Severity**: Low. This is a data quality issue rather than a crash, but it could produce misleading factor values if boolean flags are accidentally included as price columns.

---

## Code Weakness Analysis

### ExpressionFactor type handling

The expression evaluation pipeline has no type validation layer between data ingestion and expression evaluation. All type errors surface as runtime exceptions during `eval()`, making debugging difficult. A dedicated type validation step before expression evaluation would improve error messages and catch data quality issues earlier.

### DataCache mutability protection

The cache design assumes callers will not mutate returned values, but this is a fragile assumption. The `cached_fetch` decorator provides partial protection by copying on return, but any direct `cache.get()` call bypasses this protection. The cache should defensively copy all mutable values on retrieval.

### Cache key generation blind spots

`make_cache_key` explicitly excludes DataFrame content from the key, which is a performance optimization (hashing large DataFrames is expensive) but creates a correctness risk. At minimum, the key should include shape and column information.

### Extreme value handling in rolling computations

NumPy/pandas rolling functions handle extreme values correctly from a mathematical standpoint (overflowing to inf, underflowing to 0), but the codebase relies on post-hoc `replace([np.inf, -np.inf], np.nan)` cleanup rather than proactive bounds checking. This means intermediate computations may produce inf before cleanup, which could affect algorithms that use intermediate results.

---

## Test Execution Notes

**Workspace status**: The isolated workspace environment had a disk space issue preventing test execution via pytest. Tests were written to:
`tests/test_edge_case_type_pollution_cache_extreme_20260428.py`

To run manually:
```bash
cd /Users/fengzhi/Downloads/git2/analysis_v2
.venv312/bin/python -m pytest tests/test_edge_case_type_pollution_cache_extreme_20260428.py -v
```

---

## Coverage Comparison with Prior Rounds

| Angle | Prior Coverage | This Round |
|-------|---------------|------------|
| Index anomalies (non-datetime, duplicate, unsorted) | test_edge_case_index_20260426.py | Not repeated |
| Division by zero (volume=0, price=0) | run_divzero_tests.py | Not repeated |
| Empty/minimal data | run_divzero_tests.py | Not repeated |
| Missing columns | run_divzero_tests.py | Not repeated |
| Volume drought (zero volume extended) | edge-case-tests-2026-04-28-0000.md | Not repeated |
| Subnormal float precision | edge-case-tests-2026-04-28-0000.md | Partially repeated (combined with pipeline) |
| Zero amplitude (一字板) | edge-case-tests-2026-04-28-0000.md | Not repeated |
| **Type pollution** | **None** | **New** |
| **Cache consistency** | **None** | **New** |
| **Extreme value combinations** | **Partial (individual extremes)** | **New (combined extremes)** |
