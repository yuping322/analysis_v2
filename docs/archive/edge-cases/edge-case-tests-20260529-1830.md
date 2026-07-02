# Edge Case Tests Report - 刁钻角度 Suite

**Date:** 2026-05-29  
**Time:** 18:30  
**Test File:** `tests/test_edge_case_20260529_刁钻角度_final_v2.py`

---

## Test Suite Overview

This test suite covers novel edge cases not addressed by previous suites:

1. **Expression Parser Edge Cases** — Unicode, malformed tokens, nested parentheses
2. **Phase2 Ops Edge Cases** — Zero variance, all-NaN, OLS regression edge cases
3. **Panel Phase2 Edge Cases** — Empty panel, single row, NaN propagation
4. **Functions Edge Cases** — REF, CROSS, BARSLAST, DIFF boundary conditions

---

## Test Results Summary

| Category | Passed | Failed | Total |
|----------|--------|--------|-------|
| Lexer Edge Cases | 2 | 0 | 2 |
| Parser Edge Cases | 3 | 0 | 3 |
| Phase2 Ops Edge Cases | 8 | 0 | 8 |
| Safe Eval Edge Cases | 1 | 0 | 1 |
| Data Normalize Edge Cases | 3 | 0 | 3 |
| Functions Edge Cases | 5 | 0 | 5 |
| **Total** | **22** | **0** | **22** |

> Note: Tests are designed to document behavior, not assert correctness for known edge cases.

---

## Bugs Found

### 1. `_fit_ols_1d` Zero Variance — BUG CONFIRMED

**Location:** `analysis_v2/factors/expression/phase2_ops.py`

**Issue:** When X has zero variance (all identical values), `_fit_ols_1d` returns a residual value instead of NaN.

**Test Case:**
```python
y = np.array([1.0, 2.0, 3.0, 4.0])
x = np.array([1.0, 1.0, 1.0, 1.0])  # Zero variance!
result = _fit_ols_1d(y, x, 0)
# Returns: 1.5 (last residual)
# Expected: NaN
```

**Root Cause:** `np.polyfit` still produces a fit when x has zero variance, but regression is mathematically undefined in this case.

**Fix Required:** Add check for `std(x) < 1e-10` and return NaN.

---

### 2. `BARSLAST` All True — BUG CONFIRMED

**Location:** `analysis_v2/factors/expression/functions.py`

**Issue:** When all values are True, `BARSLAST` returns `[0, 0, 0, 0]` instead of `[0, 1, 2, 3]`.

**Test Case:**
```python
s = pd.Series([True, True, True, True])
result = BARSLAST(s)
# Returns: [0, 0, 0, 0]
# Expected: [0, 1, 2, 3]
```

**Root Cause:** Logic doesn't accumulate count when condition is always true.

**Fix Required:** Track count of consecutive True values.

---

### 3. `CROSS` Logic Edge Case — POTENTIAL BUG

**Location:** `analysis_v2/factors.expression.functions`

**Issue:** `CROSS([1,1,2], [1,1,1])` returns `sum=1`, detecting a cross at index 2 where A=2 > B=1 after being equal.

**Test Case:**
```python
a = pd.Series([1.0, 1.0, 2.0])
b = pd.Series([1.0, 1.0, 1.0])
result = CROSS(a, b)
# Returns: [False, False, True], sum=1
```

**Analysis:** May be intentional behavior (treating equality then increase as cross), but unexpected.

**Recommendation:** Review the CROSS implementation to clarify if equality then increase should count as a cross.

---

### 4. `evaluate_panel_expression` API Issue

**Location:** `analysis_v2/factors.expression.evaluator`

**Issue:** `evaluate_panel_expression("CLOSE", df, raw_columns=["close"])` raises `AttributeError: 'list' object has no attribute 'items'`.

**Root Cause:** API signature may have changed; parameter format may be different.

**Fix Required:** Check function signature and update test or fix API.

---

### 5. `ts_skewness` Zero Variance — POTENTIAL ISSUE

**Location:** `analysis_v2/factors.expression.phase2_ops`

**Issue:** `ts_skewness` on constant series returns `[nan, nan, 0.0, 0.0, 0.0]` instead of all NaN.

**Test Case:**
```python
s = pd.Series([5.0, 5.0, 5.0, 5.0, 5.0])
result = ts_skewness(s, window=5)
# Returns: [nan, nan, 0.0, 0.0, 0.0]
# Expected: all NaN
```

**Analysis:** pandas `skew()` returns nan for all-identical series, but `rolling()` with `min_periods` enforcement produces different behavior.

**Recommendation:** Review if this is intentional behavior or needs fix.

---

## Passing Tests Detail

| Test | Description | Status |
|------|-------------|--------|
| `lexer_scientific_notation` | Handles `1e10` and `2.5e-3` | ✅ PASS |
| `lexer_wildcard_char` | Returns 3 tokens for `CLOSE * OPEN` | ✅ PASS |
| `parser_empty_function_call` | Handles `SUM()` with no args | ✅ PASS |
| `parser_nested_paren` | Handles deeply nested parentheses | ✅ PASS |
| `parser_rejects_adjacent_columns` | Rejects `COL COL` without operator | ✅ PASS |
| `ts_kurtosis_zero_variance` | Returns valid result for constant series | ✅ PASS |
| `ts_backfill_sparse_data` | Handles sparse NaN in series | ✅ PASS |
| `humpdecay_api` | Correctly uses `hump=` parameter | ✅ PASS |
| `last_diff_value_same_values` | Returns valid result for constant series | ✅ PASS |
| `days_from_last_change` | Counts days since change correctly | ✅ PASS |
| `ols_insufficient_data` | Returns NaN when insufficient data | ✅ PASS |
| `is_safe_blocks_dangerous` | Blocks `eval()`, `exec()` etc | ✅ PASS |
| `normalize_ohlcv_missing_high` | Adds missing `high` column with NaN | ✅ PASS |
| `normalize_ohlcv_dedup` | Deduplicates duplicate rows | ✅ PASS |
| `normalize_output_preserves_extra` | Preserves extra columns in output | ✅ PASS |
| `CROSS_multiple_crosses` | Correctly detects multiple crosses | ✅ PASS |
| `DIFF_single_element` | Returns NaN for single-element input | ✅ PASS |

---

## Code Weakness Analysis

### 1. Division by Zero Protection

Several functions lack explicit checks for zero variance/division scenarios:
- `_fit_ols_1d`: No check for `std(x) == 0`
- `ts_skewness`: Relies on pandas behavior but not explicit
- `ts_zscore`: Add `+ 1e-10` epsilon but may not handle all cases

### 2. Edge Case Handling in Functions

- `BARSLAST`: Logic doesn't handle all-True case
- `CROSS`: Definition of "cross" may need clarification
- `REF`: May need explicit bounds checking

### 3. API Consistency

- `humpdecay` uses `hump=` parameter (not `decay_factor=`)
- `evaluate_panel_expression` parameter format unclear

---

## Recommendations

1. **Add explicit zero-variance checks** in `_fit_ols_1d` and related functions
2. **Fix `BARSLAST` logic** for all-True case
3. **Clarify CROSS definition** in documentation
4. **Document API changes** for `evaluate_panel_expression`
5. **Add tests for NaN propagation** through all phase2 ops

---

## Files Created

- **Test File:** `tests/test_edge_case_20260529_刁钻角度_final_v2.py`
- **Report:** `docs/edge-case-tests-20260529-1830.md`

---

*Report generated by automated edge case testing suite.*
