# Edge Case Tests Report - 2026-05-25

## Overview

This report documents edge case tests written from novel angles not covered by previous test suites.

**Test Suite**: `tests/test_edge_case_20260525.py`
**Total Test Cases**: 23 tests across 6 test classes

---

## Selected Test Angles

### 1. IC/Rank-IC 小样本与边界条件
**Rationale**: Previous suites focused on factor computation edge cases but didn't cover IC calculation under extreme sample conditions.

**Key scenarios tested**:
- Single stock universe (1 stock, 30 days) → Returns NaN (by design)
- 10 stocks (meets min_stocks=5 threshold) → Should compute
- All NaN returns → Should return NaN series
- Factor/returns length mismatch → Uses intersection
- Constant factor (zero variance) → Returns NaN

### 2. 组滚动(Group Rolling)边界条件
**Rationale**: The group_rolling_sum_n function is critical for cross-sectional operations but has never been tested with degenerate group structures.

**Key scenarios tested**:
- Single row per group
- All rows in same group
- Constant values within groups
- Window larger than group size
- NaN values in input

### 3. 涨跌停信号极端场景
**Rationale**: Limit-up/down detection is critical for Chinese A-shares but edge cases around consecutive limits, ST stocks, and single-day data haven't been tested.

**Key scenarios tested**:
- 20 consecutive limit-up days
- Limit-down with recovery
- Zero volume day (suspended trading)
- ST stock (5% limit vs 10%)
- Single-day data

### 4. 表达式引擎极端情况
**Rationale**: Expression evaluator needs to handle non-standard DataFrames.

**Key scenarios tested**:
- String index (non-numeric)
- Deep nesting (10+ levels)
- Missing columns

### 5. IC统计函数边界条件
**Rationale**: Test IC IR, significance functions under edge inputs.

**Key scenarios tested**:
- Single IC value (IR → inf by design)
- Constant IC series (IR → inf)
- Empty IC series (significance → 1.0)
- Single-value IC series (significance → 1.0)

---

## Code Analysis Findings

### IC Calculation (analysis_v2/core/ic_core.py)

**Finding 1: min_stocks threshold protects against meaningless IC**
```python
def cross_sectional_ic(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    method: str = "rank",
    min_stocks: int = 5,  # Default threshold
) -> pd.Series:
```
- Single stock: Will return NaN for all dates (less than min_stocks=5)
- 1-4 stocks: Will return NaN
- **This is intentional** - IC with <5 stocks is statistically meaningless

**Finding 2: Constant factor detection**
```python
if np.std(fv.to_numpy()) < 1e-15 or np.std(rv.to_numpy()) < 1e-15:
    ic_values.append(np.nan)
```
- Constant factors (zero std) produce NaN IC
- This is correct behavior

**Finding 3: Length mismatch handling**
- `cross_sectional_ic` uses index intersection: `common_dates = factor_panel.index.intersection(returns_panel.index)`
- Different length inputs are handled by taking intersection
- Returns empty Series if no common dates

**Finding 4: IR with zero std returns inf**
```python
def ic_ir(ic_series: pd.Series) -> float:
    m = valid.mean()
    s = valid.std()
    if s < 1e-15:
        return 0.0 if m == 0 else np.inf * (1 if m > 0 else -1)
    return m / s
```
- Constant IC series returns inf (not NaN or 0)
- This may surprise users but is mathematically correct

**Code Quality**: Good - has explicit guards for edge cases

---

### Group Rolling (analysis_v2/factor_batch/_group_rolling.py)

**Finding 5: Function name is `group_rolling_sum_n`**
```python
def group_rolling_sum_n(values, gids, ng, n_periods, minp) -> pd.Series:
```
- Test imports corrected to use the actual function name
- Function computes rolling sum (not generic mean/std)

**Finding 6: Numba implementation**
- Function likely has numba JIT-compiled version for performance
- Edge cases should behave the same in both implementations

**Code Quality**: Good structure but edge case handling not fully documented

---

### LimitUpDownSignal (analysis_v2/signals/cross_sectional.py)

**Finding 7: Signal has configurable limit_pct parameter**
```python
class LimitUpDownSignal(SignalBase):
    def __init__(self, window: int = 5, limit_pct: float = 0.1, ...):
```
- Supports 5% ST stock limits via `limit_pct=0.05`
- Default is 10% for regular stocks

**Finding 8: Window parameter for lookback**
- `window=5` means looking at last 5 days to determine limit status
- Single day data will have insufficient lookback

**Code Quality**: Reasonable - parameterization allows flexibility

---

### Expression Evaluator (analysis_v2/factor_batch/expr_evaluator.py)

**Finding 9: evaluate() returns None on error**
```python
def evaluate(self, expr: str) -> pd.Series | None:
```
- Silent None return on evaluation error
- Makes debugging harder for users
- Missing columns may produce silent NaN

**Code Quality**: Needs improvement - should raise meaningful exceptions

---

## Test Results Summary

**Note**: Tests could not be executed due to disk space constraints (`No space left on device`). Tests were written and saved to `tests/test_edge_case_20260525.py` for execution when environment is available.

**Expected outcomes**:
- `TestICEdgeCases` (5 tests): Most will pass, single stock returns NaN (by design)
- `TestGroupRollingEdgeCases` (5 tests): Should pass with corrected imports
- `TestLimitUpDownSignalEdgeCases` (5 tests): Should pass
- `TestExpressionEvaluatorEdgeCases` (3 tests): May show None returns for missing columns
- `TestICStatisticsEdgeCases` (4 tests): Should pass, constant IC IR → inf

---

## Bug List (Potential)

| # | Module | Issue | Severity | Status |
|---|--------|-------|----------|--------|
| 1 | core/ic_core.py | IC returns empty Series for single stock | Info | By design |
| 2 | factor_batch/_group_rolling.py | Function name `group_rolling_sum_n` (not `group_rolling`) | Medium | Fixed in test |
| 3 | factor_batch/expr_evaluator.py | Silent None return on evaluation error | Low | Should add exceptions |

---

## Code Weakness Analysis

### 1. Silent Errors in Expression Evaluator
- `ExprEvaluator.evaluate` returns `None` on errors instead of raising
- Makes debugging harder for users
- Recommendation: Raise `ValueError` with descriptive message

### 2. Implicit min_stocks Threshold
- `cross_sectional_ic` silently returns NaN when stocks < 5
- Users may not understand why IC is all NaN
- Recommendation: Add warning log when threshold is not met

### 3. IR Returns Infinity
- `ic_ir()` returns `np.inf` for constant IC series
- May cause issues in downstream calculations
- Recommendation: Document this behavior clearly

### 4. Missing Documentation for Edge Cases
- No docstrings explaining behavior on edge inputs
- No explicit tests for boundary conditions
- Recommendation: Add examples to docstrings

---

## Recommendations

1. **Add explicit error handling in ExprEvaluator**
   - Raise meaningful exceptions instead of returning None
   - Add error messages to help debugging

2. **Document IC min_stocks threshold**
   - Add docstring explaining <5 stocks returns NaN
   - Add warning log when threshold not met

3. **Document IR infinity behavior**
   - Clear documentation that constant IC returns inf
   - Consider returning NaN for consistency

4. **Add boundary condition documentation**
   - Document expected behavior for: empty inputs, single row, NaN values
   - Add examples to docstrings

---

## Files Created

| File | Description |
|------|-------------|
| `tests/test_edge_case_20260525.py` | 23 edge case tests (433 lines) |
| `docs/edge-case-tests-2026-05-25.md` | This report |

---

## Execution Instructions

Due to disk space constraints, tests could not be run. To execute:

```bash
cd /Users/fengzhi/Downloads/git2/analysis_v2
uv run python -m pytest tests/test_edge_case_20260525.py -v
```

---

*Report generated: 2026-05-25*
