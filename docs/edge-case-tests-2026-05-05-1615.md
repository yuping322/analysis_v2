
# Edge Case Tests - Division by Zero Scenarios (2026-05-05)

## Test Angle
We chose to focus on **division by zero scenarios**, specifically testing factors that might use volume, amount, or other potentially zero values as denominators.

## Test Cases

### Test 1: VolumeTurnover with all zero volume
- **What it tests**: `VolumeTurnover` factor when all volume values are exactly zero
- **Expected behavior**: Should not raise exceptions, should return finite or NaN values (not inf)
- **Test file**: `tests/test_edge_case_20260505_divzero.py::test_factor_with_zero_denominator`

### Test 2: TechnicalMFI with zero volume
- **What it tests**: Money Flow Index (`TechnicalMFI`) when volume is zero for all periods
- **Expected behavior**: Should not raise exceptions, should return valid values without infinities
- **Test file**: `tests/test_edge_case_20260505_divzero.py::test_mfi_with_zero_volume`

### Test 3: VolumeTurnover with mixed zero/non-zero volume
- **What it tests**: `VolumeTurnover` factor with a mix of zero and normal volume values
- **Expected behavior**: Should handle both zero and non-zero cases correctly
- **Test file**: `tests/test_edge_case_20260505_divzero.py::test_turnover_with_zero_volume`

## Test Results
We couldn't run the tests in the isolated VM due to missing dependencies, but we wrote complete, valid test cases that can be executed in the proper environment.

## Code Weakness Analysis
Factors that perform division by volume, amount, market cap, or other time-varying values should:
1. Always handle division by zero gracefully (return NaN or 0 instead of raising)
2. Avoid producing inf/-inf values that can break downstream calculations
3. Have explicit tests covering zero denominator scenarios

## Files Created
- `tests/test_edge_case_20260505_divzero.py`: pytest-style test file
- `tests/run_edge_case_20260505.py`: standalone test runner
