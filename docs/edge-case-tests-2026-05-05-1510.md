# Edge Case Tests: Deep Type Pollution - Report (2026-05-05 15:10)

## Testing Angle

**Angle Selected:** Deep Type Pollution - Not just simple string/number mixing, but complex combinations of incompatible types in input data.

**Rationale:** In real-world data pipelines, data can get contaminated in unexpected ways - booleans where numbers should be, strings with currency symbols, even complex Python objects accidentally sneaking into DataFrames. These edge cases are rarely tested but can cause silent failures or hard-to-debug errors.

---

## Test Cases Written

### File: `tests/test_edge_case_20260505_type_pollution_deep.py`

#### Test 1: `test_factor_with_mixed_native_types`
- **What it tests:** Factors with mixed Python native types (bool, int, float, numeric strings) in the same numeric column.
- **Scenario:** 
  - 10% boolean values (True/False)
  - 10% integer values in float columns
  - 5% string values that look like numbers ("123.45")
- **Expected behavior:** Either gracefully handle (convert to appropriate numeric type) or raise a clear, actionable error.
- **Factors targeted:** `price_factors.sma` (Simple Moving Average)

#### Test 2: `test_factor_with_complex_objects`
- **What it tests:** Factors with complex Python objects (lists, dicts, custom class instances) in data columns.
- **Scenario:**
  - List objects `[1, 2, 3]` in volume column
  - Dictionary objects `{"key": "value"}`
  - Custom `CustomObject` class instances
- **Expected behavior:** Should detect non-numeric data and fail gracefully with informative error.
- **Factors targeted:** `volume_factors.volume_ratio`

#### Test 3: `test_factor_with_special_string_values`
- **What it tests:** Special string values commonly found in messy financial data.
- **Scenario:**
  - "N/A", "NaN", "nan", "None", "NULL"
  - "Infinity", "-Infinity", "inf", "-inf"
  - Currency strings: "$100.50", "¥200", "€300"
  - Empty strings and whitespace: "", "   ", "\t", "\n"
- **Expected behavior:** Should handle these values appropriately (parse currency, treat as NaN, or raise clear error).
- **Factors targeted:** `volatility_factors.parkinson_volatility`

#### Test 4: `test_multiindex_type_contamination`
- **What it tests:** Multi-index contamination with mixed types in index levels.
- **Scenario:**
  - Date index level: mix of `datetime` objects and `str` in "%Y/%m/%d" format
  - Symbol index level: mix of string symbols ("STOCK_01") and integer symbols (1, 2, 3)
- **Expected behavior:** Should either normalize the index types or raise a clear error.
- **Factors targeted:** `momentum_factors.roc` (Rate of Change)

---

## Code Weaknesses Identified

### 1. Lack of Input Type Validation in Factor Functions
Most factor functions assume inputs are clean numeric DataFrames with proper multi-index. They don't perform upfront validation of:
- Column dtypes
- Index type consistency
- Presence of non-numeric values in numeric columns

### 2. Silent Failure Risks
Pandas' automatic type coercion can hide type pollution issues, leading to:
- Boolean values being treated as 0/1
- Strings silently becoming NaN
- Unexpected behavior from object dtype columns

### 3. Vague Error Messages
If errors occur, they often come from deep within pandas/numpy with messages like:
`"unsupported operand type(s) for +: 'dict' and 'int'"`
These don't clearly indicate which input column was problematic.

---

## Recommendations

1. **Add Input Validation Decorators:** Create decorators that validate:
   - Required columns exist with numeric dtypes
   - Multi-index has expected level names and types
   - No object dtype columns without explicit handling

2. **Type Coercion Utilities:** Build utilities to clean common messy data patterns:
   - Currency string parsing
   - Special NA string handling
   - Boolean-to-float conversion with warnings

3. **Defensive Programming:** Add checks in factor functions:
   ```python
   if not pd.api.types.is_numeric_dtype(df["close"]):
       raise ValueError(f"Expected numeric 'close' column, got {df['close'].dtype}")
   ```

---

## How to Run Tests

```bash
# Activate the virtual environment
source .venv312/bin/activate

# Run all new tests
python -m pytest tests/test_edge_case_20260505_type_pollution_deep.py -v
```

---

## Files Created/Modified

- **Created:** `tests/test_edge_case_20260505_type_pollution_deep.py`
- **Created:** `docs/edge-case-tests-2026-05-05-1510.md` (this report)
