# Validation Specification: `get_valuation`

## Overview

`get_valuation` retrieves single stock valuation data including PE, PB, PS, PCF ratios and market cap information.

## Interface Signature

```python
def get_valuation(
    self,
    symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame
```

## Parameter Validation

### `symbol` (Required)

| Rule | Description |
|------|-------------|
| Type | Must be `str`, cannot be `None` |
| Format | 6-digit stock code, optionally with exchange suffix |
| Valid formats | `"000001"`, `"000001.XSHE"`, `"600000.SH"` |
| Exchange codes | `XSHE` ( Shenzhen ), `XSHG` ( Shanghai ), `SZ`, `SH` |
| Pattern | Must match `^\d{6}$` for bare code or `^\d{6}\.(XSHE|XSHG|SZ|SH)$` with suffix |

**Error Handling:**
- `None` → raise `ValidationError` with "symbol cannot be None"
- Empty string or whitespace → raise `ValidationError` with "symbol cannot be empty"
- Invalid format → raise `ValidationError` with descriptive message

### `start_date` (Optional)

| Rule | Description |
|------|-------------|
| Type | `str` or `None` |
| Format | `YYYY-MM-DD` (ISO 8601) |
| Constraint | Must be valid calendar date |

**Error Handling:**
- Invalid format → raise `ValidationError` with "start_date must be in YYYY-MM-DD format"
- Invalid date → raise `ValidationError` with "start_date contains invalid date"

### `end_date` (Optional)

| Rule | Description |
|------|-------------|
| Type | `str` or `None` |
| Format | `YYYY-MM-DD` (ISO 8601) |
| Constraint | Must be valid calendar date |
| Cross-validation | `start_date` ≤ `end_date` when both provided |

**Error Handling:**
- Invalid format → raise `ValidationError` with "end_date must be in YYYY-MM-DD format"
- Invalid date → raise `ValidationError` with "end_date contains invalid date"
- `start_date > end_date` → raise `ValidationError` with "start_date must be <= end_date"

## Return Type

```python
pd.DataFrame
```

| Property | Value |
|----------|-------|
| Index | `DatetimeIndex` (date-based, ascending order) |
| Columns | See below |

### Required Columns

| Column | Type | Description | Valid Range |
|--------|------|-------------|-------------|
| `pe_ratio` | `float64` | 市盈率 (Price-to-Earnings Ratio) | Positive numbers, `-1` or `-999` indicates missing data |
| `pb_ratio` | `float64` | 市净率 (Price-to-Book Ratio) | Positive numbers, `-1` or `-999` indicates missing data |
| `ps_ratio` | `float64` | 市销率 (Price-to-Sales Ratio) | Positive numbers, `-1` or `-999` indicates missing data |
| `pcf_ratio` | `float64` | 市现率 (Price-to-Cash-Flow Ratio) | Positive numbers, `-1` or `-999` indicates missing data |
| `market_cap` | `float64` | 总市值 (Total Market Capitalization) | Must be > 0 |
| `circulating_market_cap` | `float64` | 流通市值 (Circulating Market Capitalization) | Should be > 0 |

### Value Range Constraints

| Column | Expected Range | Out-of-Range Indicator |
|--------|----------------|------------------------|
| `pe_ratio` | > 0 (or -1/-999 for missing) | Negative values (except -1, -999) |
| `pb_ratio` | > 0 (or -1/-999 for missing) | Negative values (except -1, -999) |
| `ps_ratio` | > 0 (or -1/-999 for missing) | Negative values (except -1, -999) |
| `pcf_ratio` | > 0 (or -1/-999 for missing) | Negative values (except -1, -999) |
| `market_cap` | > 0 | ≤ 0 is invalid |
| `circulating_market_cap` | >= 0 | < 0 is invalid |

### NaN/Empty Data Handling

| Scenario | Behavior |
|----------|----------|
| Data not available for symbol | Return empty DataFrame with proper columns |
| Partial missing values | Include row with NaN for missing columns |
| Missing indicator values | Use `-1` or `-999` (akshare convention) |

## Data Quality Checks

1. **Index Validation**: Must be `DatetimeIndex`, sorted ascending
2. **Duplicate Detection**: Warn if index contains duplicate dates
3. **Range Validation**: Ratio columns should be positive (or -1/-999)
4. **Infinity Check**: No `inf` or `-inf` values allowed
5. **Data Completeness**: Warn if >10% of values are NaN in any column

## Error Handling Strategy

| Condition | Response |
|-----------|----------|
| Invalid parameters | Raise `ValidationError` with descriptive message |
| API returns empty | Return empty DataFrame with correct columns (not exception) |
| API error | Log error, return empty DataFrame |
| Data quality issues | Add warnings to result, don't fail |

## Example Usage

```python
# Basic usage
result = data_source.get_valuation("000001.XSHE")

# With date range
result = data_source.get_valuation(
    symbol="000001.XSHE",
    start_date="2024-01-01",
    end_date="2024-12-31"
)

# Validation
from validation_get_valuation import validate_get_valuation_params, validate_get_valuation_result

# Validate parameters
param_result = validate_get_valuation_params("000001.XSHE", "2024-01-01", "2024-12-31")
if not param_result.passed:
    print(f"Invalid parameters: {param_result.errors}")

# Validate result
df = data_source.get_valuation("000001.XSHE")
result = validate_get_valuation_result(df)
if not result.passed:
    print(f"Data validation failed: {result.errors}")
else:
    print("Validation passed")
```

## Related Interfaces

- `get_valuation_batch`: Batch version for multiple symbols
- `get_index_valuation`: Similar data for indices

## AKShare Implementation Notes

The akshare adapter uses `ak.stock_value_em()` which returns:
- `总市值` → `market_cap`
- `流通市值` → `circulating_market_cap`
- `PE(TTM)` → `pe_ratio`
- `市净率` → `pb_ratio`
- `市销率` → `ps_ratio`
- `市现率` → `pcf_ratio`