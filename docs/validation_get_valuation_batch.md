# Validation Specification: `get_valuation_batch`

## Overview

`get_valuation_batch` retrieves valuation data for multiple stocks in a single call, returning a dictionary mapping stock symbols to their respective DataFrames.

## Interface Signature

```python
def get_valuation_batch(
    self,
    symbols: List[str],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Dict[str, pd.DataFrame]
```

## Parameter Validation

### `symbols` (Required)

| Rule | Description |
|------|-------------|
| Type | Must be `List[str]` or `tuple(str)` |
| Cannot be | `None`, empty list, or empty tuple |
| Size limit | Maximum 500 symbols per batch |
| Element type | Each element must be a valid stock symbol |

**Valid symbol formats:**
- `"000001"` (6-digit code)
- `"000001.XSHE"` (code with exchange)
- `"600000.SH"`

**Error Handling:**
- `None` → raise `ValidationError` with "symbols cannot be None"
- Empty list → raise `ValidationError` with "symbols list cannot be empty"
- Exceeds 500 → raise `ValidationError` with "symbols list too large: N (max 500)"
- Invalid symbol in list → raise `ValidationError` listing all invalid symbols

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
Dict[str, pd.DataFrame]
```

| Key | Value Type | Description |
|-----|------------|-------------|
| symbol (e.g., `"000001"`) | `pd.DataFrame` | Valuation data for single stock |

### DataFrame Structure (per symbol)

| Property | Value |
|----------|-------|
| Index | `DatetimeIndex` (date-based, ascending order) |
| Columns | `pe_ratio`, `pb_ratio`, `ps_ratio`, `pcf_ratio`, `market_cap`, `circulating_market_cap` |

### Required Columns (per DataFrame)

| Column | Type | Description | Valid Range |
|--------|------|-------------|-------------|
| `pe_ratio` | `float64` | 市盈率 | Positive, `-1`/`-999` for missing |
| `pb_ratio` | `float64` | 市净率 | Positive, `-1`/`-999` for missing |
| `ps_ratio` | `float64` | 市销率 | Positive, `-1`/`-999` for missing |
| `pcf_ratio` | `float64` | 市现率 | Positive, `-1`/`-999` for missing |
| `market_cap` | `float64` | 总市值 | Must be > 0 |
| `circulating_market_cap` | `float64` | 流通市值 | Should be > 0 |

## NaN/Empty Data Handling

| Scenario | Behavior |
|----------|----------|
| Symbol not found | Return empty DataFrame for that symbol (not exception) |
| Partial data | Include available rows, NaN for missing values |
| API error for symbol | Log error, return empty DataFrame for that symbol |
| All symbols failed | Return empty dict `{}` |

## Data Quality Checks

1. **Return Type**: Must be `dict`, not `list` or other types
2. **Key Validation**: All keys should be valid stock symbols
3. **Per-DataFrame Validation**: Same checks as `get_valuation`
   - Index must be `DatetimeIndex`
   - Required columns present
   - No infinite values
   - Market cap > 0

## Error Handling Strategy

| Condition | Response |
|-----------|----------|
| Invalid symbols list | Raise `ValidationError` with all invalid symbols |
| Invalid date format | Raise `ValidationError` with specific field error |
| Date range invalid | Raise `ValidationError` with "start_date must be <= end_date" |
| Individual symbol API error | Log error, continue with other symbols |
| Partial failure | Return results for successful symbols, empty DataFrames for failed |

## Performance Considerations

- Maximum 20 concurrent workers for fetching
- 30-second timeout per symbol
- 0.1-second delay between requests to avoid rate limiting

## Example Usage

```python
# Basic usage
results = data_source.get_valuation_batch(["000001", "600000"])

for symbol, df in results.items():
    print(f"{symbol}: {len(df)} rows")

# With date range
results = data_source.get_valuation_batch(
    symbols=["000001", "600000", "000002"],
    start_date="2024-01-01",
    end_date="2024-12-31"
)

# Validation
from validation_get_valuation_batch import (
    validate_get_valuation_batch_params,
    validate_get_valuation_batch_result
)

# Validate parameters
passed, errors, warnings = validate_get_valuation_batch_params(
    ["000001", "600000"],
    "2024-01-01",
    "2024-12-31"
)
if not passed:
    print(f"Invalid: {errors}")

# Validate batch result
batch_result = validate_get_valuation_batch_result(
    results,
    expected_symbols=["000001", "600000", "000002"]
)
print(f"Batch: {batch_result.successful}/{batch_result.total} successful")
if batch_result.failed > 0:
    print(f"Failed symbols: {list(batch_result.errors.keys())}")
```

## Related Interfaces

- `get_valuation`: Single stock version
- `get_index_valuation`: Index valuation data

## AKShare Implementation Notes

The batch method internally calls `get_valuation` for each symbol using ThreadPoolExecutor:
- `max_workers = min(len(symbols), 20)`
- Individual failures don't stop other fetches
- Timeout per symbol: 30 seconds
- On failure, returns empty DataFrame for that symbol