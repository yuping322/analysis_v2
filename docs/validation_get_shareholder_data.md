# get_shareholder_data Validation Documentation

## Overview

`get_shareholder_data` retrieves shareholder concentration data for Chinese A-share stocks, showing the number of shareholders, changes in shareholder count, and average shares held per shareholder.

## Interface Signature

```python
def get_shareholder_data(
    symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> pd.DataFrame
```

## Parameter Validation

### symbol (Required)

- **Type**: `str`
- **Format**: `"XXXXXX.XSHG"` or `"XXXXXX.XSHE"` (6 digits + exchange suffix)
- **Valid Values**:
  - `XSHG` - Shanghai Stock Exchange
  - `XSHE` - Shenzhen Stock Exchange

| Valid Examples | Invalid Examples |
|----------------|------------------|
| `"000001.XSHG"` | `"000001"` (missing suffix) |
| `"600000.XSHG"` | `"000001.XBR"` (invalid suffix) |
| `"399001.XSHE"` | `"000001XSHG"` (missing dot) |
| `"002594.XSHE"` | `"ABCDEF.XSHG"` (non-numeric) |

### start_date (Optional)

- **Type**: `str` or `None`
- **Format**: `"YYYY-MM-DD"` (e.g., `"2024-01-01"`)
- **Constraints**: If provided, must be valid date with month 1-12, day 1-31

### end_date (Optional)

- **Type**: `str` or `None`
- **Format**: `"YYYY-MM-DD"` (e.g., `"2024-12-31"`)
- **Constraints**: If provided, must be valid date; cannot be before start_date

## Return Value

### Type

`pd.DataFrame`

### Required Columns

| Column Name | Type | Description | Valid Range |
|-------------|------|-------------|-------------|
| `num_shareholders` | numeric | Total number of shareholders | `> 0` |
| `num_shareholders_change` | numeric | Change in shareholder count | Can be negative |
| `avg_hold_shares` | numeric | Average shares per shareholder | `> 0` |

### DataFrame Index

- Should be a `DatetimeIndex` with dates as index values
- Index values should not be `NaT`

### Empty Result Handling

- If no data is available for the given symbol and date range, the function may return an empty DataFrame
- Empty DataFrames are considered valid but may indicate:
  - Delisted symbol
  - Symbol not found
  - No data in the specified date range

## Value Range Validation

```
num_shareholders > 0         # Must be positive integer
num_shareholders_change >= ?  # Can be negative (shareholders reduced)
avg_hold_shares > 0           # Must be positive
```

## Error Scenarios

| Error Condition | Error Message |
|-----------------|---------------|
| symbol is empty | `"Stock symbol cannot be empty"` |
| symbol wrong format | `"Invalid stock symbol format: '...' Expected format: '000001.XSHG'"` |
| start_date wrong format | `"Invalid start_date format: '...' Expected format: YYYY-MM-DD"` |
| end_date wrong format | `"Invalid end_date format: '...' Expected format: YYYY-MM-DD"` |
| start_date > end_date | `"start_date '2024-12-31' cannot be greater than end_date '2024-01-01'"` |
| Returned None | `"get_shareholder_data returned None, expected DataFrame"` |
| Wrong return type | `"get_shareholder_data must return pd.DataFrame, got ..."` |
| Empty DataFrame | `"get_shareholder_data returned empty DataFrame"` |
| Missing columns | `"get_shareholder_data returned DataFrame with missing columns: [...]"` |
| All NaN in required cols | `"get_shareholder_data returned DataFrame with all NaN values in columns: [...]"` |
| num_shareholders <= 0 | `"num_shareholders must be > 0, found N invalid values"` |
| avg_hold_shares <= 0 | `"avg_hold_shares must be > 0, found N invalid values"` |

## Usage Examples

```python
import pandas as pd
from validation_get_shareholder_data import (
    validate_get_shareholder_data,
    ValidationError
)

# Valid call
try:
    validate_get_shareholder_data(
        symbol="000001.XSHG",
        start_date="2024-01-01",
        end_date="2024-12-31"
    )
    print("Input validation passed")
except ValidationError as e:
    print(f"Validation failed: {e}")

# Validate result
df = get_shareholder_data("000001.XSHG", "2024-01-01", "2024-12-31")
try:
    validate_shareholder_data_result(df)
    print("Result validation passed")
except ValidationError as e:
    print(f"Result validation failed: {e}")
```

## akshare Integration Notes

This validation is based on the `akshare` library's `stock_shareholder_em` function pattern:
- Symbol format follows Chinese A-share stock notation
- Date range filters the shareholder data by record date
- The DataFrame contains shareholder concentration metrics
