# Validation Document: get_limit_list

## Overview

`get_limit_list` retrieves limit up/down (涨停/跌停) list data for A-share stocks, including limit type, consecutive limit count, number of times limit was opened, and order amount at limit.

## Input Parameters

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `symbol` | str | Yes | A-share stock code (6 digits, e.g., "000001", "600000") |
| `start_date` | str or None | No | Start date in YYYY-MM-DD format |
| `end_date` | str or None | No | End date in YYYY-MM-DD format |

## Validation Rules

### Symbol Validation

- **Format**: 6-digit numeric string (`^\d{6}$`)
- **Examples**: `"000001"`, `"600000"`, `"601318"`, `"688001"`
- **A-share ranges**:
  - `000xxx-099xxx`: Shenzhen main board
  - `002xxx`: Shenzhen SME board
  - `300xxx`: Shenzhen ChiNext
  - `600xxx-605xxx`: Shanghai main board
  - `688xxx`: Shanghai STAR market
- **Error Messages**:
  - `"Symbol must be a string, got {type}"`
  - `"Symbol cannot be empty"`
  - `"Invalid symbol format: '{symbol}'. Expected 6-digit A-share stock code"`
  - `"Invalid A-share symbol range: '{symbol}'. Valid ranges: 000xxx-099xxx (Shenzhen), 600xxx-605xxx (Shanghai), 688xxx (STAR)"`

### Date Validation

- **Format**: YYYY-MM-DD (e.g., "2024-01-01")
- **Allowed Values**: None or valid date string
- **Error Messages**:
  - `"{param} must be a string or None, got {type}"`
  - `"Invalid {param} format: '{date}'. Expected YYYY-MM-DD"`
  - `"Invalid {param} values: {date}"`

### Date Range Validation

- **Rule**: `start_date` cannot be greater than `end_date`
- **Error Message**: `"start_date '{start}' cannot be greater than end_date '{end}'"`

## Return Type Validation

- **Type**: `pd.DataFrame`
- **Required Columns**: `limit_type`, `limit_count`, `open_times`, `limit_amount`
- **Index**: `pd.DatetimeIndex`

### Column Specifications

| Column | Type | Description | Valid Range |
|--------|------|-------------|-------------|
| `limit_type` | str | Limit type | "涨停", "跌停", "normal", "up", "down", or None |
| `limit_count` | int | Consecutive limit up/down count | >= 0 |
| `open_times` | int | Number of times limit was opened | >= 0 |
| `limit_amount` | float | Order amount at limit (CNY) | >= 0 |

### Value Range Rules

- `limit_type`: Must be one of `{"涨停", "跌停", "normal", "up", "down", None}`
- `limit_count`: Must be >= 0, integer (1 = first limit up, 2 = second consecutive limit up, etc.)
- `open_times`: Must be >= 0, integer (number of times the limit was opened during the session)
- `limit_amount`: Must be >= 0, float (order amount at limit price in CNY)

### Error Messages

- `"get_limit_list returned None, expected DataFrame"`
- `"get_limit_list must return pd.DataFrame, got {type}"`
- `"get_limit_list returned empty DataFrame"`
- `"get_limit_list returned DataFrame with missing columns: {missing}"`
- `"get_limit_list DataFrame must have DatetimeIndex, got {type}"`
- `"get_limit_list DataFrame index contains NaT values"`
- `"limit_count must be >= 0, found {n} negative values"`
- `"limit_count must be integer, found {n} non-integer values"`
- `"open_times must be >= 0, found {n} negative values"`
- `"limit_amount must be >= 0, found {n} negative values"`
- `"limit_type must be one of {valid_types}, found values: {invalid_values}"`

## Usage Example

```python
from validation_get_limit_list import (
    validate_get_limit_list,
    validate_get_limit_list_inputs,
    validate_symbol,
    validate_date_format,
    validate_limit_list_result,
    ValidationError
)

# Validate inputs
try:
    validate_get_limit_list_inputs(
        symbol="000001",
        start_date="2024-01-01",
        end_date="2024-12-31"
    )
    print("Inputs are valid")
except ValidationError as e:
    print(f"Validation failed: {e}")

# Full validation (inputs + result)
df = get_limit_list("000001", "2024-01-01", "2024-12-31")
is_valid, error = validate_get_limit_list(
    symbol="000001",
    start_date="2024-01-01",
    end_date="2024-12-31",
    result=df
)
if is_valid:
    print("Data is valid")
else:
    print(f"Validation failed: {error}")
```

## Limit List Data Interpretation

### limit_type Values

| Value | Meaning |
|-------|---------|
| `"涨停"` / `"up"` | Limit up (daily price limit reached on upside) |
| `"跌停"` / `"down"` | Limit down (daily price limit reached on downside) |
| `"normal"` | Normal trading (not at limit) |
| `None` | No data or normal trading |

### limit_count Meaning

- `1`: First limit up/down in a streak
- `2`: Second consecutive limit up/down
- `3`+: Extended limit up/down streak
- `0` or `None`: Normal trading day

### open_times Meaning

- `0`: Limit reached and maintained until close
- `1+`: Number of times the limit was broken during the session and then re-reached

### limit_amount Meaning

- Order amount at the limit price (in CNY)
- Higher values indicate stronger investor interest
- Can be very large (e.g., 1e8 = 100 million CNY)

## Notes

- Limit up/down data is useful for identifying momentum stocks
- Consecutive limit days (`limit_count`) indicate strong trends
- `open_times` > 0 suggests market hesitation or profit-taking
- `limit_amount` can be used to gauge the strength of the limit
- Data may contain gaps (normal trading days between limit days)
