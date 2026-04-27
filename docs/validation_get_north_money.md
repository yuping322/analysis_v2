# Validation Document: `get_north_money`

## Interface Overview

| Attribute | Value |
|-----------|-------|
| **Interface Name** | `get_north_money` |
| **Description** | Northbound money flow (北向资金) - aggregate flow data without stock symbol |
| **Data Source** | East Money (东方财富) - `stock_hsgt_hist_em` |
| **Return Type** | `pd.DataFrame` with `DatetimeIndex` |

## Parameter Specification

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `start_date` | `str` or `None` | No | `None` | Start date in YYYY-MM-DD format |
| `end_date` | `str` or `None` | No | `None` | End date in YYYY-MM-DD format |

### Parameter Validation Rules

1. **Date Format**: Must be `YYYY-MM-DD` (e.g., "2024-01-15") or `None`
2. **Date Range**: `end_date` must not be before `start_date`
3. **No Symbol**: This interface does not accept a stock symbol (aggregate data)

### Valid Examples

```python
# No dates (fetch all available)
get_north_money()

# With date range
get_north_money(start_date="2024-01-01", end_date="2024-01-31")

# Single date
get_north_money(end_date="2024-01-15")
```

## Return Value Specification

### DataFrame Structure

| Index | Type | Description |
|-------|------|-------------|
| `index` | `pd.DatetimeIndex` | Date of the record |

### Required Columns

| Column | Type | Description | Validation |
|--------|------|-------------|------------|
| `net_inflow` | `float` | Net inflow amount (元) | Numeric, can be negative |
| `buy_amount` | `float` | Total buy amount (元) | Numeric, non-negative |
| `sell_amount` | `float` | Total sell amount (元) | Numeric, non-negative |

### DataFrame Example

```python
               net_inflow    buy_amount    sell_amount
date
2024-01-15   1500000000.0   8000000000.0   6500000000.0
2024-01-16   1200000000.0   7500000000.0   6300000000.0
```

## Validation Rules

### Input Validation

| Rule | Error Type | Description |
|------|------------|-------------|
| `start_date` type | `ParameterTypeError` | Must be str or None |
| `end_date` type | `ParameterTypeError` | Must be str or None |
| Date format | `DateFormatError` | Must match YYYY-MM-DD |
| Date range | `DateFormatError` | end_date >= start_date |

### Output Validation

| Rule | Error Type | Description |
|------|------------|-------------|
| Return type | `ReturnTypeError` | Must be `pd.DataFrame` |
| Required columns | `ColumnError` | Must contain net_inflow, buy_amount, sell_amount |
| Empty DataFrame | `EmptyDataError` | Allowed (no data for range) |
| Numeric columns | `NorthMoneyValidationError` | All columns must be numeric |

## Error Handling

```python
from docs.validation_get_north_money import (
    validate_north_money,
    NorthMoneyValidationError,
    DateFormatError,
    ColumnError,
)

try:
    validate_north_money(
        start_date="2024-01-01",
        end_date="2024-01-31",
        result=df
    )
except DateFormatError as e:
    print(f"Invalid date format: {e}")
except ColumnError as e:
    print(f"Missing columns: {e}")
except NorthMoneyValidationError as e:
    print(f"Validation error: {e}")
```

## Edge Cases

| Case | Handling |
|------|----------|
| Empty DataFrame | Pass validation (no data for range) |
| All NaN values | Pass validation (let downstream handle) |
| Future dates | Pass validation (akshare returns empty) |
| Invalid date format | Raise `DateFormatError` |
| Wrong column types | Raise `NorthMoneyValidationError` |

## Implementation Notes

- This interface does **not** require a symbol parameter
- Data represents aggregate northbound flow across all stocks
- Units are typically in Chinese Yuan (元)
- Negative `net_inflow` indicates net outflow (southbound flow)