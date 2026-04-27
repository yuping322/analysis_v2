# Validation Document: `get_north_money_holdings`

## Interface Overview

| Attribute | Value |
|-----------|-------|
| **Interface Name** | `get_north_money_holdings` |
| **Description** | Northbound holdings (北向持股) - per-stock holdings data |
| **Data Source** | East Money (东方财富) - `stock_hsgt_individual_em` |
| **Return Type** | `pd.DataFrame` with `DatetimeIndex` |

## Parameter Specification

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `symbol` | `str` | Yes | - | Stock code (e.g., "000001.XSHE" or "000001") |
| `start_date` | `str` or `None` | No | `None` | Start date in YYYY-MM-DD format |
| `end_date` | `str` or `None` | No | `None` | End date in YYYY-MM-DD format |

### Parameter Validation Rules

1. **Symbol**: Required, must be 6-digit stock code with optional suffix (.XSHG or .XSHE)
2. **Date Format**: Must be `YYYY-MM-DD` (e.g., "2024-01-15") or `None`
3. **Date Range**: `end_date` must not be before `start_date`

### Valid Examples

```python
# Basic usage
get_north_money_holdings("000001.XSHE")

# With date range
get_north_money_holdings("000001", start_date="2024-01-01", end_date="2024-01-31")

# Single end date
get_north_money_holdings("600519", end_date="2024-01-15")
```

## Return Value Specification

### DataFrame Structure

| Index | Type | Description |
|-------|------|-------------|
| `index` | `pd.DatetimeIndex` | Date of the record |

### Required Columns

| Column | Type | Description | Validation |
|--------|------|-------------|------------|
| `hold_shares` | `float` | Number of shares held (股) | Numeric, non-negative |
| `hold_ratio` | `float` | Share holding ratio | Numeric, **0 ≤ value ≤ 1** |
| `hold_amount` | `float` | Holding value (元) | Numeric, non-negative |

### DataFrame Example

```python
               hold_shares  hold_ratio  hold_amount
date
2024-01-15   1000000000.0     0.0523   15000000000.0
2024-01-16   1100000000.0     0.0541   16500000000.0
```

## Validation Rules

### Input Validation

| Rule | Error Type | Description |
|------|------------|-------------|
| `symbol` type | `ParameterTypeError` | Must be str |
| `symbol` format | `SymbolError` | Must be 6-digit code with optional .XSHG/.XSHE |
| `symbol` empty | `SymbolError` | Cannot be empty |
| Date format | `DateFormatError` | Must match YYYY-MM-DD |
| Date range | `DateFormatError` | end_date >= start_date |

### Output Validation

| Rule | Error Type | Description |
|------|------------|-------------|
| Return type | `ReturnTypeError` | Must be `pd.DataFrame` |
| Required columns | `ColumnError` | Must contain hold_shares, hold_ratio, hold_amount |
| Empty DataFrame | `EmptyDataError` | Pass (no data for range) |
| hold_ratio range | `ValueRangeError` | Must be between 0 and 1 |
| Numeric columns | `NorthMoneyHoldingsValidationError` | All columns must be numeric |

## Error Handling

```python
from docs.validation_get_north_money_holdings import (
    validate_north_money_holdings,
    NorthMoneyHoldingsValidationError,
    SymbolError,
    DateFormatError,
    ValueRangeError,
)

try:
    validate_north_money_holdings(
        symbol="000001.XSHE",
        start_date="2024-01-01",
        end_date="2024-01-31",
        result=df
    )
except SymbolError as e:
    print(f"Invalid symbol: {e}")
except DateFormatError as e:
    print(f"Invalid date format: {e}")
except ValueRangeError as e:
    print(f"Value out of range: {e}")
except NorthMoneyHoldingsValidationError as e:
    print(f"Validation error: {e}")
```

## Edge Cases

| Case | Handling |
|------|----------|
| Empty DataFrame | Pass validation (no data for range) |
| All NaN values | Pass validation (let downstream handle) |
| hold_ratio > 1 | Raise `ValueRangeError` |
| hold_ratio < 0 | Raise `ValueRangeError` |
| Invalid symbol | Raise `SymbolError` |
| Future dates | Pass validation (akshare returns empty) |

## Implementation Notes

- **Symbol is required** unlike `get_north_money` which is aggregate
- `hold_ratio` represents the proportion of total shares, must be in [0, 1]
- Data represents northbound investor holdings for a specific stock
- Units: shares (股) for hold_shares, Yuan (元) for hold_amount