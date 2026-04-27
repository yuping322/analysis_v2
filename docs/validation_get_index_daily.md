# Validation Document: get_index_daily

## Overview

`get_index_daily` retrieves daily market data for a specified index symbol.

## Input Parameters

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `symbol` | str | Yes | Index symbol in format "000300.XSHG" or "399001.XSHE" |
| `start_date` | str or None | No | Start date in YYYY-MM-DD format |
| `end_date` | str or None | No | End date in YYYY-MM-DD format |
| `count` | int or None | No | Number of records to fetch (must be > 0) |

## Validation Rules

### Symbol Validation

- **Format**: Must match pattern `^\d{6}\.(XSHG|XSHE)$`
- **Examples**: `"000300.XSHG"`, `"399001.XSHE"`, `"000905.XSHG"`
- **Error Messages**:
  - `"Index symbol must be a string, got {type}"`
  - `"Index symbol cannot be empty"`
  - `"Invalid index symbol format: '{symbol}'. Expected format: '000300.XSHG' or '399001.XSHE' (6 digits + .XSHG/.XSHE)"`

### Date Validation

- **Format**: YYYY-MM-DD (e.g., "2024-01-01")
- **Allowed Values**: None or valid date string
- **Error Messages**:
  - `"Date must be a string or None, got {type}"`
  - `"Invalid date format: '{date}'. Expected format: YYYY-MM-DD (e.g., '2024-01-01')"`
  - `"Invalid date values: {date}"`

### Count Validation

- **Type**: int or None
- **Constraint**: Must be > 0 when provided
- **Error Messages**:
  - `"Count must be an integer, got {type}"`
  - `"Count must be greater than 0, got {count}"`

### Date Range Validation

- **Rule**: `start_date` cannot be greater than `end_date`
- **Error Message**: `"start_date '{start_date}' cannot be greater than end_date '{end_date}'"`

## Return Type Validation

- **Type**: `pd.DataFrame`
- **Required Columns**: `open`, `high`, `low`, `close`, `volume`, `amount`
- **Optional Columns**: `change_pct` (required when `require_change_pct=True`)
- **Constraints**:
  - DataFrame must not be None
  - DataFrame must not be empty
  - All required columns must be present
  - Columns must not contain all NaN values

### Error Messages

- `"get_index_daily returned None, expected DataFrame"`
- `"get_index_daily must return pd.DataFrame, got {type}"`
- `"get_index_daily returned empty DataFrame"`
- `"get_index_daily returned DataFrame with missing columns: {missing}. Required columns: {required}"`
- `"get_index_daily returned DataFrame with all NaN values in columns: {columns}"`

## Usage Example

```python
from validation_get_index_daily import (
    validate_get_index_daily,
    validate_get_index_daily_inputs,
    validate_index_symbol,
    validate_date_format,
    validate_count,
    ValidationError
)

try:
    validate_get_index_daily_inputs(
        symbol="000300.XSHG",
        start_date="2024-01-01",
        end_date="2024-12-31",
        count=100
    )
    print("Inputs are valid")
except ValidationError as e:
    print(f"Validation failed: {e}")

df = get_index_daily("000300.XSHG", count=100)
validate_index_daily_result(df, require_change_pct=True)
```

## Common Index Symbols

| Symbol | Description |
|--------|-------------|
| `000300.XSHG` | CSI 300 Index |
| `000905.XSHG` | CSI 500 Index |
| `000001.XSHG` | Shanghai Composite Index |
| `399001.XSHE` | Shenzhen Component Index |
| `399006.XSHE` | ChiNext Index |

## Exception Hierarchy

```
ValidationError (Custom exception)
└── Raised for all validation failures with specific error messages
```
