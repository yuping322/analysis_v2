# Validation Document: get_industry_daily

## Overview

`get_industry_daily` retrieves daily market data for a specified industry index.

## Input Parameters

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `industry` | str | Yes | Industry name (e.g., "银行", "房地产", "医药生物") |
| `start_date` | str or None | No | Start date in YYYY-MM-DD format |
| `end_date` | str or None | No | End date in YYYY-MM-DD format |
| `count` | int or None | No | Number of records to fetch (must be > 0) |

## Validation Rules

### Industry Name Validation

- **Type**: String (not empty, not whitespace-only)
- **Examples**: `"银行"`, `"房地产"`, `"医药生物"`, `"电子"`, `"计算机"`
- **Error Messages**:
  - `"Industry name must be a string, got {type}"`
  - `"Industry name cannot be empty or whitespace-only"`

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

- `"get_industry_daily returned None, expected DataFrame"`
- `"get_industry_daily must return pd.DataFrame, got {type}"`
- `"get_industry_daily returned empty DataFrame"`
- `"get_industry_daily returned DataFrame with missing columns: {missing}. Required columns: {required}"`
- `"get_industry_daily returned DataFrame with all NaN values in columns: {columns}"`

## Usage Example

```python
from validation_get_industry_daily import (
    validate_get_industry_daily,
    validate_get_industry_daily_inputs,
    validate_industry_name,
    validate_date_format,
    validate_count,
    ValidationError
)

try:
    validate_get_industry_daily_inputs(
        industry="银行",
        start_date="2024-01-01",
        end_date="2024-12-31",
        count=100
    )
    print("Inputs are valid")
except ValidationError as e:
    print(f"Validation failed: {e}")

df = get_industry_daily("银行", count=100)
validate_industry_daily_result(df, require_change_pct=True)
```

## Common Industry Names

| Industry | Description |
|----------|-------------|
| `银行` | Banking |
| `房地产` | Real Estate |
| `医药生物` | Pharmaceutical & Biotechnology |
| `电子` | Electronics |
| `计算机` | Computer |
| `房地产` | Real Estate |
| `汽车` | Automotive |
| `化工` | Chemical |

## Exception Hierarchy

```
ValidationError (Custom exception)
└── Raised for all validation failures with specific error messages
```
