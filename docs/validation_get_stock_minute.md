# get_stock_minute Validation Documentation

## Interface Overview

```python
def get_stock_minute(
    symbol: str,
    date: str,
    freq: MinuteFreq = "5min",
) -> pd.DataFrame
```

Retrieves single stock minute-level trading data.

## Parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `symbol` | `str` | Yes | - | Stock code (e.g., "000001.XSHE" or "000001") |
| `date` | `str` | Yes | - | Trading date in YYYY-MM-DD format |
| `freq` | `MinuteFreq` | No | "5min" | Minute frequency |

### Frequency Options

| Value | Description |
|-------|-------------|
| `1min` | 1-minute data |
| `5min` | 5-minute data (default) |
| `15min` | 15-minute data |
| `30min` | 30-minute data |
| `60min` | 60-minute data |

## Returns

`pd.DataFrame` with the following structure:

| Column | Type | Description |
|--------|------|-------------|
| `open` | `float64` | Opening price |
| `high` | `float64` | Highest price |
| `low` | `float64` | Lowest price |
| `close` | `float64` | Closing price |
| `volume` | `float64` | Trading volume (shares) |
| `amount` | `float64` | Trading amount (CNY) |

**Index**: `DatetimeIndex` representing the timestamp of each bar.

## Validation Rules

### 1. Parameter Type Checking

- `symbol` must be a non-empty string
- `date` must be a non-empty string
- `freq` must be a non-empty string

### 2. Date Format Validation

- Must match pattern: `YYYY-MM-DD`
- Year: 4 digits
- Month: 01-12
- Day: 01-31

### 3. Frequency Validation

- Must be one of: `"1min"`, `"5min"`, `"15min"`, `"30min"`, `"60min"`

### 4. Stock Code Format Validation

- 6-digit numeric code
- Optional exchange suffix: `.XSHG` (Shanghai) or `.XSHE` (Shenzhen)
- Examples: `000001`, `600000.XSHG`, `000001.XSHE`

### 5. Return Type Checking

- Return must be `pd.DataFrame`
- Non-DataFrame types raise `ReturnTypeError`

### 6. Required Columns Checking

| Column | Required | Type |
|--------|----------|------|
| `open` | Yes | float64 |
| `high` | Yes | float64 |
| `low` | Yes | float64 |
| `close` | Yes | float64 |
| `volume` | Yes | float64 |
| `amount` | Yes | float64 |

### 7. NaN/Empty Handling

- DataFrame must not be empty
- Required columns must not contain only NaN values
- All numeric columns must contain valid numeric types

## Exception Classes

| Exception | Raised When |
|-----------|-------------|
| `ParameterTypeError` | Parameter is not of expected type |
| `DateFormatError` | Date format is invalid |
| `FrequencyError` | Frequency is not a valid option |
| `StockCodeError` | Stock code format is invalid |
| `ReturnTypeError` | Return value is not a DataFrame |
| `ColumnError` | Required columns are missing |
| `EmptyDataError` | DataFrame is empty or all NaN |

## Usage Example

```python
from docs.validation_get_stock_minute import (
    validate_stock_minute,
    validate_stock_minute_params,
    validate_stock_minute_result,
)

# Validate parameters only
validate_stock_minute_params("000001.XSHE", "2024-01-15", "5min")

# Validate result only
df = ds.get_stock_minute("000001.XSHE", "2024-01-15", "5min")
validate_stock_minute_result(df)

# Full validation
df = ds.get_stock_minute("000001.XSHE", "2024-01-15", "5min")
validate_stock_minute("000001.XSHE", "2024-01-15", "5min", df)
```

## Error Messages

| Error Type | Example Message |
|------------|-----------------|
| `ParameterTypeError` | `symbol must be a string, got int` |
| `DateFormatError` | `Invalid date format: 2024/01/15. Expected YYYY-MM-DD` |
| `FrequencyError` | `Invalid freq: 10min. Must be one of ('1min', '5min', '15min', '30min', '60min')` |
| `StockCodeError` | `Invalid stock code format: 00001. Expected 6-digit code` |
| `ReturnTypeError` | `Expected pd.DataFrame, got NoneType` |
| `ColumnError` | `Missing required columns: ['close']. Required: ['open', 'high', 'low', 'close', 'volume', 'amount']` |
| `EmptyDataError` | `DataFrame is empty` |

## Validation Flow

```
1. validate_stock_minute_params()
   ├── validate_symbol()
   │   └── Check: non-empty string, matches pattern
   ├── validate_date()
   │   └── Check: YYYY-MM-DD format, valid month/day
   └── validate_freq()
       └── Check: one of VALID_FREQUENCIES

2. validate_stock_minute_result()
   ├── validate_return_type()
   │   └── Check: isinstance(df, pd.DataFrame)
   ├── validate_columns()
   │   └── Check: all REQUIRED_COLUMNS present
   ├── validate_not_empty()
   │   └── Check: df not empty, no all-NaN columns
   └── validate_numeric_columns()
       └── Check: numeric dtypes for price/volume columns
```

## Notes

- Based on akshare stock_zh_a_sina.py validation patterns
- Stock code validation supports both pure codes (000001) and exchange-suffixed (000001.XSHE)
- Date validation allows any YYYY-MM-DD format; business day validation is not performed
- Empty DataFrame returns are considered valid (no data for that date)
- Numeric column validation uses pandas API type checking