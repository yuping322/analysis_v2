# get_call_auction Validation Documentation

## Interface Overview

```python
def get_call_auction(
    symbol: str,
    date: str,
) -> pd.DataFrame
```

Retrieves single stock call auction (集合竞价) data.

## Parameters

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `symbol` | `str` | Yes | Stock code (e.g., "000001.XSHE" or "000001") |
| `date` | `str` | Yes | Trading date in YYYY-MM-DD format |

## Returns

`pd.DataFrame` with the following structure:

| Column | Type | Description |
|--------|------|-------------|
| `price` | `float64` | Call auction price |
| `volume` | `float64` | Call auction volume (shares) |
| `amount` | `float64` | Call auction amount (CNY) |
| `bid_volume` | `float64` | Buy side volume |
| `ask_volume` | `float64` | Sell side volume |

**Index**: `DatetimeIndex` representing the timestamp of the call auction.

## Validation Rules

### 1. Parameter Type Checking

- `symbol` must be a non-empty string
- `date` must be a non-empty string

### 2. Date Format Validation

- Must match pattern: `YYYY-MM-DD`
- Year: 4 digits
- Month: 01-12
- Day: 01-31

### 3. Stock Code Format Validation

- 6-digit numeric code
- Optional exchange suffix: `.XSHG` (Shanghai) or `.XSHE` (Shenzhen)
- Examples: `000001`, `600000.XSHG`, `000001.XSHE`

### 4. Return Type Checking

- Return must be `pd.DataFrame`
- Non-DataFrame types raise `ReturnTypeError`

### 5. Required Columns Checking

| Column | Required | Type |
|--------|----------|------|
| `price` | Yes | float64 |
| `volume` | Yes | float64 |
| `amount` | Yes | float64 |
| `bid_volume` | Yes | float64 |
| `ask_volume` | Yes | float64 |

### 6. NaN/Empty Handling

- DataFrame must not be empty
- Required columns must not contain only NaN values
- All numeric columns must contain valid numeric types

## Exception Classes

| Exception | Raised When |
|-----------|-------------|
| `ParameterTypeError` | Parameter is not of expected type |
| `DateFormatError` | Date format is invalid |
| `StockCodeError` | Stock code format is invalid |
| `ReturnTypeError` | Return value is not a DataFrame |
| `ColumnError` | Required columns are missing |
| `EmptyDataError` | DataFrame is empty or all NaN |

## Usage Example

```python
from docs.validation_get_call_auction import (
    validate_call_auction,
    validate_call_auction_params,
    validate_call_auction_result,
)

# Validate parameters only
validate_call_auction_params("000001.XSHE", "2024-01-15")

# Validate result only
df = ds.get_call_auction("000001.XSHE", "2024-01-15")
validate_call_auction_result(df)

# Full validation
df = ds.get_call_auction("000001.XSHE", "2024-01-15")
validate_call_auction("000001.XSHE", "2024-01-15", df)
```

## Error Messages

| Error Type | Example Message |
|------------|-----------------|
| `ParameterTypeError` | `symbol must be a string, got int` |
| `DateFormatError` | `Invalid date format: 2024/01/15. Expected YYYY-MM-DD` |
| `StockCodeError` | `Invalid stock code format: 00001. Expected 6-digit code` |
| `ReturnTypeError` | `Expected pd.DataFrame, got NoneType` |
| `ColumnError` | `Missing required columns: ['ask_volume']. Required: ['price', 'volume', 'amount', 'bid_volume', 'ask_volume']` |
| `EmptyDataError` | `DataFrame is empty` |

## Validation Flow

```
1. validate_call_auction_params()
   ├── validate_symbol()
   │   └── Check: non-empty string, matches pattern
   └── validate_date()
       └── Check: YYYY-MM-DD format, valid month/day

2. validate_call_auction_result()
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

- Based on akshare validation patterns
- Stock code validation supports both pure codes (000001) and exchange-suffixed (000001.XSHE)
- Date validation allows any YYYY-MM-DD format; business day validation is not performed
- Empty DataFrame returns are considered valid (no data for that date)
- Numeric column validation uses pandas API type checking
- Call auction data is typically used for pre-market analysis and opening strategy