# Validation Document: get_market_spot

## Interface Description

Retrieves market snapshot data containing real-time or historical market information for multiple securities.

## Parameter Validation

### Date Parameter

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `date` | `str` or `None` | No | `None` | Date in YYYY-MM-DD format |

**Validation Rules:**
- Date format must be `YYYY-MM-DD`
- If `None`, returns the latest available data
- Invalid date format raises `ValueError`

## Return Type Validation

**Expected Type:** `pd.DataFrame`

**Empty DataFrame Handling:**
- Returns empty DataFrame (not an exception) when no data is available
- Empty DataFrame is considered valid

## Required Columns

| Column | Type | Description | Valid Range |
|--------|------|-------------|-------------|
| `name` | `str` | Security name | Non-empty |
| `close` | `float` | Closing price | >= 0 |
| `change_pct` | `float` | Price change percentage | Any numeric |
| `volume` | `float` | Trading volume | >= 0 |
| `amount` | `float` | Trading amount | >= 0 |
| `market_cap` | `float` | Market capitalization | >= 0 |
| `pe_ratio` | `float` | Price-to-earnings ratio | Numeric (can be negative) |
| `pb_ratio` | `float` | Price-to-book ratio | Numeric (can be negative) |
| `turnover_rate` | `float` | Turnover rate | 0 - 100 (%) |

## Data Quality Rules

1. **Name Column:** Must be non-empty string
2. **Numeric Columns:** All numeric columns must be numeric dtype
3. **Range Check (turnover_rate):** Must be between 0 and 100 (inclusive)
4. **NaN Handling:** NaN values in change_pct are not allowed

## Error Handling

| Scenario | Behavior |
|----------|----------|
| Invalid date format | Raise `ValueError` with descriptive message |
| Missing required columns | Raise exception with column names |
| Invalid numeric types | Raise exception with column name |
| No data available | Return empty DataFrame |

## Example Usage

```python
from akshare import get_market_spot
from validation_get_market_spot import validate_interface

# Fetch latest data
result = get_market_spot(date=None)

# Validate
is_valid, error = validate_interface(date=None, result=result)

if is_valid:
    print("Data is valid")
else:
    print(f"Validation failed: {error}")

# Fetch specific date
result = get_market_spot(date="2024-06-30")
is_valid, error = validate_interface(date="2024-06-30", result=result)
```

## Notes

- `date=None` retrieves the latest available market snapshot
- This interface does not require a symbol parameter
- All numeric values (except change_pct) can have NaN values for certain securities
- pe_ratio and pb_ratio can be negative for unprofitable companies
