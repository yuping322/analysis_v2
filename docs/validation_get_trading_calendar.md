# Validation Document: get_trading_calendar

## Interface Overview

| Property | Value |
|----------|-------|
| **Interface Name** | `get_trading_calendar` |
| **Purpose** | Retrieve trading calendar (holidays, trading days) |
| **Return Type** | `pd.DatetimeIndex` (CRITICAL: NOT `pd.DataFrame`) |

## Parameter Validation

### Parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `start_date` | `str` or `None` | No | `None` | Start date in YYYY-MM-DD format |
| `end_date` | `str` or `None` | No | `None` | End date in YYYY-MM-DD format |
| `exchange` | `str` or `None` | No | `None` | Exchange code |

### Date Format Validation

- Format must be `YYYY-MM-DD` (e.g., "2024-01-01")
- If `None`, any date filter is skipped
- `start_date` cannot be greater than `end_date`

### Exchange Codes

| Code | Exchange |
|------|----------|
| `SSE` / `XSHG` | Shanghai Stock Exchange |
| `SZSE` / `XSHE` | Shenzhen Stock Exchange |
| `CFFEX` | China Financial Futures Exchange |
| `SHFE` | Shanghai Futures Exchange |
| `DCE` | Dalian Commodity Exchange |
| `CZCE` | Zhengzhou Commodity Exchange |

## Return Type Validation

### CRITICAL: Return Type is DatetimeIndex, NOT DataFrame

```
INVALID:  pd.DataFrame
VALID:    pd.DatetimeIndex
```

Common mistake: Returning a DataFrame when a DatetimeIndex is expected.
To convert: `df.index` or `df['date']`

### DatetimeIndex Validation Rules

1. **Must not be None** - Return `pd.DatetimeIndex` or raise error
2. **Must not be empty** - Length must be > 0
3. **Must not contain NaT** - No null/NaT values allowed
4. **Must be sorted** - Must be monotonic increasing (ascending order)
5. **Must be DatetimeIndex** - Not DataFrame, not Series, not list

## Error Examples

### ❌ Wrong Return Type

```python
# WRONG - returns DataFrame
def get_trading_calendar():
    df = pd.DataFrame({'date': pd.date_range('2024-01-01', '2024-12-31')})
    return df  # ERROR: Should return DatetimeIndex

# WRONG - returns Series
def get_trading_calendar():
    series = pd.Series(pd.date_range('2024-01-01', '2024-12-31'))
    return series  # ERROR: Should return DatetimeIndex
```

### ✅ Correct Return Type

```python
# CORRECT - returns DatetimeIndex
def get_trading_calendar():
    dates = pd.date_range('2024-01-01', '2024-12-31', freq='B')
    return pd.DatetimeIndex(dates)  # OK
```

## Usage Example

```python
from validation_get_trading_calendar import (
    validate_get_trading_calendar,
    validate_trading_calendar_inputs,
    validate_trading_calendar_result
)

# Validate inputs only
validate_trading_calendar_inputs(start_date="2024-01-01", end_date="2024-12-31")

# Validate result
result = get_trading_calendar()
validated_result = validate_trading_calendar_result(result)

# Complete validation
validated_result = validate_get_trading_calendar(
    start_date="2024-01-01",
    end_date="2024-12-31"
)
```

## Implementation Checklist

- [ ] Return type is `pd.DatetimeIndex`, not `pd.DataFrame`
- [ ] Return value is not None
- [ ] Return value is not empty
- [ ] No NaT values in DatetimeIndex
- [ ] DatetimeIndex is sorted ascending
- [ ] Date parameters are in YYYY-MM-DD format or None
- [ ] start_date <= end_date when both provided