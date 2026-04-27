# Validation Document: get_margin_trading

## Interface Overview

| Property | Value |
|----------|-------|
| **Interface Name** | `get_margin_trading` |
| **Purpose** | Retrieve margin trading data (融资融券) |
| **Return Type** | `pd.DataFrame` |
| **Required Symbol** | Yes |
| **Optional Date Range** | Yes (start_date, end_date) |

## Parameter Validation
asdfasdf
### Parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `symbol` | `str` | Yes | - | Stock symbol in format "600000.XSHG" or "000001.XSHE" |
| `start_date` | `str` or `None` | No | `None` | Start date in YYYY-MM-DD format |
| `end_date` | `str` or `None` | No | `None` | End date in YYYY-MM-DD format |

### Symbol Format

```
Pattern: ^\d{6}\.(XSHG|XSHE)$
Examples:
  - "600000.XSHG" - Shanghai Stock Exchange
  - "000001.XSHE" - Shenzhen Stock Exchange
```

### Date Format

- Format must be `YYYY-MM-DD` (e.g., "2024-01-01")
- If `None`, date filter is not applied
- `start_date` cannot be greater than `end_date`

## Return Type Validation

### Return Type: pd.DataFrame

```
Return type: pd.DataFrame
Index: Typically DatetimeIndex (date as index)
Columns: 5 required columns
```

### Required DataFrame Columns

| Column | Type | Description |
|--------|------|-------------|
| `margin_balance` | `float` | Margin balance (融资余额) - total margin debt |
| `margin_buy` | `float` | Margin buy (融资买入) - margin trading buys |
| `margin_repay` | `float` | Margin repay (融资偿还) - margin trading repayments |
| `short_balance` | `float` | Short balance (融券余额) - short selling balance |
| `short_sell` | `float` | Short sell (融券卖出) - short selling volume |

## Value Range Validation

### CRITICAL: All margin values must be >= 0 (non-negative)

```
margin_balance >= 0
margin_buy >= 0
margin_repay >= 0
short_balance >= 0
short_sell >= 0
```

Negative values indicate data errors and should be rejected.

## DataFrame Validation Rules

1. **Must not be None** - Return `pd.DataFrame` or raise error
2. **Must not be empty** - DataFrame must have at least one row
3. **Must have all required columns** - Missing columns will raise error
4. **No all-NaN columns** - Each column must have at least some non-NaN values
5. **No negative values** - All margin trading columns must be >= 0

## Error Examples

### ❌ Negative Values

```python
# WRONG - negative value in margin_buy
df = pd.DataFrame({
    'margin_balance': [1000000, 1100000],
    'margin_buy': [-50000, 60000],  # ERROR: Negative not allowed
    'margin_repay': [40000, 50000],
    'short_balance': [100000, 110000],
    'short_sell': [10000, 11000]
})
```

### ✅ Correct Data Structure

```python
# CORRECT
df = pd.DataFrame({
    'margin_balance': [1000000.0, 1100000.0],
    'margin_buy': [50000.0, 60000.0],
    'margin_repay': [40000.0, 50000.0],
    'short_balance': [100000.0, 110000.0],
    'short_sell': [10000.0, 11000.0]
}, index=pd.to_datetime(['2024-01-01', '2024-01-02']))
```

## Usage Example

```python
from validation_get_margin_trading import (
    validate_get_margin_trading,
    validate_margin_trading_inputs,
    validate_margin_trading_result,
    REQUIRED_COLUMNS
)

# Validate inputs only
validate_margin_trading_inputs(
    symbol="600000.XSHG",
    start_date="2024-01-01",
    end_date="2024-12-31"
)

# Validate result
result = get_margin_trading("600000.XSHG", "2024-01-01", "2024-12-31")
validated_result = validate_margin_trading_result(result)

# Complete validation
validated_result = validate_get_margin_trading(
    symbol="600000.XSHG",
    start_date="2024-01-01",
    end_date="2024-12-31"
)
```

## Implementation Checklist

- [ ] `symbol` parameter is required and must be valid format
- [ ] `start_date` and `end_date` are optional, must be YYYY-MM-DD or None if provided
- [ ] `start_date <= end_date` when both provided
- [ ] Return type is `pd.DataFrame`
- [ ] Return value is not None
- [ ] Return value is not empty
- [ ] All required columns present: `margin_balance`, `margin_buy`, `margin_repay`, `short_balance`, `short_sell`
- [ ] No all-NaN columns
- [ ] All margin values are >= 0 (non-negative)
- [ ] Handle NaN values appropriately (partial NaN is OK, all-NaN column is not)