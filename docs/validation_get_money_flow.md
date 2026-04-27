# Validation Document: get_money_flow

## Interface Description

Retrieves money flow data showing capital flow patterns across different investor categories (super, large, medium, small).

## Parameter Validation

### Symbol Parameter

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `symbol` | `str` | **Yes** | - | Stock symbol code |

**Validation Rules:**
- Cannot be `None`
- Must be a non-empty string
- Cannot be whitespace only

### Date Range Parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `start_date` | `str` or `None` | No | `None` | Start date in YYYY-MM-DD format |
| `end_date` | `str` or `None` | No | `None` | End date in YYYY-MM-DD format |

**Validation Rules:**
- Date format must be `YYYY-MM-DD`
- Date range is optional (can both be `None`)
- `start_date` cannot be after `end_date`
- Invalid date format raises `ValueError`

## Return Type Validation

**Expected Type:** `pd.DataFrame`

**Empty DataFrame Handling:**
- Returns empty DataFrame (not an exception) when no data matches
- Empty DataFrame is considered valid

## Required Columns

| Column | Type | Description |
|--------|------|-------------|
| `net_inflow` | `float` | Total net inflow amount |
| `net_inflow_small` | `float` | Small investor net inflow |
| `net_inflow_medium` | `float` | Medium investor net inflow |
| `net_inflow_large` | `float` | Large investor net inflow |
| `net_inflow_super` | `float` | Super investor (institutional) net inflow |

## Data Quality Rules

1. **Numeric Type:** All flow columns must be numeric dtype
2. **NaN Handling:** NaN values are allowed (indicate no data for that category)
3. **Sign Convention:**
   - Positive values indicate net inflow (buying pressure)
   - Negative values indicate net outflow (selling pressure)

## Error Handling

| Scenario | Behavior |
|----------|----------|
| Symbol is None or empty | Raise exception with descriptive message |
| Invalid date format | Raise `ValueError` with descriptive message |
| start_date > end_date | Raise `ValueError` |
| Missing required columns | Raise exception with column names |
| Invalid numeric types | Raise exception with column name |
| No data available | Return empty DataFrame |

## Example Usage

```python
from akshare import get_money_flow
from validation_get_money_flow import validate_interface

# Fetch data with required symbol
result = get_money_flow(symbol="000001")

# Validate
is_valid, error = validate_interface(symbol="000001", result=result)

if is_valid:
    print("Data is valid")
else:
    print(f"Validation failed: {error}")

# Fetch with date range
result = get_money_flow(symbol="000001", start_date="2024-01-01", end_date="2024-06-30")
is_valid, error = validate_interface(
    symbol="000001",
    start_date="2024-01-01",
    end_date="2024-06-30",
    result=result
)
```

## Notes

- Symbol is **required** for this interface
- Date range is optional
- Money flow values are typically in currency units (e.g., CNY)
- Super + Large + Medium + Small = Total (net_inflow)
- This data is useful for understanding institutional vs retail trading patterns
