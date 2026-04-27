# Validation Document: get_bond_yield

## Interface Description

Retrieves government bond yield curve data, including yields for different maturities (1y, 5y, 10y, 30y).

## Parameter Validation

### Date Range Parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `start_date` | `str` or `None` | No | `None` | Start date in YYYY-MM-DD format |
| `end_date` | `str` or `None` | No | `None` | End date in YYYY-MM-DD format |

**Validation Rules:**
- Date format must be `YYYY-MM-DD`
- If both are `None`, returns all available data
- `start_date` cannot be after `end_date`
- Invalid date format raises `ValueError`

## Return Type Validation

**Expected Type:** `pd.DataFrame`

**Empty DataFrame Handling:**
- Returns empty DataFrame (not an exception) when no data matches the query criteria
- Empty DataFrame is considered valid

## Required Columns

| Column | Type | Description | Valid Range |
|--------|------|-------------|-------------|
| `yield_1y` | `float` | 1-year bond yield | 0 - 100 (%) |
| `yield_5y` | `float` | 5-year bond yield | 0 - 100 (%) |
| `yield_10y` | `float` | 10-year bond yield | 0 - 100 (%) |
| `yield_30y` | `float` | 30-year bond yield | 0 - 100 (%) |

## Data Quality Rules

1. **Numeric Type:** All yield columns must be numeric dtype
2. **Range Check:** Values must be between 0 and 100 (inclusive)
3. **NaN Handling:** NaN values are allowed but invalid values outside range are not

## Error Handling

| Scenario | Behavior |
|----------|----------|
| Invalid date format | Raise `ValueError` with descriptive message |
| start_date > end_date | Raise `ValueError` |
| Missing required columns | Raise exception with column names |
| Values outside [0, 100] | Raise exception with details |
| No data available | Return empty DataFrame |

## Example Usage

```python
from akshare import get_bond_yield
from validation_get_bond_yield import validate_interface

# Fetch data
result = get_bond_yield(start_date="2024-01-01", end_date="2024-12-31")

# Validate
is_valid, error = validate_interface(
    start_date="2024-01-01",
    end_date="2024-12-31",
    result=result
)

if is_valid:
    print("Data is valid")
else:
    print(f"Validation failed: {error}")
```

## Notes

- No symbol parameter required for this interface
- Date can be None to get all available data
- Bond yields are typically expressed as percentages (e.g., 3.5 means 3.5%)
