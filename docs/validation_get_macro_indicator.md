# get_macro_indicator Validation Documentation

## Overview

`get_macro_indicator` retrieves various macro-economic indicators for China, including interest rates (SHIBOR), inflation metrics (CPI, PPI), manufacturing indices (PMI), and other economic indicators.

## Interface Signature

```python
def get_macro_indicator(
    indicator_type: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> pd.DataFrame
```

## Parameter Validation

### indicator_type (Required)

- **Type**: `str`
- **Valid Values**:

| indicator_type | Description |
|----------------|-------------|
| `"shibor"` | Shanghai Interbank Offered Rate |
| `"shibor_lpr"` | Loan Prime Rate (LPR) |
| `"cpi"` | Consumer Price Index |
| `"ppi"` | Producer Price Index |
| `"pmi"` | Purchasing Managers' Index |
| `"gdp"` | Gross Domestic Product |
| `"consumer_sentiment"` | Consumer Confidence/Sentiment |
| `"industrial_added_value"` | Industrial Added Value |
| `"fixed_asset_investment"` | Fixed Asset Investment |
| `"retail_sales"` | Retail Sales |
| `"trade_balance"` | Trade Balance |
| `"foreign_reserve"` | Foreign Exchange Reserves |
| `"m2"` | M2 Money Supply |
| `"存款准备金率"` | Reserve Requirement Ratio |
| `"逆回购"` | Reverse Repo |

### start_date (Optional)

- **Type**: `str` or `None`
- **Format**: `"YYYY-MM-DD"` (e.g., `"2024-01-01"`)
- **Constraints**: If provided, must be valid date with month 1-12, day 1-31

### end_date (Optional)

- **Type**: `str` or `None`
- **Format**: `"YYYY-MM-DD"` (e.g., `"2024-12-31"`)
- **Constraints**: If provided, must be valid date; cannot be before start_date

## Return Value

### Type

`pd.DataFrame`

### Dynamic Columns by indicator_type

| indicator_type | Expected Columns |
|----------------|-------------------|
| `shibor` | `date`, `tenor`, `shibor` |
| `shibor_lpr` | `date`, `loan_type`, `rate` |
| `cpi` | `date`, `cpi_yoy`, `cpi_chain` |
| `ppi` | `date`, `ppi_yoy`, `ppi_chain` |
| `pmi` | `date`, `pmi_manufacturing`, `pmi_services` |
| `gdp` | `date`, `gdp_yoy`, `gdp_quarterly` |
| others | Dynamic (no strict column validation) |

### Index

- May be a `DatetimeIndex` OR
- May have a `date` column

### Empty Result Handling

- If no data is available for the given indicator type and date range, the function may return an empty DataFrame
- Empty DataFrames are considered valid but may indicate:
  - Invalid indicator_type
  - No data in the specified date range

## Value Range Validation

```
General rules:
- date column: valid date strings
- Numeric columns should not be all NaN
- Some indicators (like SHIBOR tenors) may have null values for specific tenures
```

## Error Scenarios

| Error Condition | Error Message |
|-----------------|---------------|
| indicator_type is empty | `"indicator_type cannot be empty"` |
| indicator_type not a string | `"indicator_type must be a string, got ..."` |
| indicator_type unknown | `"Invalid indicator_type: '...'. Valid types: [...]"` |
| start_date wrong format | `"Invalid start_date format: '...' Expected format: YYYY-MM-DD"` |
| end_date wrong format | `"Invalid end_date format: '...' Expected format: YYYY-MM-DD"` |
| start_date > end_date | `"start_date '2024-12-31' cannot be greater than end_date '2024-01-01'"` |
| Returned None | `"get_macro_indicator returned None, expected DataFrame"` |
| Wrong return type | `"get_macro_indicator must return pd.DataFrame, got ..."` |
| Empty DataFrame | `"get_macro_indicator returned empty DataFrame"` |
| Missing columns | `"get_macro_indicator(shibor) returned DataFrame with missing columns: [...]"` |
| All NaN in columns | `"get_macro_indicator returned DataFrame with all NaN values in columns: [...]"` |
| Invalid date column | `"get_macro_indicator returned DataFrame with invalid date column: ..."` |

## Usage Examples

```python
import pandas as pd
from validation_get_macro_indicator import (
    validate_get_macro_indicator,
    validate_macro_indicator_result,
    ValidationError
)

# Valid call
try:
    validate_get_macro_indicator(
        indicator_type="shibor",
        start_date="2024-01-01",
        end_date="2024-12-31"
    )
    print("Input validation passed")
except ValidationError as e:
    print(f"Validation failed: {e}")

# Validate result
df = get_macro_indicator("shibor", "2024-01-01", "2024-12-31")
try:
    validate_macro_indicator_result(df, "shibor")
    print("Result validation passed")
except ValidationError as e:
    print(f"Result validation failed: {e}")

# CPI example
df_cpi = get_macro_indicator("cpi", "2024-01-01", "2024-06-30")
try:
    validate_macro_indicator_result(df_cpi, "cpi")
    print("CPI result validation passed")
except ValidationError as e:
    print(f"CPI result validation failed: {e}")

# PMI example
df_pmi = get_macro_indicator("pmi")
try:
    validate_macro_indicator_result(df_pmi, "pmi")
    print("PMI result validation passed")
except ValidationError as e:
    print(f"PMI result validation failed: {e}")
```

## akshare Integration Notes

This validation is based on various akshare macro-economic data functions:
- `money_supply_em` - M2 money supply
- `cpi_em` - Consumer Price Index
- `ppi_em` - Producer Price Index
- `pmi_em` - Purchasing Managers' Index
- `shibor_em` - SHIBOR rates
- `lpr_em` - Loan Prime Rate
- And other macro indicators

Each indicator type has different column structures, so column validation is dynamic based on the indicator_type parameter.
