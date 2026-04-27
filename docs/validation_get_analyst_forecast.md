# Validation Document: `get_analyst_forecast`

## Interface Overview

| Attribute | Value |
|-----------|-------|
| **Interface Name** | `get_analyst_forecast` |
| **Description** | Analyst forecast (分析师预测) - earnings estimates by analysts |
| **Data Source** | East Money (东方财富) - `stock_analyst_detail_em` |
| **Return Type** | `pd.DataFrame` with `DatetimeIndex` or custom index |

## Parameter Specification

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `symbol` | `str` | Yes | - | Stock code (e.g., "000001.XSHE" or "000001") |
| `start_date` | `str` or `None` | No | `None` | Start date in YYYY-MM-DD format |
| `end_date` | `str` or `None` | No | `None` | End date in YYYY-MM-DD format |

### Parameter Validation Rules

1. **Symbol**: Required, must be 6-digit stock code with optional suffix (.XSHG or .XSHE)
2. **Date Format**: Must be `YYYY-MM-DD` (e.g., "2024-01-15") or `None`
3. **Date Range**: `end_date` must not be before `start_date`

### Valid Examples

```python
# Basic usage
get_analyst_forecast("000001.XSHE")

# With date range
get_analyst_forecast("000001", start_date="2024-01-01", end_date="2024-12-31")

# Single end date
get_analyst_forecast("600519", end_date="2024-06-30")
```

## Return Value Specification

### DataFrame Structure

| Index | Type | Description |
|-------|------|-------------|
| `index` | varies | Typically DatetimeIndex or integer year |

### Required Columns

| Column | Type | Description | Validation |
|--------|------|-------------|------------|
| `year` | `int` | Forecast year | **Must be integer** |
| `num_analysts` | `int` | Number of analysts | **Must be >= 1** |
| `eps_mean` | `float` | Mean EPS estimate | **Must be > 0** |
| `eps_min` | `float` | Minimum EPS estimate | **Must be > 0** |
| `eps_max` | `float` | Maximum EPS estimate | **Must be > 0** |

### DataFrame Example

```python
      year  num_analysts  eps_mean  eps_min  eps_max
0    2024            15      2.50      2.20      2.80
1    2025            12      3.00      2.70      3.30
2    2026             8      3.50      3.20      3.80
```

## Validation Rules

### Input Validation

| Rule | Error Type | Description |
|------|------------|-------------|
| `symbol` type | `ParameterTypeError` | Must be str |
| `symbol` format | `SymbolError` | Must be 6-digit code with optional .XSHG/.XSHE |
| `symbol` empty | `SymbolError` | Cannot be empty |
| Date format | `DateFormatError` | Must match YYYY-MM-DD |
| Date range | `DateFormatError` | end_date >= start_date |

### Output Validation

| Rule | Error Type | Description |
|------|------------|-------------|
| Return type | `ReturnTypeError` | Must be `pd.DataFrame` |
| Required columns | `ColumnError` | Must contain all 5 required columns |
| Empty DataFrame | `EmptyDataError` | Pass (no forecasts available) |
| year type | `AnalystForecastValidationError` | Must be integer |
| num_analysts | `ValueRangeError` | Must be >= 1 |
| eps values | `ValueRangeError` | eps_mean, eps_min, eps_max must be > 0 |
| EPS order | `AnalystForecastValidationError` | eps_min <= eps_mean <= eps_max |

## Error Handling

```python
from docs.validation_get_analyst_forecast import (
    validate_analyst_forecast,
    AnalystForecastValidationError,
    SymbolError,
    DateFormatError,
    ValueRangeError,
)

try:
    validate_analyst_forecast(
        symbol="000001.XSHE",
        start_date="2024-01-01",
        end_date="2024-12-31",
        result=df
    )
except SymbolError as e:
    print(f"Invalid symbol: {e}")
except DateFormatError as e:
    print(f"Invalid date format: {e}")
except ValueRangeError as e:
    print(f"Value out of range: {e}")
except AnalystForecastValidationError as e:
    print(f"Validation error: {e}")
```

## Edge Cases

| Case | Handling |
|------|----------|
| Empty DataFrame | Pass validation (no forecasts available) |
| All NaN values | Pass validation (let downstream handle) |
| num_analysts = 0 | Raise `ValueRangeError` |
| eps <= 0 | Raise `ValueRangeError` |
| eps_min > eps_mean | Raise `AnalystForecastValidationError` |
| eps_mean > eps_max | Raise `AnalystForecastValidationError` |
| year as float (2024.0) | Pass (converted to int during validation) |
| Invalid symbol | Raise `SymbolError` |

## Implementation Notes

- **Symbol is required** - forecast is per-stock
- EPS values should be positive (earnings per share cannot be negative in normal cases)
- The relationship `eps_min <= eps_mean <= eps_max` must hold
- `num_analysts` represents how many analysts contributed to the forecast
- Year should be stored as integer, but float representation (2024.0) is accepted