# Validation Specification: `get_index_valuation`

## Overview

`get_index_valuation` retrieves index-level valuation data including PE (市盈率) and PB (市净率) metrics.

## Interface Signature

```python
def get_index_valuation(
    self,
    index_symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame
```

## Parameter Validation

### `index_symbol` (Required)

| Rule | Description |
|------|-------------|
| Type | Must be `str`, cannot be `None` |
| Format | 6-digit index code, optionally with exchange suffix |
| Valid formats | `"000300"`, `"000300.XSHG"`, `"399006.SZ"` |
| Exchange codes | `XSHG` ( Shanghai ), `SZ` ( Shenzhen ), `SH` |

**Supported Index Symbols:**

| Code | Name |
|------|------|
| `000300` | 沪深300 |
| `000016` | 上证50 |
| `000905` | 中证500 |
| `000852` | 中证1000 |
| `399006` | 创业板指 |
| `000001` | 上证指数 |
| `399001` | 深证成指 |
| `399005` | 中小板指 |
| `000688` | 科创50 |

**Error Handling:**
- `None` → raise `ValidationError` with "index_symbol cannot be None"
- Empty string or whitespace → raise `ValidationError` with "index_symbol cannot be empty"
- Invalid format → raise `ValidationError` with descriptive message

### `start_date` (Optional)

| Rule | Description |
|------|-------------|
| Type | `str` or `None` |
| Format | `YYYY-MM-DD` (ISO 8601) |
| Constraint | Must be valid calendar date |

**Error Handling:**
- Invalid format → raise `ValidationError` with "start_date must be in YYYY-MM-DD format"
- Invalid date → raise `ValidationError` with "start_date contains invalid date"

### `end_date` (Optional)

| Rule | Description |
|------|-------------|
| Type | `str` or `None` |
| Format | `YYYY-MM-DD` (ISO 8601) |
| Constraint | Must be valid calendar date |
| Cross-validation | `start_date` ≤ `end_date` when both provided |

**Error Handling:**
- Invalid format → raise `ValidationError` with "end_date must be in YYYY-MM-DD format"
- Invalid date → raise `ValidationError` with "end_date contains invalid date"
- `start_date > end_date` → raise `ValidationError` with "start_date must be <= end_date"

## Return Type

```python
pd.DataFrame
```

| Property | Value |
|----------|-------|
| Index | `DatetimeIndex` (date-based, ascending order) |
| Columns | `pe`, `pb` (minimum required) |

### Required Columns

| Column | Type | Description | Valid Range |
|--------|------|-------------|-------------|
| `pe` | `float64` | 指数市盈率 (Index Price-to-Earnings Ratio) | Positive numbers, `-1` or `-999` indicates missing data |
| `pb` | `float64` | 指数市净率 (Index Price-to-Book Ratio) | Positive numbers, `-1` or `-999` indicates missing data |

### Value Range Constraints

| Column | Expected Range | Out-of-Range Indicator |
|--------|----------------|------------------------|
| `pe` | > 0 (or -1/-999 for missing) | Negative values (except -1, -999) indicate data error |
| `pb` | > 0 (or -1/-999 for missing) | Negative values (except -1, -999) indicate data error |

### NaN/Empty Data Handling

| Scenario | Behavior |
|----------|----------|
| Index not supported | Return empty DataFrame (not exception) |
| Data not available for date range | Return empty DataFrame for that range |
| Partial missing values | Include row with NaN for missing columns |
| PE/PB missing | Row may have one value but not the other |

## Data Quality Checks

1. **Index Validation**: Must be `DatetimeIndex`, sorted ascending
2. **Duplicate Detection**: Warn if index contains duplicate dates
3. **Range Validation**: PE and PB should be positive (or -1/-999)
4. **Infinity Check**: No `inf` or `-inf` values allowed
5. **High Missing Rate Warning**: Warn if >50% of values are NaN

## Error Handling Strategy

| Condition | Response |
|-----------|----------|
| Invalid index_symbol | Raise `ValidationError` with descriptive message |
| Invalid date format | Raise `ValidationError` with specific field error |
| Date range invalid | Raise `ValidationError` with "start_date must be <= end_date" |
| PE API fails, PB succeeds | Merge available data, warn about missing PE |
| Both PE and PB APIs fail | Return empty DataFrame |
| API error | Log error, return empty DataFrame |

## Example Usage

```python
# Basic usage - get CSI 300 valuation
result = data_source.get_index_valuation("000300")

# With date range
result = data_source.get_index_valuation(
    index_symbol="000300.XSHG",
    start_date="2024-01-01",
    end_date="2024-12-31"
)

# Get ChiNext index valuation
result = data_source.get_index_valuation("399006")

# Validation
from validation_get_index_valuation import (
    validate_get_index_valuation_params,
    validate_get_index_valuation_result
)

# Validate parameters
param_result = validate_get_index_valuation_params("000300", "2024-01-01", "2024-12-31")
if not param_result.passed:
    print(f"Invalid parameters: {param_result.errors}")

# Validate result
df = data_source.get_index_valuation("000300")
result = validate_get_index_valuation_result(df)
if not result.passed:
    print(f"Data validation failed: {result.errors}")
else:
    print("Validation passed")
    if result.warnings:
        print(f"Warnings: {result.warnings}")
```

## Difference from `get_valuation`

| Aspect | `get_valuation` (Stock) | `get_index_valuation` (Index) |
|--------|------------------------|-------------------------------|
| Target | Individual stocks | Market indices |
| Columns | `pe_ratio`, `pb_ratio`, `ps_ratio`, `pcf_ratio`, `market_cap`, `circulating_market_cap` | `pe`, `pb` only |
| Data source | `stock_value_em` | `stock_index_pe_lg` + `stock_index_pb_lg` |
| Missing indicators | -1, -999 | -1, -999 |
| Symbol format | Stock codes (000001, 600000) | Index codes (000300, 399006) |

## AKShare Implementation Notes

The akshare adapter uses two separate API calls merged together:

1. **`ak.stock_index_pe_lg`** → Returns `滚动市盈率` → `pe` column
2. **`ak.stock_index_pb_lg`** → Returns `市净率` → `pb` column

The two DataFrames are merged on `日期` (date) with outer join to preserve all data from both sources.

Common index name mapping:
- `"沪深300"` for `"000300"`
- `"上证50"` for `"000016"`
- `"中证500"` for `"000905"`
- `"创业板指"` for `"399006"`