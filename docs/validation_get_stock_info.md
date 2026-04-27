# Validation Document: get_stock_info

## Interface Overview

| Property | Value |
|----------|-------|
| **Interface Name** | `get_stock_info` |
| **Purpose** | Retrieve stock basic information |
| **Return Type** | `Dict` (CRITICAL: NOT `pd.DataFrame`) |
| **Required Symbol** | Yes |

## Parameter Validation

### Parameters

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `symbol` | `str` | Yes | Stock symbol in format "600000.XSHG" or "000001.XSHE" |

### Symbol Format

```
Pattern: ^\d{6}\.(XSHG|XSHE)$
Examples:
  - "600000.XSHG" - Shanghai Stock Exchange
  - "000001.XSHE" - Shenzhen Stock Exchange
```

### Symbol Validation Rules

1. Must be a non-empty string
2. Must match pattern: 6 digits + "." + "XSHG" or "XSHE"
3. No spaces or special characters allowed

## Return Type Validation

### CRITICAL: Return Type is Dict, NOT DataFrame

```
INVALID:  pd.DataFrame
VALID:    Dict with specific keys
```

Common mistake: Returning a single-row DataFrame when a Dict is expected.
To convert: `df.iloc[0].to_dict()` or `df.to_dict('index')`

### Required Dict Keys

| Key | Type | Description |
|-----|------|-------------|
| `name` | `str` | Stock name (required, non-empty) |
| `industry` | `str` | Industry sector (required, non-empty) |
| `list_date` | `str` or `None` | Listing date in YYYY-MM-DD format |
| `delist_date` | `str` or `None` | Delisting date in YYYY-MM-DD format (None if still listed) |
| `special_name` | `str` or `None` | Special treatment name (ST, *ST, etc.) |

### Dict Validation Rules

1. **Must not be None** - Return `Dict` or raise error
2. **Must not be empty** - Dict must have at least the required keys
3. **Must have all required keys** - Missing keys will raise error
4. **`name` must be non-empty** - Cannot be None, empty string, or whitespace only
5. **`industry` must be non-empty** - Cannot be None, empty string, or whitespace only
6. **Date fields format** - If not None, must be YYYY-MM-DD format

## Error Examples

### ❌ Wrong Return Type

```python
# WRONG - returns DataFrame
def get_stock_info(symbol):
    df = pd.DataFrame({'name': ['Example'], 'industry': ['Tech']})
    return df  # ERROR: Should return Dict

# WRONG - returns Series
def get_stock_info(symbol):
    series = pd.Series({'name': 'Example', 'industry': 'Tech'})
    return series  # ERROR: Should return Dict
```

### ✅ Correct Return Type

```python
# CORRECT - returns Dict
def get_stock_info(symbol):
    return {
        'name': 'Example Corp',
        'industry': 'Technology',
        'list_date': '2010-01-01',
        'delist_date': None,
        'special_name': None
    }
```

## Usage Example

```python
from validation_get_stock_info import (
    validate_get_stock_info,
    validate_stock_symbol,
    validate_stock_info_result
)

# Validate symbol format
validate_stock_symbol("600000.XSHG")

# Validate result
result = get_stock_info("600000.XSHG")
validated_result = validate_stock_info_result(result)

# Complete validation
validated_result = validate_get_stock_info("600000.XSHG")
print(validated_result)
# Output: {'name': '...', 'industry': '...', 'list_date': '...', 'delist_date': None, 'special_name': None}
```

## Implementation Checklist

- [ ] Symbol parameter is required and must be valid format
- [ ] Return type is `Dict`, not `pd.DataFrame`
- [ ] Return value is not None
- [ ] Return value is not empty
- [ ] All required keys present: `name`, `industry`, `list_date`, `delist_date`, `special_name`
- [ ] `name` field is non-empty string
- [ ] `industry` field is non-empty string
- [ ] Date fields are either None or YYYY-MM-DD format
- [ ] `special_name` is None for normal stocks, or string like "ST", "*ST" for special treatment