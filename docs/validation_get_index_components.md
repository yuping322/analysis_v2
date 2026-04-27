# Validation Document: get_index_components

## Overview

`get_index_components` retrieves the list of constituent stock symbols for a specified index.

## Input Parameters

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `symbol` | str | Yes | Index symbol in format "000300.XSHG" or "399001.XSHE" |
| `date` | str or None | No | Date in YYYY-MM-DD format |

## Validation Rules

### Symbol Validation

- **Format**: Must match pattern `^\d{6}\.(XSHG|XSHE)$`
- **Examples**: `"000300.XSHG"`, `"399001.XSHE"`, `"000905.XSHG"`
- **Error Messages**:
  - `"Index symbol must be a string, got {type}"`
  - `"Index symbol cannot be empty"`
  - `"Invalid index symbol format: '{symbol}'. Expected format: '000300.XSHG' or '399001.XSHE' (6 digits + .XSHG/.XSHE)"`

### Date Validation

- **Format**: YYYY-MM-DD (e.g., "2024-01-01")
- **Allowed Values**: None or valid date string
- **Error Messages**:
  - `"Date must be a string or None, got {type}"`
  - `"Invalid date format: '{date}'. Expected format: YYYY-MM-DD (e.g., '2024-01-01')"`
  - `"Invalid date values: {date}"`

## Return Type Validation

- **Type**: `List[str]`
- **Content**: List of stock symbols in format "000001.XSHE" or "600000.XSHG"
- **Constraints**:
  - List must not be None
  - List must not be empty (unless `allow_empty=True`)
  - All elements must be non-empty strings
  - All elements must match stock symbol format

### Error Messages

- `"get_index_components returned None, expected List[str]"`
- `"get_index_components must return list, got {type}"`
- `"get_index_components returned empty list"`
- `"get_index_components returned list containing non-string at index {i}: {type}"`
- `"get_index_components returned list containing empty string at index {i}"`
- `"Invalid stock symbol in components at index {i}: '{symbol}'. Expected format: '000001.XSHE' or '600000.XSHG'"`

## Usage Example

```python
from validation_get_index_components import (
    validate_get_index_components,
    validate_get_index_components_inputs,
    validate_index_symbol,
    ValidationError
)

try:
    validate_get_index_components_inputs(
        symbol="000300.XSHG",
        date="2024-01-01"
    )
    print("Inputs are valid")
except ValidationError as e:
    print(f"Validation failed: {e}")

components = get_index_components("000300.XSHG")
validate_index_components_result(components, allow_empty=False)
print(f"Index has {len(components)} components")
```

## Common Index Symbols

| Symbol | Description |
|--------|-------------|
| `000300.XSHG` | CSI 300 Index |
| `000905.XSHG` | CSI 500 Index |
| `000001.XSHG` | Shanghai Composite Index |
| `399001.XSHE` | Shenzhen Component Index |
| `399006.XSHE` | ChiNext Index |

## Stock Symbol Format

- **Shanghai Stock Exchange**: 6 digits + `.XSHG` (e.g., `600000.XSHG`)
- **Shenzhen Stock Exchange**: 6 digits + `.XSHE` (e.g., `000001.XSHE`)

## Exception Hierarchy

```
ValidationError (Custom exception)
└── Raised for all validation failures with specific error messages
```
