# Validation Document: get_ah_premium

## Overview

`get_ah_premium` retrieves A/H stock premium data, comparing A-share (Shanghai/Shenzhen) prices with corresponding H-share (Hong Kong) prices.

## Input Parameters

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `symbol` | str | Yes | A-share stock code (6 digits, e.g., "000001", "600000") |
| `start_date` | str or None | No | Start date in YYYY-MM-DD format |
| `end_date` | str or None | No | End date in YYYY-MM-DD format |

## Validation Rules

### Symbol Validation

- **Format**: 6-digit numeric string (`^\d{6}$`)
- **Examples**: `"000001"`, `"600000"`, `"601318"`, `"688001"`
- **A-share ranges**:
  - `000xxx-099xxx`: Shenzhen main board
  - `002xxx`: Shenzhen SME board
  - `300xxx`: Shenzhen ChiNext
  - `600xxx-605xxx`: Shanghai main board
  - `688xxx`: Shanghai STAR market
- **Error Messages**:
  - `"Symbol must be a string, got {type}"`
  - `"Symbol cannot be empty"`
  - `"Invalid symbol format: '{symbol}'. Expected 6-digit A-share stock code"`
  - `"Invalid A-share symbol range: '{symbol}'. A-share symbols with corresponding H-share typically include..."`

### Date Validation

- **Format**: YYYY-MM-DD (e.g., "2024-01-01")
- **Allowed Values**: None or valid date string
- **Error Messages**:
  - `"{param} must be a string or None, got {type}"`
  - `"Invalid {param} format: '{date}'. Expected YYYY-MM-DD"`
  - `"Invalid {param} values: {date}"`

### Date Range Validation

- **Rule**: `start_date` cannot be greater than `end_date`
- **Error Message**: `"start_date '{start}' cannot be greater than end_date '{end}'"`

## Return Type Validation

- **Type**: `pd.DataFrame`
- **Required Columns**: `a_price`, `h_price`, `exchange_rate`, `premium_rate`
- **Index**: `pd.DatetimeIndex`

### Column Specifications

| Column | Type | Description | Valid Range |
|--------|------|-------------|-------------|
| `a_price` | float | A-share price (CNY) | > 0 |
| `h_price` | float | H-share price (HKD) | > 0 |
| `exchange_rate` | float | CNY/HKD exchange rate | > 0 |
| `premium_rate` | float | A/H premium ratio | Can be negative |

### Value Range Rules

- `a_price`: Must be positive when not NaN
- `h_price`: Must be positive when not NaN
- `exchange_rate`: Must be positive (CNY to HKD conversion rate)
- `premium_rate`: Can be negative (A share cheaper than H) or positive (A share more expensive than H)

### Error Messages

- `"get_ah_premium returned None, expected DataFrame"`
- `"get_ah_premium must return pd.DataFrame, got {type}"`
- `"get_ah_premium returned empty DataFrame"`
- `"get_ah_premium returned DataFrame with missing columns: {missing}"`
- `"get_ah_premium DataFrame must have DatetimeIndex, got {type}"`
- `"get_ah_premium DataFrame index contains NaT values"`
- `"exchange_rate must be positive, found {n} non-positive values"`
- `"a_price must be positive, found {n} non-positive values"`
- `"h_price must be positive, found {n} non-positive values"`

## Usage Example

```python
from validation_get_ah_premium import (
    validate_get_ah_premium,
    validate_get_ah_premium_inputs,
    validate_symbol,
    validate_date_format,
    validate_ah_premium_result,
    ValidationError
)

# Validate inputs
try:
    validate_get_ah_premium_inputs(
        symbol="000001",
        start_date="2024-01-01",
        end_date="2024-12-31"
    )
    print("Inputs are valid")
except ValidationError as e:
    print(f"Validation failed: {e}")

# Full validation (inputs + result)
df = get_ah_premium("000001", "2024-01-01", "2024-12-31")
is_valid, error = validate_get_ah_premium(
    symbol="000001",
    start_date="2024-01-01",
    end_date="2024-12-31",
    result=df
)
if is_valid:
    print("Data is valid")
else:
    print(f"Validation failed: {error}")
```

## Common A/H Stock Pairs

| A-share | H-share | Company |
|---------|---------|---------|
| `000001` | `02318` | Ping An Insurance |
| `600000` | `600000` | Shanghai Pudong Development Bank |
| `601318` | `02318` | Ping An Insurance |
| `600028` | `00386` | Sinopec |
| `600030` | `06837` | CITIC Securities |
| `601088` | `01088` | China Shenhua Energy |
| `601398` | `01398` | Industrial and Commercial Bank of China |
| `601857` | `00857` | PetroChina |

## Notes

- Not all A-share stocks have corresponding H-shares
- Premium rate formula: `(H_price_adjusted - A_price) / A_price * 100%`
- When premium_rate is negative: A-share is cheaper than H-share
- When premium_rate is positive: A-share is more expensive than H-share
- Exchange rate fluctuations affect the premium calculation
