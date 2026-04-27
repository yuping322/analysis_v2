# Validation Document: `get_industry_classification`

## Interface Signature

```python
def get_industry_classification(
    self,
    symbols: Optional[List[str]] = None,
    level: IndustryLevel = "sw_l1",
) -> pd.DataFrame:
```

## Type Definitions

```python
IndustryLevel = Literal["sw_l1", "sw_l2", "sw_l3"]
```

| Level | Description |
|-------|-------------|
| `sw_l1` | 申万一级行业 (Shenwan Level 1) |
| `sw_l2` | 申万二级行业 (Shenwan Level 2) |
| `sw_l3` | 申万三级行业 (Shenwan Level 3) |

## Parameter Validation

| Parameter | Type | Required | Default | Validation |
|-----------|------|----------|---------|------------|
| `symbols` | `Optional[List[str]]` | No | `None` | List of stock codes or `None` |
| `level` | `IndustryLevel` | No | `"sw_l1"` | Must be one of: `"sw_l1"`, `"sw_l2"`, `"sw_l3"` |

### Validation Rules

1. **symbols validation**:
   - `None` is valid (returns empty DataFrame with correct columns)
   - Must be `List[str]`
   - All elements must be non-empty strings
   - No NaN values allowed in list

2. **level enum validation**: Must be exactly one of `"sw_l1"`, `"sw_l2"`, `"sw_l3"`
   - Invalid value raises `ValueError`

## Return Type Validation

| Check | Expected | Error on Failure |
|-------|----------|------------------|
| Return type | `pd.DataFrame` | `TypeError` |
| Required columns | `symbol`, `industry`, `industry_code` | `ValueError` |
| Column types | `symbol` is string type | `TypeError` |
| No all-null rows | Each row has at least one non-null required field | `ValueError` |

## Required Columns

| Column | Type | Description |
|--------|------|-------------|
| `symbol` | `str` | Stock code |
| `industry` | `str` | Industry name (may be `None` if not classified) |
| `industry_code` | `str` | Industry code (may be `None` if unknown) |

## Behavior Specification

### symbols=None Behavior

When `symbols=None` is passed, the interface returns an **empty DataFrame** with the correct column structure:

```python
pd.DataFrame(columns=["symbol", "industry", "industry_code"])
```

This indicates "no symbols requested" rather than "no classification found".

### NaN/Empty Handling

| Scenario | Return Value | Notes |
|----------|--------------|-------|
| symbols=None | Empty DataFrame with correct columns | Column structure preserved |
| No classification found for symbol(s) | DataFrame with `None` for industry/industry_code | `symbol` column still populated |
| All symbols have no classification | DataFrame with all-null industry fields | `ValueError` raised (all-null rows rejected) |
| API error | Empty DataFrame | Error logged by implementation |

### Classification Not Found Response

When a specific stock has no industry classification:

```python
pd.DataFrame({
    "symbol": ["000999"],
    "industry": [None],
    "industry_code": [None],
})
```

## Success Response Example

```python
# symbols=["000001", "000002", "600000"], level="sw_l1"
       symbol industry industry_code
0    000001       银行        801780
1    000002  房地产开发        801710
2    600000       银行        801780
```

## Error Scenarios

| Error | Condition | Handling |
|-------|-----------|----------|
| `ValueError` | Invalid `level` value | Use valid level from enum |
| `TypeError` | `symbols` is not `List[str]` or `None` | Check parameter type |
| `ValueError` | `symbols` list contains empty/NaN values | Filter symbols before call |
| `TypeError` | Return type not `pd.DataFrame` | Implementation bug |
| `ValueError` | Missing required columns | Implementation bug |
| `ValueError` | All rows have null industry/industry_code | Data source issue or symbols not in classification system |

## Implementation Notes

- Based on akshare patterns: `stock_profile_cninfo` from 巨潮资讯
- When `symbols=None`, an empty DataFrame is returned (not all industries)
- For batch lookups, the implementation iterates with rate limiting (`time.sleep(0.1)`)
- Individual symbol lookup failures are logged but don't stop the batch
- Missing classification for a symbol results in `None` values, not row omission
