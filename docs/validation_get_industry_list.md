# Validation Document: `get_industry_list`

## Interface Signature

```python
def get_industry_list(
    self,
    level: IndustryLevel = "sw_l1",
) -> List[str]:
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
| `level` | `IndustryLevel` | No | `"sw_l1"` | Must be one of: `"sw_l1"`, `"sw_l2"`, `"sw_l3"` |

### Validation Rules

1. **level enum validation**: Must be exactly one of `"sw_l1"`, `"sw_l2"`, `"sw_l3"`
   - Invalid value raises `ValueError`

## Return Type Validation

| Check | Expected | Error on Failure |
|-------|----------|------------------|
| Return type | `List[str]` | `TypeError` |
| Element type | `str` | `TypeError` |
| No NaN values | All elements non-NaN | `ValueError` |

## Behavior Specification

### symbols=None Behavior

When `symbols=None` is passed (or the parameter is omitted), the interface returns **all industries** at the specified level. This is the default and only meaningful behavior for `get_industry_list`.

### Empty Response Handling

| Scenario | Return Value | Notes |
|----------|--------------|-------|
| Normal operation | `List[str]` with industry names | Non-empty, no NaN |
| No industries found | `[]` (empty list) | Should be rare; may indicate API issue |
| API error | `[]` (empty list) | Error logged by implementation |

### NaN/Empty Handling

- Empty list `[]` is a valid response when no industries exist at the given level
- List containing `NaN` values should raise `ValueError`
- Each element must be a non-null string

## Success Response Example

```python
# level="sw_l1"
[
    "农林牧渔",
    "采掘", 
    "化工",
    "钢铁",
    "有色金属",
    "电子",
    "汽车",
    "房地产"
]
```

## Error Scenarios

| Error | Condition | Handling |
|-------|-----------|----------|
| `ValueError` | Invalid `level` value | Use valid level from enum |
| `TypeError` | Return type not `List` | Implementation bug |
| `TypeError` | List element not `str` | Implementation bug |
| `ValueError` | List contains NaN | Implementation bug |

## Implementation Notes

- Based on akshare patterns: `stock_board_industry_name_ths`
- Level parameter is an enum (Literal type), not a free-form string
- The implementation should cache or fetch from `akshare` on first call
- Thread-safe if caching is properly implemented
