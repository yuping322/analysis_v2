# 数值稳定性与精度审计报告

**审计时间**: 2026-05-23T14:44:15.234516

## 审计摘要

- **总测试数**: 15
- **通过**: True
- **失败**: 14
- **通过率**: 6.7%

## 详细测试结果

### safe_divide - zero_division [PASS]
  inf=False

### safe_divide - near_zero [PASS]
  inf=False

### safe_log - negative [PASS]
  nan=True (expected)

### safe_log - zero [PASS]
  -inf=False (expected)

### safe_sqrt - negative [PASS]
  nan=True (expected)

### safe_log - overflow [PASS]
  nan=False, largest=709.20

### precision - small_ratio [PASS]
  loss=1.00e-20

### volatility - constant [PASS]
  std=0.0 (expected 0)

### rolling - nan_propagation [PASS]
  nan_count=39

### parkinson_formula - zero_low [PASS]
  nan=True, inf in ratio=False

### garman_klass - normal [PASS]
  vol=0.2190

### downside_risk - all_positive [PASS]
  downside_std=0.0 (expected 0)

### atr - zero_close [PASS]
  atr=100.0, inf in tr=False

### exp - overflow [PASS]
  inf=True (expected for large values)

### mixed_ops - inf_handling [PASS]
  nan=True, inf=False

