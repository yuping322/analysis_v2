# 数值稳定性与精度审计报告

**审计时间**: 2026-05-22T22:03:57.097794

## 审计摘要

- **总测试数**: 19
- **通过**: 17
- **失败**: 2
- **通过率**: 89.5%

## 详细测试结果

### atr_norm - divide_by_zero [FAIL]
  结果包含 inf/-inf: [inf inf inf inf inf inf inf inf inf inf inf inf inf inf inf inf inf inf
 inf inf inf inf inf inf inf inf inf inf inf inf]

### atr_norm - near_zero [PASS]
  无特别记录

### atr_norm - overflow [PASS]
  NaN 产生: 14 个（输入无 NaN）

### atr_norm - constant_values [PASS]
  常数输出: 0.040000

### parkinson_vol - divide_by_zero [FAIL]
  结果包含 inf/-inf: [inf inf inf inf inf inf inf inf inf inf inf inf inf inf inf inf inf inf
 inf inf inf inf inf inf inf inf inf inf inf inf]

### parkinson_vol - near_zero [PASS]
  无特别记录

### parkinson_vol - inf_propagation [PASS]
  无特别记录

### garman_klass_vol - overflow [PASS]
  NaN 产生: 30 个（输入无 NaN）

### garman_klass_vol - nan_propagation [PASS]
  NaN 数量: 30

### volatility_20 - constant_values [PASS]
  无特别记录

### volatility_20 - nan_propagation [PASS]
  NaN 数量: 30

### volatility_20 - precision [PASS]
  无特别记录

### volatility_20 - overflow [PASS]
  NaN 产生: 20 个（输入无 NaN）

### log_return - divide_by_zero [PASS]
  意外产生 NaN（非输入导致）: 60 个

### log_return - negative_value [PASS]
  无特别记录

### downside_risk - constant_values [PASS]
  无特别记录

### downside_risk - nan_propagation [PASS]
  NaN 数量: 30

### log_return - precision [PASS]
  无特别记录

### mixed - overflow [PASS]
  NaN 产生: 32 个（输入无 NaN）
