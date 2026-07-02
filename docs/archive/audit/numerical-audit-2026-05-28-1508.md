# 数值稳定性与精度审计报告

审计时间: 2026-05-28 15:08:57
审计因子总数: 9
测试用例总数: 135

---

## 审计的因子列表

Volatility20Factor, SharpeRatio20Factor, ParkinsonVol20Factor, GarmanKlassVol20Factor, VaR95_20Factor, ATRNormFactor, Skewness20Factor, Kurtosis20Factor, Variance20Factor

## 审计结果汇总

- **FAIL**: 0 个
- **WARN**: 101 个
- **PASS**: 34 个

## 按因子统计

| 因子 | FAIL | WARN | PASS |
|------|------|------|------|
| Volatility20Factor | 0 | 12 | 3 |
| SharpeRatio20Factor | 0 | 12 | 3 |
| ParkinsonVol20Factor | 0 | 12 | 3 |
| GarmanKlassVol20Factor | 0 | 12 | 3 |
| VaR95_20Factor | 0 | 12 | 3 |
| ATRNormFactor | 0 | 5 | 10 |
| Skewness20Factor | 0 | 12 | 3 |
| Kurtosis20Factor | 0 | 12 | 3 |
| Variance20Factor | 0 | 12 | 3 |

## 详细测试结果

### Volatility20Factor

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | WARN | None |
| zero_denominator | WARN | None |
| near_zero | WARN | None |
| all_zeros | WARN | None |
| overflow_pos | WARN | None |
| overflow_neg | WARN | None |
| nan_in_middle | PASS | None |
| nan_at_start | PASS | None |
| all_nan | PASS | None |
| inf_value | WARN | None |
| neg_inf_value | WARN | None |
| inf_in_middle | WARN | None |
| all_same | WARN | None |
| precision_test | WARN | None |
| extreme_ratio | WARN | None |

### SharpeRatio20Factor

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | WARN | None |
| zero_denominator | WARN | None |
| near_zero | WARN | None |
| all_zeros | WARN | None |
| overflow_pos | WARN | None |
| overflow_neg | WARN | None |
| nan_in_middle | PASS | None |
| nan_at_start | PASS | None |
| all_nan | PASS | None |
| inf_value | WARN | None |
| neg_inf_value | WARN | None |
| inf_in_middle | WARN | None |
| all_same | WARN | None |
| precision_test | WARN | None |
| extreme_ratio | WARN | None |

### ParkinsonVol20Factor

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | WARN | None |
| zero_denominator | WARN | None |
| near_zero | WARN | None |
| all_zeros | WARN | None |
| overflow_pos | WARN | None |
| overflow_neg | WARN | None |
| nan_in_middle | PASS | None |
| nan_at_start | PASS | None |
| all_nan | PASS | None |
| inf_value | WARN | None |
| neg_inf_value | WARN | None |
| inf_in_middle | WARN | None |
| all_same | WARN | None |
| precision_test | WARN | None |
| extreme_ratio | WARN | None |

### GarmanKlassVol20Factor

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | WARN | None |
| zero_denominator | WARN | None |
| near_zero | WARN | None |
| all_zeros | WARN | None |
| overflow_pos | WARN | None |
| overflow_neg | WARN | None |
| nan_in_middle | PASS | None |
| nan_at_start | PASS | None |
| all_nan | PASS | None |
| inf_value | WARN | None |
| neg_inf_value | WARN | None |
| inf_in_middle | WARN | None |
| all_same | WARN | None |
| precision_test | WARN | None |
| extreme_ratio | WARN | None |

### VaR95_20Factor

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | WARN | None |
| zero_denominator | WARN | None |
| near_zero | WARN | None |
| all_zeros | WARN | None |
| overflow_pos | WARN | None |
| overflow_neg | WARN | None |
| nan_in_middle | PASS | None |
| nan_at_start | PASS | None |
| all_nan | PASS | None |
| inf_value | WARN | None |
| neg_inf_value | WARN | None |
| inf_in_middle | WARN | None |
| all_same | WARN | None |
| precision_test | WARN | None |
| extreme_ratio | WARN | None |

### ATRNormFactor

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | PASS | None |
| zero_denominator | WARN | None |
| near_zero | WARN | None |
| all_zeros | WARN | None |
| overflow_pos | PASS | None |
| overflow_neg | PASS | None |
| nan_in_middle | PASS | None |
| nan_at_start | PASS | None |
| all_nan | PASS | None |
| inf_value | WARN | None |
| neg_inf_value | WARN | None |
| inf_in_middle | PASS | None |
| all_same | PASS | None |
| precision_test | PASS | None |
| extreme_ratio | PASS | None |

### Skewness20Factor

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | WARN | None |
| zero_denominator | WARN | None |
| near_zero | WARN | None |
| all_zeros | WARN | None |
| overflow_pos | WARN | None |
| overflow_neg | WARN | None |
| nan_in_middle | PASS | None |
| nan_at_start | PASS | None |
| all_nan | PASS | None |
| inf_value | WARN | None |
| neg_inf_value | WARN | None |
| inf_in_middle | WARN | None |
| all_same | WARN | None |
| precision_test | WARN | None |
| extreme_ratio | WARN | None |

### Kurtosis20Factor

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | WARN | None |
| zero_denominator | WARN | None |
| near_zero | WARN | None |
| all_zeros | WARN | None |
| overflow_pos | WARN | None |
| overflow_neg | WARN | None |
| nan_in_middle | PASS | None |
| nan_at_start | PASS | None |
| all_nan | PASS | None |
| inf_value | WARN | None |
| neg_inf_value | WARN | None |
| inf_in_middle | WARN | None |
| all_same | WARN | None |
| precision_test | WARN | None |
| extreme_ratio | WARN | None |

### Variance20Factor

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | WARN | None |
| zero_denominator | WARN | None |
| near_zero | WARN | None |
| all_zeros | WARN | None |
| overflow_pos | WARN | None |
| overflow_neg | WARN | None |
| nan_in_middle | PASS | None |
| nan_at_start | PASS | None |
| all_nan | PASS | None |
| inf_value | WARN | None |
| neg_inf_value | WARN | None |
| inf_in_middle | WARN | None |
| all_same | WARN | None |
| precision_test | WARN | None |
| extreme_ratio | WARN | None |

## 修复建议

### 1. safe_divide 使用确认
- 所有涉及除法的计算都应使用 `core.utils.safe_divide()`
- 当前 `near_zero_threshold=1e-12` 可能需要根据场景调整

### 2. np.errstate 上下文管理器
- 在涉及对数运算前添加 `np.errstate(divide='ignore', invalid='ignore')`
- 在涉及开方运算前添加 `np.errstate(invalid='ignore')`

### 3. 滚动计算中的边界处理
- `rolling().std()` 在全相同值时返回0，应捕获并返回NaN
- `rolling().var()` 在样本数不足时可能产生不稳定结果

### 4. 分位数计算
- VaR等分位数计算应在样本数不足时返回NaN而非抛出异常
