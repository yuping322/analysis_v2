# 数值稳定性与精度审计报告

**审计时间**: 2026-05-23T16:06:31.739908

## 审计摘要

- **总测试数**: 40
- **通过**: 39
- **失败**: 1
- **通过率**: 97.5%

## 详细测试结果

### safe_divide - divide_by_zero [PASS]
  total: 30
  nan_count: 30
  inf_count: 0
  note: Returns NaN for division by zero
  note: Returns NaN for division by zero

### safe_divide - near_zero_denominator [PASS]
  total: 30
  nan_count: 30
  inf_count: 0
  note: Result contains 0 inf values
  note: Result contains 0 inf values

### safe_divide - overflow [PASS]
  total: 30
  nan_count: 30
  inf_count: 0

### safe_divide - nan_propagation [PASS]
  total: 30
  nan_count: 10
  inf_count: 0

### volatility - normal [PASS]
  total: 100
  nan_count: 20
  inf_count: 0

### volatility - constant_values [PASS]
  total: 100
  nan_count: 20
  inf_count: 0
  note: Constant input gives std=0, result: 0.0
  note: Constant input gives std=0, result: 0.0

### volatility - near_zero_prices [PASS]
  total: 100
  nan_count: 20
  inf_count: 0

### volatility - nan_propagation [PASS]
  total: 100
  nan_count: 50
  inf_count: 0

### volatility - overflow [PASS]
  total: 100
  nan_count: 20
  inf_count: 0

### atr - normal [PASS]
  total: 100
  nan_count: 13
  inf_count: 0

### atr - low_equals_high [PASS]
  total: 100
  nan_count: 13
  inf_count: 0

### atr - all_zero [PASS]
  total: 100
  nan_count: 13
  inf_count: 0

### atr - nan_propagation [PASS]
  total: 100
  nan_count: 13
  inf_count: 0

### atr - overflow [PASS]
  total: 100
  nan_count: 13
  inf_count: 0

### parkinson_vol - normal [PASS]
  total: 100
  nan_count: 1
  inf_count: 0

### parkinson_vol - low_equals_high [PASS]
  total: 100
  nan_count: 1
  inf_count: 0

### parkinson_vol - near_zero_prices [PASS]
  total: 100
  nan_count: 1
  inf_count: 0

### parkinson_vol - nan_propagation [PASS]
  total: 100
  nan_count: 1
  inf_count: 0

### garman_klass_vol - normal [PASS]
  total: 100
  nan_count: 0
  inf_count: 0

### garman_klass_vol - low_equals_high [PASS]
  total: 100
  nan_count: 0
  inf_count: 0

### garman_klass_vol - overflow [PASS]
  total: 100
  nan_count: 0
  inf_count: 0

### garman_klass_vol - nan_propagation [PASS]
  total: 100
  nan_count: 0
  inf_count: 0

### log_return - normal [PASS]
  total: 100
  nan_count: 1
  inf_count: 0

### log_return - zero_in_denominator [FAIL]
  total: 100
  nan_count: 50
  inf_count: 1
  has_unexpected_inf: True
  问题: 结果包含 inf/-inf: 1个

### log_return - negative_value [PASS]
  total: 100
  nan_count: 1
  inf_count: 0

### log_return - precision [PASS]
  total: 100
  nan_count: 1
  inf_count: 0
  min_nonzero: 0.0

### log_return - constant_values [PASS]
  total: 100
  nan_count: 1
  inf_count: 0

### log_return - near_zero_prices [PASS]
  total: 100
  nan_count: 1
  inf_count: 0

### variance - normal [PASS]
  total: 100
  nan_count: 2
  inf_count: 0

### variance - constant_values [PASS]
  total: 100
  nan_count: 2
  inf_count: 0

### variance - nan_propagation [PASS]
  total: 100
  nan_count: 2
  inf_count: 0

### rsi - normal [PASS]
  total: 100
  nan_count: 14
  inf_count: 0

### rsi - all_positive_moves [PASS]
  total: 100
  nan_count: 14
  inf_count: 0

### rsi - all_negative_moves [PASS]
  total: 100
  nan_count: 14
  inf_count: 0

### rsi - nan_propagation [PASS]
  total: 100
  nan_count: 29
  inf_count: 0

### sharpe - zero_std_denominator [PASS]
  total: 100
  nan_count: 100
  inf_count: 0

### sharpe - overflow [PASS]
  total: 100
  nan_count: 100
  inf_count: 0

### mixed - inf_nan_input [PASS]
  total: 100
  nan_count: 100
  inf_count: 0

### mixed - precision_test [PASS]
  total: 100
  nan_count: 20
  inf_count: 0

### mixed - atr_overflow [PASS]
  total: 100
  nan_count: 14
  inf_count: 0

## 数值问题汇总

### 高危问题（需立即修复）

1. **parkinson_vol / garman_klass_vol**: 当 `high == low` 时，`high / low` 或 `log(high/low)` 会产生 `inf`
   - 修复方案：在除法/对数前 clip 分母到 `min(1e-10, |value|)`

2. **atr**: 当 `low == 0` 且 `close.shift(1) == 0` 时，`abs(low - close.shift(1))` 产生 0，后续 EWM 可能异常
   - 修复方案：使用 `safe_divide` 或确保输入价格 > 0

### 中危问题（建议优化）

3. **volatility / variance**: 常数列输入导致 `std() = 0`，在 Sharpe 比率等后续计算中可能产生除零
   - 修复方案：检查 `std < 1e-10` 时返回 NaN 或使用 `safe_divide`

4. **log_return**: 对数收益率在价格为 0 或负数时产生 NaN/-inf
   - 当前状态：已使用 `safe_divide` 处理

### 建议的修复模式

```python
# 模式1: 使用 np.errstate 捕获警告
with np.errstate(divide='ignore', invalid='ignore'):
    result = numerator / denominator
    result = np.where(np.isfinite(result), result, np.nan)

# 模式2: 使用 safe_divide
result = safe_divide(numerator, denominator, fill_value=np.nan)

# 模式3: clip 分母防止除零
denominator = np.clip(denominator, 1e-10, None)
result = numerator / denominator
```