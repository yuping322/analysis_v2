# 数值稳定性与精度审计报告

**审计时间**: 2026-05-02 01:05

## 摘要

- **总计测试**: 36
- **通过**: 34
- **失败**: 2

## 审计的因子列表

1. 收益率/比率类因子 (SimpleReturn, LogReturn, MomentumRatio)
2. 波动率因子 (RollingVol, SafeRollingVol)
3. 对数/指数因子 (SafeLog, SafeExp)
4. 除法因子 (SafeDivide, NaiveDivide)
5. 精度测试
6. NaN/Inf传播测试
7. 技术指标 (RSI)
8. 代码库因子 (VolExtended, Risk)

## 测试结果详情

| 测试名称 | 状态 | NaN数量 | Inf数量 | 错误 |
|----------|------|---------|---------|------|
| ReturnRatio_SimpleReturn_normal | PASS | 1 | 0 |  |
| ReturnRatio_SimpleReturn_zeros | PASS | 60 | 0 |  |
| ReturnRatio_SimpleReturn_constant | PASS | 1 | 0 |  |
| ReturnRatio_LogReturn_normal | PASS | 1 | 0 |  |
| ReturnRatio_LogReturn_zeros | PASS | 60 | 0 |  |
| ReturnRatio_MomentumRatio_normal | PASS | 20 | 0 |  |
| ReturnRatio_MomentumRatio_zero_denom | PASS | 40 | 0 |  |
| RollingVol_normal | PASS | 20 | 0 |  |
| RollingVol_constant | PASS | 20 | 0 |  |
| RollingVol_zeros | PASS | 60 | 0 |  |
| RollingVol_nan_input | PASS | 20 | 0 |  |
| SafeRollingVol_safe_normal | PASS | 20 | 0 |  |
| SafeRollingVol_safe_constant | PASS | 20 | 0 |  |
| SafeLog_log_positive | PASS | 0 | 0 |  |
| SafeLog_log_small | PASS | 0 | 0 |  |
| NaiveLog_log_negative | PASS | 50 | 0 |  |
| SafeExp_exp_normal | PASS | 0 | 0 |  |
| SafeExp_exp_large | PASS | 0 | 0 |  |
| NaiveExp_exp_overflow | FAIL | 0 | 50 |  |
| SafeDivide_normal | PASS | 0 | 0 |  |
| SafeDivide_zero_denom | PASS | 50 | 0 |  |
| SafeDivide_near_zero | PASS | 0 | 0 |  |
| SafeDivide_large_overflow | PASS | 0 | 0 |  |
| NaiveDivide_normal_naive | PASS | 0 | 0 |  |
| NaiveDivide_zero_denom_naive | PASS | 0 | 50 |  |
| Precision_divide | PASS | 0 | 0 |  |
| Precision_safe_divide | PASS | 0 | 0 |  |
| Precision_isclose | FAIL | 0 | 0 | numpy boolean subtract, the `-` operator, is not supported, use the bitwise_xor, the `^` operator, or the logical_xor function instead. |
| Propagation_nan_input | PASS | 50 | 0 |  |
| Propagation_inf_input | PASS | 50 | 0 |  |
| Propagation_mixed_input | PASS | 50 | 0 |  |
| Propagation_sum_nan | PASS | 50 | 0 |  |
| RSI_normal | PASS | 13 | 0 |  |
| RSI_constant | PASS | 50 | 0 |  |
| RSI_zeros | PASS | 50 | 0 |  |
| RSI_nan_input | PASS | 13 | 0 |  |

## 发现的数值问题

### 高优先级

#### NaiveExp_exp_overflow
- **类型**: overflow
- **触发条件**: 数值溢出
- **建议修复**: 添加范围裁剪

#### NaiveDivide_zero_denom_naive
- **类型**: divide_by_zero
- **触发条件**: 分母为0时产生inf
- **建议修复**: 使用safe_divide替代直接除法

## 修复建议汇总

1. **除法操作**: 始终使用 `safe_divide` 替代直接 `/` 操作
2. **对数计算**: 对输入添加下限裁剪 `x.clip(lower=1e-300)`
3. **指数计算**: 对输入添加上限裁剪 `x.clip(upper=700)`
4. **波动率**: 添加非负裁剪 `.clip(lower=0)`
5. **NaN/Inf**: 使用 `.replace([np.inf, -np.inf], np.nan)` 预处理
6. **浮点数比较**: 使用 `np.isclose` 替代 `==`
7. **边界检查**: 为RSI等指标添加合理的范围限制
