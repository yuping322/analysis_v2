# 数值稳定性与精度审计报告

**审计时间**: 2026-05-02 16:05

**审计因子数量**: 8个

---

## 摘要

| 指标 | 数量 |
|------|------|
| 总测试数 | 16 |
| 通过 (PASS) | 15 |
| 警告 (WARN) | 1 |
| 失败 (FAIL) | 0 |
| 错误 (ERROR) | 0 |

---

## 审计因子列表

1. ATRNormFactor (ATR归一化)
2. ParkinsonVol20Factor (帕金森波动率)
3. GarmanKlassVol20Factor (Garman-Klass波动率)
4. DownsideRiskFactor (下行风险)
5. VaR95_20Factor (95%分位数VaR)
6. MASSFactor (MASS指标)
7. BollingerBandWidth (布林带宽度)
8. PLRC_Slope (归一化线性回归斜率)

---

## 测试结果详情

### ATRNormFactor
- **test_atr_norm_div_by_zero**: PASS - 分母为0时产生NaN，符合预期
- **test_atr_norm_div_by_near_zero**: PASS - 正确处理接近0的分母

### ParkinsonVol20Factor
- **test_parkinson_vol_zero_range**: PASS - 零波动产生零波动率
- **test_parkinson_vol_inf_input**: PASS - 无穷大输入产生NaN，处理正确

### GarmanKlassVol20Factor
- **test_garman_klass_negative_inside_sqrt**: PASS - sqrt内无负值，clip正确
- **test_garman_klass_zero_volatility**: PASS - 零波动产生零波动率

### DownsideRiskFactor
- **test_downside_risk_all_positive**: PASS - 全部正收益时下行风险为0
- **test_downside_risk_nan_handling**: PASS - NaN正确传播

### VaR95_20Factor
- **test_var_zero_volatility**: PASS - 零波动时VaR为0
- **test_var_all_negative**: PASS - 全部负收益时VaR为负，正确

### MASSFactor
- **test_mass_near_zero_numerator**: PASS - 正确处理接近0的分子
- **test_mass_identical_prices**: PASS - 价格不变时产生NaN，符合预期

### BollingerBandWidth
- **test_bb_width_zero_mid**: PASS - mid为0时产生NaN，符合预期
- **test_bb_width_identical_prices**: PASS - 标准差为0时带宽为0，正确

### PLRC_Slope
- **test_plrc_mean_zero**: PASS - mean为0时产生NaN，符合预期
- **test_plrc_precision**: WARN - 微小差异可能无法捕捉 (rel_diff=1.09e-11)

---

## 发现的问题

### 警告 (WARN)

1. **PLRC_Slope 精度问题**
   - **问题**: 微小价格差异(1e-10级别)可能无法被正确捕捉
   - **严重程度**: 低
   - **触发条件**: 当价格变化极小时
   - **建议**: 实际使用中此级别差异可能不影响策略表现，可接受

---

## 修复建议

1. 无关键问题需要修复。所有因子在边界条件下表现良好。
2. 使用`np.isclose()`而非`==`进行浮点数比较(最佳实践已遵循)。
3. 继续使用`safe_divide`处理除法运算(已实现)。

---

## 附录

测试结果JSON文件: [numerical_audit_results_current.json](../numerical_audit_results_current.json)
