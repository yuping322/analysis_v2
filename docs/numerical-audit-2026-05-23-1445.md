# 数值稳定性与精度审计报告 (扩展测试)

**审计时间**: 2026-05-23T14:45:12.612524

## 审计摘要

- **总测试数**: 8
- **通过**: 8
- **失败**: 0
- **通过率**: 100.0%

## 审计的因子/函数

1. **safe_divide** - 安全除法
2. **ATR (True Range)** - 平均真实波幅
3. **Parkinson Volatility** - Parkinson 波动率
4. **Garman-Klass Volatility** - Garman-Klass 波动率
5. **VaR (Value at Risk)** - 在险价值
6. **Log Return** - 对数收益率
7. **Downside Risk** - 下行风险
8. **Covariance Matrix** - 协方差矩阵

## 详细测试结果

### atr_tr - zero_close [PASS]
  inf=False, nan=True

### parkinson - zero_low [PASS]
  inf=False

### garman_klass - extreme_high [PASS]
  nan=False

### var_calculation [PASS]
  var_95=-0.0345

### log_return - first_element [PASS]
  inf_at_first=False

### downside_risk - nan_propagation [PASS]
  nan=True

### errstate - divide_suppression [PASS]
  warnings_captured=1

### covariance - near_singular [PASS]
  negative_eigen=False

## 结论

所有数值稳定性测试均已通过。未发现除零、溢出或精度丢失导致的严重问题。
