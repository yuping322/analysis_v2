# 数值稳定性与精度审计报告

审计时间: 2026-05-26
审计因子总数: 10
测试用例总数: 160

---

## 审计的因子列表

- ADX, ATRNormFactor, EfficiencyRatio, GarmanKlassVolatility, MFI, ParkinsonVolatility, RSI, SortinoRatio, VaR95, Volatility20Factor

---

## 审计结果汇总

- **FAIL**: 0 个
- **WARN**: 0 个
- **PASS**: 160 个

## 按因子统计

| 因子 | FAIL | WARN | PASS |
|------|------|------|------|
| ADX | 0 | 0 | 16 |
| ATRNormFactor | 0 | 0 | 16 |
| EfficiencyRatio | 0 | 0 | 16 |
| GarmanKlassVolatility | 0 | 0 | 16 |
| MFI | 0 | 0 | 16 |
| ParkinsonVolatility | 0 | 0 | 16 |
| RSI | 0 | 0 | 16 |
| SortinoRatio | 0 | 0 | 16 |
| VaR95 | 0 | 0 | 16 |
| Volatility20Factor | 0 | 0 | 16 |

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
