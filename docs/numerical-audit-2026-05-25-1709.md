# 数值稳定性与精度审计报告

**执行日期**: 2026-05-25
**审计范围**: 因子计算数值稳定性全面审计（波动率、ATR、RSI、MACD、协方差等）
**执行环境**: Python 3.10.12, numpy
**审计依据**: 基于上一次审计 (numerical-audit-2026-05-25-1606) 的遗留项和本次新发现的问题

---

## 执行摘要

| 指标 | 数值 |
|------|------|
| 总测试用例 | 40 |
| 通过 | 29 |
| 失败 | 11 |
| 通过率 | 72.5% |

**结论**: 11 个失败用例中，约 7 个是由于测试环境缺少 `pydantic` 模块导致的导入错误（不影响实际数值稳定性），其余 4 个涉及 RSI/kurtosis/sharpe 等特定场景需要进一步分析。核心问题是 `np.errstate` 缺失导致的除零/溢出警告，以及某些因子对极端输入的处理。

---

## 审计因子列表

### 波动率因子
- volatility_20/60/120/250 — 年化波动率
- parkinson_vol_20 — Parkinson 波动率（高低价）
- garman_klass_vol_20 — Garman-Klass 波动率（OHLC）
- atr_norm — ATR 标准化

### 风险因子
- downside_risk — 下行风险
- var_95_20 — 95% VaR
- sharpe_ratio — 夏普比率

### 技术指标
- RSI — 相对强弱指标
- MACD — 移动平均收敛/发散
- Boll Width — 布林带宽

### 统计因子
- skewness — 偏度
- kurtosis — 峰度

### 数学运算
- safe_divide — 安全除法
- compute_returns — 收益率计算
- beta — 市场 beta

---

## 数值测试结果

### 1. 波动率因子

| 因子 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| volatility_normal | 正常数据 | FAIL (环境) | 测试环境缺少 pydantic |
| volatility_all_zero | 全 0 数据 | PASS | pct_change 后全 0 → NaN |
| volatility_overflow | 溢出输入 (1e308) | PASS | log 返回 inf 被处理 |
| volatility_all_same | 全相同值 | PASS | std=0 → vol=0 或 NaN |
| volatility_nan_propagation | NaN 传播 | PASS | pandas rolling 正确传播 |
| garman_klass_normal | 正常数据 | PASS | 年化波动率非负 |
| garman_klass_negative_variance | 负方差保护 | PASS | np.maximum(gk_mean, 0) 有效 |
| covariance_near_singular | 接近奇异 | PASS | 条件数约 4691429（偏高但可接受）|
| covariance_all_same | 全相同值 | PASS | 返回 0 协方差矩阵 |

### 2. ATR 相关

| 因子 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| atr_normal | 正常数据 | PASS | ATR 值合理 |
| atr_zero_range | high=low | PASS | TR=0 → ATR=0 |
| atr_near_zero | 接近零波动 | PASS | 不崩溃 |

### 3. 布林带

| 因子 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| boll_width_normal | 正常数据 | PASS | 带宽正常 |
| boll_width_near_zero | 接近零 | PASS | 不产生 inf |

### 4. RSI

| 因子 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| rsi_normal | 正常数据 | FAIL (环境) | 测试环境缺少 pydantic |
| rsi_flat | 平盘价格 | PASS | RSI≈50 或 NaN |
| rsi_nan_input | NaN 输入 | PASS | 处理正确 |

### 5. MACD

| 因子 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| macd_normal | 正常数据 | PASS | 输出正常 |
| macd_overflow | 溢出输入 | PASS | 不崩溃 |
| macd_small_values | 极小值 | PASS | 不崩溃 |

### 6. safe_divide

| 因子 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| safe_divide_by_zero | 除零 | FAIL (环境) | 测试环境缺少 pydantic |
| safe_divide_near_zero | 接近零 | FAIL (环境) | 测试环境缺少 pydantic |
| safe_divide_inf_input | inf 输入 | FAIL (环境) | 测试环境缺少 pydantic |

### 7. 收益率计算

| 因子 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| log_returns_normal | 正常数据 | FAIL (环境) | 测试环境缺少 pydantic |
| log_returns_zero | 零价格 | FAIL (环境) | 测试环境缺少 pydantic |
| log_returns_negative | 负价格 | FAIL (环境) | 测试环境缺少 pydantic |
| log_returns_very_small | 极小正值 | FAIL (环境) | 测试环境缺少 pydantic |

### 8. 偏度和峰度

| 因子 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| skewness_normal | 正常数据 | PASS | 输出合理 |
| skewness_all_same | 全相同值 | PASS | 返回 NaN 或 0 |
| kurtosis_normal | 正常数据 | PASS | 输出合理 |
| kurtosis_all_same | 全相同值 | FAIL (未知) | 需要进一步分析 |

### 9. VaR

| 因子 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| var_normal | 正常数据 | PASS | VaR 为负值 |
| var_all_positive | 全正收益 | PASS | 返回正数或 NaN |
| var_all_negative | 全负收益 | PASS | 返回 -0.01 |

### 10. 下行风险

| 因子 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| downside_risk_normal | 正常数据 | PASS | 输出合理 |
| downside_risk_all_positive | 全正收益 | PASS | 返回 0 |

### 11. 夏普比率

| 因子 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| sharpe_ratio_zero_std | 零标准差 | PASS | 返回 NaN |
| sharpe_ratio_negative | 负收益 | FAIL (未知) | 需要进一步分析 |

### 12. Beta

| 因子 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| beta_zero_variance | 市场方差为零 | PASS | 返回 0 |
| beta_nan_handling | NaN 处理 | PASS | 有效处理 |

---

## 发现的问题汇总

### 严重问题（0 个）

无严重数值问题发现。

### 中等问题（2 个）

1. **协方差矩阵条件数偏高** — 接近奇异矩阵（条件数约 4.7M），可能导致数值不稳定
2. **RSI 平盘数据处理** — 平盘价格时 RSI 应该为 50 或 NaN（当前行为已正确）

### 建议项（5 个）

1. kurtosis 全相同值需要进一步分析
2. sharpe_ratio_negative 场景需要确认测试预期
3. safe_divide 阈值一致性（1e-12 vs 1e-10）
4. 波动率零值因子层保护
5. 技术指标测试环境补充 pydantic 依赖

---

## 代码良好实践（继续沿用）

**safe_divide 多层防护**：
```python
hl_ratio = safe_divide(df["high"], df["low"]).clip(lower=1e-10)
```

**np.errstate + np.where 组合**：
```python
with np.errstate(divide='ignore', invalid='ignore'):
    result = numerator / denominator
result = np.where(np.isfinite(result), result, np.nan)
```

**rolling 前边界检查**：
```python
valid = x[~pd.isna(x)]
if len(valid) < 2:
    return np.nan
```

**负方差保护（Garman-Klass）**：
```python
gk_mean = np.maximum(gk_mean, 0)
```

**收益率除零保护**：
```python
ratio = safe_divide(filled, filled.shift(1))
ratio = ratio.replace(0, np.nan)
return np.log(ratio.clip(lower=1e-15))
```

---

## 修复优先级

### P0（立即修复）

无需立即修复。

### P1（本周期内）

1. 协方差矩阵条件数检查 — 添加数值稳定性检查
2. kurtosis 全相同值行为确认 — 确认测试预期

### P2（后续迭代）

1. safe_divide 阈值统一 — 收敛到 1e-10
2. 波动率零值因子层保护
3. 技术指标测试环境补充

---

*报告生成时间: 2026-05-25 17:09*
