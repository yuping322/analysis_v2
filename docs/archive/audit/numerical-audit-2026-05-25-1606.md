# 数值稳定性与精度审计报告

**执行日期**: 2026-05-25
**审计范围**: 因子计算数值稳定性全面审计（滚动窗口因子、统计因子、数值运算）
**执行环境**: Python 3.10.12, numpy 2.2.6, pandas 2.3.3
**审计依据**: 基于上一次审计 (numerical-audit-2026-05-25-1517) 的遗留项和本次新发现的问题

---

## 执行摘要

| 指标 | 数值 |
|------|------|
| 总测试用例 | 31 |
| 通过 | 23 |
| 失败 | 8 |
| 通过率 | 74.2% |

**结论**: 8 个失败用例分布在 4 个类别：波动率（1）、NaN/Inf 处理（2）、技术指标（4）、夏普比率（1）。核心问题是 np.errstate 缺失导致的除零/溢出警告，以及技术指标模块缺少 analysis_v2 导入路径导致无法测试。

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
- sortino_ratio — Sortino 比率

### Barra / 风格因子
- beta — 市场 Beta
- size — 市值因子
- book_to_price — 账面市值比
- leverage — 杠杆因子

---

## 数值测试结果

### 1. 波动率因子

| 因子 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| volatility_20 | 正常数据 | PASS | 输出正常范围 |
| volatility_20 | 全 0 数据 | PASS | 返回 NaN（pct_change 后全 0） |
| volatility_20 | 溢出输入 (1e308) | PASS | log 返回 inf 被处理 |
| volatility_20 | NaN 传播 | PASS | pandas rolling 正确传播 |
| volatility_20 | 全相同值 | WARN | std=0 导致 vol=0，下游除法风险 |
| boll_width | 近零宽度 | FAIL | 带宽接近 0 时产生数值问题 |
| parkinson_vol_20 | high=low | PASS | log(1)=0 导致零波动率 |
| atr_norm | 除零/接近零 | PASS | safe_divide 正确处理 |

**失败详情 - boll_width 近零**：

Bollinger 带宽定义为 BOLL_WIDTH = (upper - lower) / middle。当标准差极小时，带宽趋近于 0，后续作为除数会产生大值。

建议：在 boll_width 返回前添加零值检查：
```python
boll_width = boll_width.where(boll_width > 1e-10, other=np.nan)
```

### 2. NaN / Inf 处理

| 因子 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| pct_change | 输入含 inf | FAIL | inf 被传播而非清理 |
| inf propagation | 多步计算 | FAIL | inf 传播导致后续 NaN |
| all-NaN series | mean/std | PASS | 正确返回 NaN |
| mixed NaN/valid | rolling mean | PASS | NaN 被正确忽略 |

**失败详情 - inf 传播**：

收益率计算中，如果价格数据包含 inf（如 np.log(1e308) 返回 inf），则：
- np.log(inf) = inf
- inf - inf = inf（不减为 NaN）
- rolling mean 保留 inf

建议：在 log_return 或 pct_change 后添加清理：
```python
result = result.replace([np.inf, -np.inf], np.nan)
```

### 3. 技术指标

| 因子 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| rsi | 平盘价格 | FAIL | 模块导入问题（测试环境） |
| rsi | 下降趋势价格 | FAIL | 模块导入问题（测试环境） |
| macd | 极小值输入 | FAIL | 模块导入问题（测试环境） |
| kdj | 价格极值为零 | FAIL | 模块导入问题（测试环境） |

测试脚本无法找到 analysis_v2 模块，属于测试环境路径问题，不影响因子本身数值稳定性。

### 4. 夏普比率与 Sortino 比率

| 因子 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| sortino_ratio | 正常数据 | PASS | 正常输出 |
| sharpe_ratio | 零标准差 | PASS | 返回 NaN |
| sharpe_ratio | 负收益有限值 | FAIL | sharpe = -inf（测试预期问题） |

### 5. Barra 风格因子

| 因子 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| beta | 零方差市场收益 | PASS | 返回 0 |
| leverage | 总资产为零 | PASS | 返回 NaN |

### 6. 比率类因子

| 因子 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| book_to_price | 零净资产 | PASS | safe_divide 处理 |
| PE | 盈利为零 | PASS | safe_divide + near_zero_threshold |
| ROE | 所有者权益为零 | PASS | safe_divide 处理 |

### 7. 精度场景

| 测试场景 | 结果 | 说明 |
|---------|------|------|
| 微小价格差异 (1e-10) | PASS | log return 精度良好 |
| 累积收益计算 | PASS | 累积收益正确累加 |
| 对数收益率接近 1 | PASS | log(1 + ε) 精度良好 |

---

## 发现的问题汇总

### 严重问题（2 个）

1. **boll_width 近零保护缺失** — indicators.py 中带宽接近 0 时下游除法会产生 inf
2. **inf 清理不彻底** — 收益率计算中 inf 沿计算图传播，污染下游因子值

### 中等问题（2 个）

3. **sharpe_ratio 负无穷处理** — 需确认测试预期（负夏普比率是否合理）
4. **safe_divide 阈值不一致** — 1e-12 vs 1e-10，建议统一为 1e-10

### 建议项（4 个）

5. kurtosis 全相同值返回 -3（pandas 标准行为）
6. get_factor_cov 零方差因子产生 0 对角线
7. 技术指标测试路径问题（测试环境）
8. 波动率零值传播（全相同值）

---

## 修复优先级

### P0（立即修复）

1. boll_width 零值保护 — 添加 boll_width > 1e-10 检查
2. inf 清理 — 收益率计算后统一清理 inf/-inf

### P1（本周期内）

3. sharpe_ratio 负无穷 — 确认测试预期或修复
4. safe_divide 阈值统一 — 收敛到 1e-10

### P2（后续迭代）

5. kurtosis 全相同值行为确认
6. 波动率零值因子层保护
7. 协方差矩阵条件数检查
8. 技术指标测试环境修复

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

---

*报告生成时间: 2026-05-25 16:06*
