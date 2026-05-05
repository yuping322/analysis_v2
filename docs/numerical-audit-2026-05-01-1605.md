# 数值稳定性与精度审计报告

**审计日期：** 2026-05-01  
**审计时间：** 16:05  
**审计范围：** analysis_v2 因子模块数值稳定性测试  

---

## 1. 审计概述

本次审计对 analysis_v2 代码库中选定的 8 个因子（16 个测试用例）进行了系统性数值稳定性测试。测试涵盖以下场景：

- **除零场景**：分母为 0、接近 0（1e-15）、全 0
- **溢出场景**：输入值 1e308（inf 输入）
- **精度场景**：输入值微小差异（1.0000000001 vs 1.0000000002）
- **NaN 传播**：输入中包含 NaN 时的行为
- **无穷值**：输入中包含 inf 时的行为
- **全相同值**：所有输入值相同（标准差为 0）

---

## 2. 测试汇总

| 结果 | 数量 | 占比 |
|------|------|------|
| PASS | 15 | 93.75% |
| WARN | 1 | 6.25% |
| FAIL | 0 | 0% |
| ERROR | 0 | 0% |

---

## 3. 审计的因子列表

| 序号 | 因子 | 文件路径 | 测试数 | 数值敏感操作 |
|------|------|----------|--------|--------------|
| 1 | ATRNormFactor | `factors/volatility_extended.py` | 2 | safe_divide(atr, close) |
| 2 | ParkinsonVol20Factor | `factors/volatility_extended.py` | 2 | log(high/low), sqrt |
| 3 | GarmanKlassVol20Factor | `factors/volatility_extended.py` | 2 | log ratios, sqrt |
| 4 | DownsideRiskFactor | `factors/volatility_extended.py` | 2 | log returns, rolling std |
| 5 | VaR95_20Factor | `factors/volatility_extended.py` | 2 | log returns, quantile |
| 6 | MASSFactor | `factors/momentum.py` | 2 | EMA ratio |
| 7 | BollingerBandWidth | `factors/technical.py` | 2 | (upper-lower)/mid |
| 8 | PLRC_Slope | `factors/technical.py` | 2 | close/mean(close) |

---

## 4. 测试结果详情

### 4.1 ATRNormFactor

| 测试场景 | 结果 | 说明 |
|----------|------|------|
| 分母(close)为 0 | PASS | safe_divide 返回 NaN，符合预期 |
| 分母(close)接近 0 (1e-15) | PASS | 正确处理近零分母，产生 inf 值但无异常 |

### 4.2 ParkinsonVol20Factor

| 测试场景 | 结果 | 说明 |
|----------|------|------|
| high == low (对数比为 0) | PASS | 零波动范围产生零波动率 |
| inf 输入 (1e308) | PASS | inf 输入产生 NaN，正确处理 |

### 4.3 GarmanKlassVol20Factor

| 测试场景 | 结果 | 说明 |
|----------|------|------|
| sqrt 内为负数 | PASS | `clip(lower=0)` 正确移除负值 |
| 价格完全不变 | PASS | 零波动产生零波动率 |

### 4.4 DownsideRiskFactor

| 测试场景 | 结果 | 说明 |
|----------|------|------|
| 所有收益为正 | PASS | 正收益给出零下行风险（正确） |
| NaN in returns | PASS | NaN 正确传播 |

### 4.5 VaR95_20Factor

| 测试场景 | 结果 | 说明 |
|----------|------|------|
| 零波动率（全相同收益） | PASS | 零波动率给出 VaR=0 |
| 所有收益都为负 | PASS | 全负收益给出负 VaR（正确） |

### 4.6 MASSFactor

| 测试场景 | 结果 | 说明 |
|----------|------|------|
| 分子接近 0 | PASS | 正确处理近零分子 |
| 价格完全不变 | PASS | 零差分产生全 NaN（预期行为） |

### 4.7 BollingerBandWidth

| 测试场景 | 结果 | 说明 |
|----------|------|------|
| mid = 0 | PASS | 零中线产生 NaN（预期行为） |
| 标准差为 0 | PASS | 零标准差给出带宽=0（正确） |

### 4.8 PLRC_Slope

| 测试场景 | 结果 | 说明 |
|----------|------|------|
| mean(close) = 0 | PASS | 均值为 0 产生 NaN（预期行为） |
| 微小差异精度 | WARN | 相对差异 1.09e-11，精度损失可能无法捕获极微小变化 |

---

## 5. 发现的数值问题

### 5.1 [低] PLRC_Slope 精度损失

**文件：** `factors/technical.py`

**问题描述：** 当两个价格序列仅在微小数值上存在差异（如 1.0000000001 vs 1.0000000002）时，计算得到的 PLRC 斜率相对差异约为 1.09e-11，这可能低于浮点数精度阈值，导致无法有效区分这类微小变化。

**影响评估：** 低 - 仅影响极端高精度场景

**建议：** 如需捕获更微小差异，考虑使用更高精度的数据类型（如 `np.float128`）或重新设计算法避免归一化操作。

---

## 6. 已验证正常的数值处理

以下数值处理经本次审计验证正确：

1. **除零处理**：所有因子均使用 `safe_divide` 或等效保护，在分母为 0 时返回 NaN 而非抛出异常
2. **近零分母**：当分母接近机器精度时，会产生 inf 值但不会导致程序崩溃
3. **inf 输入传播**：inf 输入能正确产生 NaN 或被后续操作捕获
4. **NaN 传播**：因子计算链中的 NaN 值能正确传播
5. **零波动率处理**：波动率相关因子在价格不变时能正确返回零值或 NaN
6. **负值裁剪**：Garman-Klass 波动率中的 `clip(lower=0)` 正确移除了平方差为负的情况

---

## 7. 结论

本次审计的 8 个因子在 16 个测试用例中：

- **15 个通过（93.75%）**：数值行为符合预期
- **1 个警告（6.25%）**：PLRC_Slope 在极端精度场景下存在微小的精度损失
- **0 个失败**：无数值计算错误
- **0 个异常**：所有测试均正常完成

**总体评价：** 被审计因子整体数值稳定性良好，`safe_divide` 的使用确保了除零场景的安全处理。建议关注 PLRC_Slope 在高精度需求场景下的表现。

---

*报告生成时间：2026-05-01T16:05:00*
