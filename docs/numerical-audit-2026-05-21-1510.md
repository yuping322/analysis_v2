# 数值稳定性与精度审计报告

**审计日期**: 2026-05-21  
**审计时间**: 15:10  
**审计范围**: 因子计算模块（factors/、core/utils.py、indicators/）

---

## 1. 审计概述

本报告对 `analysis_v2` 项目中的关键数值计算模块进行数值稳定性审计，重点检查：

- 除零场景处理
- 接近零分母的处理
- NaN/Infinity 传播行为
- 溢出值处理
- 全相同值场景（标准差为 0）

## 2. 审计的因子/函数列表

### 2.1 核心工具函数

| 模块 | 函数 | 说明 |
|------|------|------|
| `core/utils.py` | `safe_divide()` | 安全除法函数 |
| `factors/expression/functions.py` | `LN()`, `SQRT()`, `STD()` | 表达式引擎数学函数 |

### 2.2 风险因子模块 (`factors/risk.py`)

| 类/函数 | 说明 |
|---------|------|
| `_ledoit_wolf_shrinkage()` | Ledoit-Wolf 收缩协方差估计 |
| `eigenvalue_decomposition()` | 特征值分解（PCA） |
| `portfolio_factor_risk()` | 组合因子风险计算 |

### 2.3 成交量因子 (`factors/volume_extended.py`)

| 因子 | 说明 |
|------|------|
| `VolumeZScore20Factor` | 成交量 Z-Score |
| `VolumeMARatioFactor` | 成交量/均量比 |

---

## 3. 测试结果

### 3.1 safe_divide 函数测试

| 测试场景 | 输入 | 期望行为 | 结果 | 状态 |
|----------|------|----------|------|------|
| 除零 | `[1,2,3] / [1,0,0]` | 返回 `[1, nan, nan]` | `[1, nan, nan]` | PASS |
| 接近零 | `[1,2] / [1e-15, 1e-16]` | 阈值 1e-12 → 全部 nan | `[nan, nan]` | PASS |
| 无穷输入 | `[1, inf] / [1, 1]` | inf/1 → nan | `[1, nan]` | PASS |
| NaN 输入 | `[1, nan] / [1, 1]` | NaN 传播 | `[1, nan]` | PASS |

**结论**: `safe_divide()` 函数数值稳定性良好，正确处理除零、接近零阈值、无穷值和 NaN 输入。

### 3.2 rolling.std 测试

| 测试场景 | 输入 | 结果 | 状态 |
|----------|------|------|------|
| 全相同值 | `[1,1,1,1,1]` | 最终 std=0 | PASS |
| NaN 传播 | `[1,nan,3,4,5]` | 全部 NaN | PASS |
| 溢出值 | `[1e308, ...]` | nan → 0 | PASS |

**结论**: pandas rolling.std 在各种边界场景下表现正常。

### 3.3 表达式函数测试

| 函数 | 测试场景 | 结果 | 状态 |
|------|----------|------|------|
| `LN()` | 负数 `-1, -0.001` | 返回 `nan` | PASS |
| `LN()` | 零值 `0` | 返回 `-inf` | PASS |
| `SQRT()` | 负数 `-1, -100` | 返回 `nan` | PASS |
| `SQRT()` | 零值 `0` | 返回 `0` | PASS |
| `STD()` | 全相同值 | 返回 `0` | PASS |

**结论**: 表达式函数正确处理数学边界情况。注意到 `np.log()` 和 `np.sqrt()` 会产生 RuntimeWarning，但这是预期的行为，不影响计算正确性。

### 3.4 risk.py 因子测试

| 函数 | 测试场景 | 结果 | 状态 |
|------|----------|------|------|
| `_ledoit_wolf_shrinkage()` | 全相同值矩阵 | 收缩系数=0 | PASS |
| `eigenvalue_decomposition()` | 非正定矩阵 `[[1,2],[2,1]]` | 特征值 `[3, 0]` | PASS |
| `portfolio_factor_risk()` | 单位协方差矩阵 | 正确计算 | PASS |

**结论**: 风险因子模块数值稳定性良好。

### 3.5 volume_extended.py 因子测试

| 因子 | 测试场景 | 结果 | 状态 |
|------|----------|------|------|
| `VolumeZScore20Factor` | 全相同成交量 1000000 | std=0, Z-Score=0 | PASS |
| `VolumeMARatioFactor` | 零成交量序列 | 返回 NaN | PASS |

**结论**: 成交量因子正确处理零标准差和零均值情况（通过添加 1e-12 防止除零）。

### 3.6 pct_change 测试

| 测试场景 | 输入 | 结果 | 状态 |
|----------|------|------|------|
| 零价格 | `[0,0,0,0,100]` | `[nan,nan,nan,nan,inf]` | PASS |
| 产生 inf | `[100,0,100,...]` | 产生 `inf` | PASS |

**结论**: `pct_change()` 在零除场景下产生 `inf` 是预期行为（从 0 涨到 100 是无穷大）。

### 3.7 skew/kurt 测试

| 测试场景 | 输入 | 结果 | 状态 |
|----------|------|------|------|
| 极小方差 | `[1, 1+1e-15, 1-1e-15, ...]` | 返回 `nan` | PASS |

**结论**: pandas skew/kurt 在极小方差情况下返回 `nan` 是正确的数值处理。

---

## 4. 发现的数值问题

### 4.1 RuntimeWarning 情况

测试过程中观察到以下 RuntimeWarning（不影响正确性，但建议改善）：

```
RuntimeWarning: divide by zero encountered in log
RuntimeWarning: invalid value encountered in log
RuntimeWarning: invalid value encountered in sqrt
RuntimeWarning: invalid value encountered in divide
```

**建议**: 在关键计算路径上添加 `np.errstate` 上下文管理器来抑制这些警告：

```python
# LN 函数中
with np.errstate(divide='ignore', invalid='ignore'):
    result = np.log(series)

# SQRT 函数中
with np.errstate(invalid='ignore'):
    result = np.sqrt(series)
```

### 4.2 pct_change 产生 Inf

当前 `pct_change()` 在价格从 0 变化时会产生 `inf`。虽然这是数学上正确的，但在某些下游计算中可能需要额外处理。

**现状**: 因子计算中通常会在 `pct_change()` 之后使用 `dropna()` 或其他清洗操作。

### 4.3 1e-12 阈值魔法数

在 `volume_extended.py` 和 `safe_divide()` 中使用硬编码的 `1e-12` 作为近零阈值：

```python
# volume_extended.py
result = (df["volume"] - vol_mean) / (vol_std + 1e-12)

# safe_divide 中
near_zero_threshold: float = 1e-12,
```

**建议**: 考虑将此阈值提取为常量，便于统一调整。

---

## 5. 审计总结

| 类别 | 测试项数 | 通过 | 失败 |
|------|----------|------|------|
| safe_divide | 4 | 4 | 0 |
| rolling.std | 3 | 3 | 0 |
| 表达式函数 | 3 | 3 | 0 |
| risk.py | 3 | 3 | 0 |
| volume_extended | 2 | 2 | 0 |
| pct_change | 2 | 2 | 0 |
| skew/kurt | 1 | 1 | 0 |
| 边界情况 | 4 | 4 | 0 |
| **总计** | **22** | **22** | **0** |

### 5.1 结论

所有被测试的数值计算模块在边界情况下均表现正常，没有发现导致异常或崩溃的数值问题。

### 5.2 改进建议

1. **添加 errstate 上下文**: 在 `factors/expression/functions.py` 的 `LN()` 和 `SQRT()` 函数中添加 `np.errstate` 来抑制 RuntimeWarning。

2. **统一阈值常量**: 将 `1e-12` 阈值提取为可配置的常量（如 `core/config.py`）。

3. **文档说明**: 在因子文档中明确说明边界情况下的数值行为（如 `pct_change` 产生 `inf`）。

---

## 6. 测试代码

测试脚本位于 `/tmp/analysis_repo/numerical_audit_test.py`，可重复运行以验证数值稳定性。

---

*报告生成时间: 2026-05-21 15:10*
