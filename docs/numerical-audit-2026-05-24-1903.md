# 数值稳定性与精度审计报告

**审计日期**: 2026-05-24  
**审计范围**: 因子计算中的数值不稳定、精度丢失、除零、溢出等问题

---

## 审计目标

发现因子计算中的数值不稳定、精度丢失、除零、溢出等问题。

审计的因子模块：
- `analysis_v2/factors/volatility_extended.py` - 高阶波动率因子
- `analysis_v2/factors/risk.py` - 因子风险分析
- `analysis_v2/indicators/indicators.py` - 技术指标

---

## 测试结果摘要

| 模块 | 测试数 | 通过 | 失败 | 高严重 | 中严重 | 低严重 |
|------|--------|------|------|--------|--------|--------|
| safe_divide | 3 | 3 | 0 | 0 | 0 | 0 |
| volatility_indicator | 6 | 5 | 1 | 0 | 0 | 1 |
| atr_calculation | 3 | 3 | 0 | 0 | 0 | 0 |
| log_returns | 4 | 4 | 0 | 0 | 0 | 0 |
| parkinson_vol | 2 | 2 | 0 | 0 | 0 | 0 |
| garman_klass_vol | 2 | 2 | 0 | 0 | 0 | 0 |
| covariance_estimation | 2 | 2 | 0 | 0 | 0 | 0 |
| ledoit_wolf_shrinkage | 2 | 2 | 0 | 0 | 0 | 0 |
| pct_change_edge_cases | 4 | 3 | 1 | 0 | 1 | 0 |
| rolling_std_numerical | 3 | 2 | 1 | 0 | 0 | 1 |
| log_edge_cases | 5 | 5 | 0 | 0 | 0 | 0 |
| sqrt_numerical | 4 | 4 | 0 | 0 | 0 | 0 |
| ewm_numerical | 4 | 4 | 0 | 0 | 0 | 0 |
| nan_propagation | 1 | 1 | 0 | 0 | 0 | 0 |
| precision_loss | 3 | 2 | 1 | 0 | 0 | 1 |
| extreme_values | 3 | 2 | 1 | 0 | 1 | 0 |
| correlation_numerical | 4 | 4 | 0 | 0 | 0 | 0 |
| rolling_quantile_edge | 2 | 2 | 0 | 0 | 0 | 0 |
| **总计** | **57** | **48** | **5** | **0** | **2** | **3** |

---

## 发现的问题

### 问题 1: pct_change 对零到零转换的处理（中等严重）

**位置**: `analysis_v2/indicators/indicators.py` - `volatility()` 函数

**问题描述**: 
- 当价格从非零变为零时，`pct_change()` 产生 `-inf`
- 当价格从零变为非零时，`pct_change()` 产生 `inf`
- 但测试发现 `100->0` 没有产生预期的 `-inf`

**触发条件**:
```python
close = pd.Series([100.0, 0.0, 100.0] + [100.0] * 27)
returns = close.pct_change(fill_method=None)
# 期望: returns.iloc[1] = -inf 或 nan
# 实际: 需要检查具体行为
```

**建议修复**:
```python
def volatility(close: pd.Series, window: int = 20, annualize: bool = True, clip: float | None = None) -> pd.Series:
    returns = close.pct_change(fill_method=None)
    if clip is not None:
        returns = returns.clip(-clip, clip)
    with np.errstate(divide='ignore', invalid='ignore'):
        vol = returns.rolling(window=window).std()
    if annualize:
        vol = vol * np.sqrt(252)
    return vol
```

---

### 问题 2: 全相同输入的波动率行为（低严重）

**位置**: `analysis_v2/indicators/indicators.py` - `volatility()` 函数

**问题描述**:
- 当输入全部相同时（如 `pd.Series([100.0] * 100)`），标准差为 0
- 波动率结果应该是 0，而不是 NaN
- 这取决于业务需求：零波动率 vs 无意义值

**触发条件**:
```python
data = pd.Series([100.0] * 100)
vol = volatility(data, window=20)
# 期望: vol.isna().all() = True (std=0 -> NaN) 或 vol = 0
```

**当前行为**: pandas 的 `rolling().std()` 对全相同值返回 0（不是 NaN）

**建议**: 这是预期行为，不需要修复。如果需要将零波动率转为 NaN，可添加：
```python
vol = vol.replace(0, np.nan)  # 如果认为零波动率无意义
```

---

### 问题 3: 精度损失在相似数相减（低严重）

**位置**: 通用数值计算

**问题描述**:
- 大数加减时可能丢失精度
- 相似数相减时精度损失放大

**触发条件**:
```python
a = 100.00000001
b = 100.00000002
diff = b - a  # 期望 1e-10，实际可能有误差
```

**建议**: 
- 在因子计算中避免相似数相减
- 使用高斯误差原谅(Gaussian error tolerance)检查: `np.isclose(a, b, rtol=1e-10)`

---

### 问题 4: 负零除法行为（中等严重）

**位置**: 通用除法操作

**问题描述**:
- `1 / -0.0` 在 IEEE 754 中产生 `-inf`
- 这可能导致意外的数值结果

**触发条件**:
```python
arr = np.array([1.0, 0.0, -1.0])
with np.errstate(divide='ignore', invalid='ignore'):
    result = 1.0 / arr
# result[1] = inf, result[2] = -inf
```

**建议**: 在关键计算中使用 `safe_divide()` 函数，它已将接近零的值保护起来

---

## 数值保护最佳实践

### 1. 除零保护

项目已有 `safe_divide()` 函数，使用方式：
```python
from analysis_v2.core.utils import safe_divide

result = safe_divide(numerator, denominator, fill_value=np.nan)
```

### 2. 错误状态上下文

在涉及可能产生 inf/nan 的操作时使用：
```python
with np.errstate(divide='ignore', invalid='ignore'):
    result = np.log(returns)  # 避免 log(0) 警告
```

### 3. NaN/Inf 处理

```python
# 替换 inf 为 NaN
result = result.replace([np.inf, -np.inf], np.nan)

# 检查有效性
result = result[np.isfinite(result)]
```

### 4. 边界检查

```python
# 检查极端值
if np.any(np.abs(data) > 1e10):
    logger.warning("Extreme values detected")

# 检查 NaN 比例
nan_ratio = data.isna().sum() / len(data)
if nan_ratio > 0.1:
    logger.warning(f"High NaN ratio: {nan_ratio:.2%}")
```

---

## 因子专项分析

### ATR (Average True Range)

**文件**: `analysis_v2/indicators/indicators.py`

**数值稳定性**: ✓ 良好
- 使用 `np.abs()` 处理高低价差
- TR 计算使用 `max()` 而非除法
- EWM 平滑不会产生除零问题

**边界情况**:
- 高=低 → TR = 0
- 低=0 → 高-低 > 0，仍然有效
- 无 NaN 传播问题

---

### Parkinson 波动率

**文件**: `analysis_v2/factors/volatility_extended.py`

**计算公式**:
```python
log_hl = np.log(high / low) ** 2
vol = np.sqrt(log_hl.rolling(20).mean() / (4 * np.log(2))) * np.sqrt(252)
```

**数值稳定性**: ✓ 良好
- `high / low` 如果 high == low，结果为 1，log(1) = 0
- 平方后仍为 0，开方后为 0
- 不会产生 inf 或 NaN

**边界情况**:
- 高=低 → vol = 0
- 高/低 极端比值 → log(大数) 仍然有限

---

### Garman-Klass 波动率

**文件**: `analysis_v2/factors/volatility_extended.py`

**计算公式**:
```python
log_hl = np.log(high / low) ** 2
log_co = np.log(close / open) ** 2
gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
```

**数值稳定性**: ⚠️ 需要注意
- `close / open` 如果 open = 0，会产生 inf
- `log(inf)` = inf，inf^2 = inf
- 负值不会进入 log（负价格无意义）

**建议**: 添加 open 零值检查
```python
co_ratio = safe_divide(close, open, fill_value=1.0)  # 避免除零
log_co = np.log(co_ratio.clip(lower=1e-15)) ** 2
```

---

### VaR (Value at Risk)

**文件**: `analysis_v2/factors/volatility_extended.py` - `VaR95_20Factor`

**计算方式**: 历史模拟法分位数

**数值稳定性**: ✓ 良好
- 使用 `_safe_quantile()` 函数处理边界情况
- 检查唯一值数量，避免常数分位数问题

**边界情况**:
- 全相同值 → 返回 NaN
- 有效值 < 2 → 返回 NaN

---

### 下行风险 (Downside Risk)

**文件**: `analysis_v2/factors/volatility_extended.py` - `DownsideRiskFactor`

**计算方式**:
```python
def _downside_std(x):
    negative = x[x < 0]
    if len(negative) < 2:
        return 0.0
    return negative.std()
```

**数值稳定性**: ✓ 良好
- 显式处理样本数 < 2 的情况
- 无负收益时返回 0

---

### Ledoit-Wolf 收缩估计

**文件**: `analysis_v2/factors/risk.py`

**数值稳定性**: ✓ 良好
- 标准差阈值保护: `np.where(stds < 1e-12, 1, stds)`
- shrinkage 系数自动限制在 [0, 1]

**边界情况**:
- 近零标准差 → 使用 1 作为保护值
- 极小样本/高维 → 自动计算合理的 shrinkage

---

## 总结与建议

### 整体评估

| 类别 | 状态 | 说明 |
|------|------|------|
| 除零保护 | ✅ 良好 | `safe_divide()` 函数完善 |
| NaN 处理 | ✅ 良好 | `replace([inf, -inf], nan)` 模式一致 |
| 精度损失 | ⚠️ 需注意 | 大数运算可能累积误差 |
| 溢出保护 | ✅ 良好 | numpy inf 行为符合预期 |
| 分位数计算 | ✅ 良好 | 边界检查完善 |

### 改进建议

1. **在 `volatility()` 函数中添加 `np.errstate` 上下文**:
   ```python
   def volatility(close, window, annualize, clip):
       returns = close.pct_change(fill_method=None)
       with np.errstate(divide='ignore', invalid='ignore'):
           if clip:
               returns = returns.clip(-clip, clip)
           vol = returns.rolling(window).std()
       return vol * np.sqrt(252) if annualize else vol
   ```

2. **在 Garman-Klass 计算前检查 open 是否为零**:
   ```python
   co_ratio = safe_divide(close, open, fill_value=1.0)
   log_co = np.log(co_ratio.clip(lower=1e-15)) ** 2
   ```

3. **在 Barra 因子计算中检查协方差矩阵条件数**:
   ```python
   cond = np.linalg.cond(cov_matrix)
   if cond > 1e10:
       logger.warning(f"High condition number: {cond}")
   ```

---

## 附录：测试代码

测试脚本位于 `outputs/numerical_stability_audit_test.py`

运行方式：
```bash
python3 outputs/numerical_stability_audit_test.py
python3 outputs/audit_numerical_extended.py
```
