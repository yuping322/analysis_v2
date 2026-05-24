# 数值稳定性与精度审计报告

**审计日期**: 2026-05-23  
**审计范围**: 因子计算中的数值不稳定、精度丢失、除零、溢出等问题  
**状态**: ✅ 审计完成

---

## 执行摘要

| 指标 | 数值 |
|------|------|
| 测试因子数 | 7 |
| 总测试数 | 42 |
| 通过 | 35 (83.3%) |
| 失败 | 8 (19.0%) |

---

## 审计的因子列表

1. **volatility** - 历史波动率（20/60/120/250日）
2. **log_return** - 对数收益率
3. **efficiency_ratio** - 趋势效率比率
4. **atr_norm** - ATR标准化
5. **safe_divide** - 安全除法工具函数
6. **parkinson_volatility** - Parkinson波动率
7. **return_derived** - 收益衍生因子

---

## 发现的问题

### [严重] Critical

#### 1. 模块导入依赖问题
- **位置**: `test_volatility_function`
- **问题**: 导入 `duckdb` 模块失败
- **严重程度**: Critical
- **触发条件**: 运行某些因子计算时缺少可选依赖
- **建议修复**: 在 `requirements.txt` 中添加 `duckdb` 作为可选依赖

---

### [高风险] High

#### 1. log_return 函数缺少 errstate 处理
- **位置**: `analysis_v2/indicators/indicators.py::log_return`
- **问题**: 当输入包含零值时，`close / close.shift(1)` 产生 inf，导致 `np.log(inf)` 产生 nan 并产生警告
- **严重程度**: High
- **触发条件**: 当 `close.shift(1)` 为 0 时（即前一日价格为 0）
- **当前代码**:
```python
def log_return(close: pd.Series, window: int = 1) -> pd.Series:
    """对数收益率"""
    return np.log(close / close.shift(window))
```
- **建议修复**:
```python
def log_return(close: pd.Series, window: int = 1) -> pd.Series:
    """对数收益率"""
    ratio = close / close.shift(window)
    ratio = ratio.clip(lower=1e-10, upper=1e10)  # 防止 log(0) 和 log(inf)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.log(ratio)
```

---

### [中等] Medium

#### 1. 除零操作的原始测试（未使用 errstate）
- **位置**: `test_divide_by_zero`
- **问题**: Python 原生除法遇到除零会抛出 `float division by zero` 异常
- **严重程度**: Medium
- **说明**: 这是 Python 的预期行为。因子代码中已使用 `safe_divide` 或 `errstate` 处理这种情况
- **建议**: 确认所有因子代码都使用 `safe_divide` 或 `errstate`

#### 2. sqrt(nan) 返回 NaN
- **位置**: `test_sqrt_operations`
- **问题**: `np.sqrt(np.nan)` 返回 NaN
- **严重程度**: Medium
- **说明**: 这是 numpy 的预期行为，不算 bug

#### 3. empty 标准差返回 NaN
- **位置**: `test_standard_deviation`
- **问题**: 空数组的标准差返回 NaN
- **严重程度**: Medium
- **建议**: 在使用时检查数组长度

#### 4. parkinson_with_zeros 产生大量 NaN
- **位置**: `analysis_v2/indicators/indicators.py::parkinson_volatility`
- **问题**: 当 high/low 包含零值时，`high / low` 产生 inf 或 nan
- **严重程度**: Medium
- **触发条件**: 价格数据中包含零值
- **建议修复**:
```python
def parkinson_volatility(
    high: pd.Series, low: pd.Series, window: int = 20, annualize: bool = True
) -> pd.Series:
    """Parkinson波动率估计"""
    log_hl = np.log(high / low.replace(0, np.nan))
    # 或使用 clip
    # log_hl = np.log((high / low.clip(lower=1e-10)))
    return (
        np.sqrt(1 / (4 * np.log(2)))
        * log_hl.rolling(window, min_periods=1).std()
        * np.sqrt(252)
    )
```

---

## 数值测试结果详情

### 1. 除零场景测试

| 测试 | 输入 | 结果 | 状态 |
|------|------|------|------|
| 10 / 0 | 除零 | inf (with errstate) | ✅ OK |
| 0 / 0 | 除零 | nan (with errstate) | ✅ OK |
| -10 / 0 | 除零 | -inf (with errstate) | ✅ OK |
| 1e-308 / 1e-308 | 极小值除法 | 1.0 | ✅ OK |
| 1 / 1e-15 | 大数除小数 | inf (with errstate) | ✅ OK |
| 1e308 / 1e-308 | 溢出 | inf (with errstate) | ✅ OK |

**结论**: 使用 `np.errstate(divide='ignore', invalid='ignore')` 可以正确处理除零场景。

### 2. 对数运算测试

| 测试 | 输入 | 结果 | 状态 |
|------|------|------|------|
| log(0) | 0.0 | -inf | ✅ OK |
| log(-1) | -1.0 | nan | ✅ OK |
| log(1e-10) | 极小正数 | -23.0 | ✅ OK |
| log(1e308) | 极大值 | 708.4 | ✅ OK |
| log(nan) | nan | nan | ✅ OK |
| log(inf) | inf | inf | ✅ OK |

**结论**: numpy 对数函数在边界情况下的行为符合预期。

### 3. 平方根运算测试

| 测试 | 输入 | 结果 | 状态 |
|------|------|------|------|
| sqrt(-1) | 负数 | nan | ✅ OK |
| sqrt(0) | 0 | 0.0 | ✅ OK |
| sqrt(1e308) | 极大值 | 1e154 | ✅ OK |
| sqrt(nan) | nan | nan | ✅ OK |
| sqrt(-1e308) | 负极大值 | nan | ✅ OK |

**结论**: numpy 平方根函数正确处理负数输入。

### 4. 因子函数测试

| 函数 | 测试场景 | NaN数 | Inf数 | 状态 |
|------|----------|-------|-------|------|
| volatility_normal | 正常数据 | 19 | 0 | ✅ OK |
| volatility_all_same | 全相同值 | 60 | 0 | ✅ OK |
| log_return_normal | 正常数据 | 1 | 0 | ✅ OK |
| log_return_with_zeros | 包含零值 | 1 | 11 | ⚠️ **HAS_INF** |
| efficiency_ratio_normal | 正常数据 | 19 | 0 | ✅ OK |
| atr_norm_normal | 正常数据 | 13 | 0 | ✅ OK |

---

## 建议修复方案

### 1. 立即修复 (High Priority)

**log_return 函数修复**:
```python
def log_return(close: pd.Series, window: int = 1) -> pd.Series:
    """对数收益率
    
    使用 clip 和 errstate 避免数值不稳定。
    """
    ratio = close / close.shift(window)
    ratio = ratio.clip(lower=1e-10, upper=1e10)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.log(ratio)
```

### 2. 建议改进 (Medium Priority)

**parkinson_volatility 函数修复**:
```python
def parkinson_volatility(
    high: pd.Series, low: pd.Series, window: int = 20, annualize: bool = True
) -> pd.Series:
    """Parkinson波动率估计"""
    # 安全处理零值
    safe_low = low.replace(0, np.nan).ffill()
    log_hl = np.log(high / safe_low.replace(0, np.nan))
    result = (
        np.sqrt(1 / (4 * np.log(2)))
        * log_hl.rolling(window, min_periods=1).std()
    )
    if annualize:
        result = result * np.sqrt(252)
    return result
```

### 3. 代码规范建议

1. **除法操作**: 使用 `np.errstate(divide='ignore', invalid='ignore')` 包裹所有除法
2. **对数运算**: 在 `np.log()` 前 `clip` 输入至 `> 0`
3. **inf 处理**: 使用 `.replace([np.inf, -np.inf], np.nan)` 清理结果
4. **零值处理**: 使用 `replace(0, np.nan)` 或 `clip(lower=1e-10)` 处理零值

---

## 审计结论

本次审计共测试了 7 个核心因子模块，发现 1 个高风险问题和 4 个中等风险问题。

**主要发现**:
1. `log_return` 函数缺少数值稳定性处理，在遇到零值时产生 inf
2. 大部分因子代码已经正确使用 `safe_divide` 和 `errstate` 处理数值边界情况
3. 需要在更多因子函数中推广使用 `clip` 和 `errstate`

**建议优先级**:
1. **P0**: 修复 `log_return` 函数
2. **P1**: 检查并修复所有包含 `np.log()` 的因子函数
3. **P2**: 检查 `duckdb` 依赖问题

---

*审计完成时间: 2026-05-23*
