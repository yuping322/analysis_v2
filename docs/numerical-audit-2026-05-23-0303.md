# 数值稳定性与精度审计报告

**审计时间**: 2026-05-23 03:03  
**审计范围**: 技术指标模块 (analysis_v2/indicators/indicators.py)

---

## 审计概要

| 指标 | 数值 |
|------|------|
| 总测试数 | 140 |
| 通过 | 126 (90%) |
| 失败 | 10 (7%) |
| 警告 | 4 (3%) |

---

## 高严重性问题 (需立即修复)

### 1. sortino_ratio - 产生意外 inf 值

**文件**: `analysis_v2/indicators/indicators.py`  
**位置**: `sortino_ratio` 函数  
**严重性**: HIGH

**问题描述**:  
当输入数据包含 NaN 或全为正收益时，`sortino_ratio` 函数返回 `inf` 值。

**触发条件**:
- 场景 `normal`: 有 NaN 传播导致出现 inf
- 场景 `nan`: 输入含 NaN 时产生 inf

**根因分析**:  
函数中使用 `np.where(mean_ret > 0, np.inf, 0.0)` 填充无下行风险的情况，但当存在 NaN 时逻辑可能产生意外 inf。

```python
# 当前代码
fill_no_downside = pd.Series(
    np.where(mean_ret > 0, np.inf, 0.0), index=mean_ret.index, dtype=float
)
ratio = ratio.where(neg_count > 0, fill_no_downside)
```

**建议修复**:
```python
# 使用 np.where 时加入 errstate 上下文
with np.errstate(divide='ignore', invalid='ignore'):
    ratio = mean_ret / dd
    # 处理无下行风险情况
    ratio = ratio.where(
        (neg_count > 0) & dd.notna() & mean_ret.notna(),
        other=np.nan  # 改用 nan 替代 inf
    )
```

---

### 2. roc - inf 传播问题

**文件**: `analysis_v2/indicators/indicators.py`  
**位置**: `roc` 函数  
**严重性**: HIGH

**问题描述**:  
当输入包含 `inf` 时，`roc` 函数未能正确处理，导致 inf 传播到输出。

**触发条件**:
- 场景 `inf`: 输入含 inf 时输出包含 inf

**根因分析**:  
`roc` 函数中直接使用 `np.where(close_shifted == 0, np.nan, ...)` 检查，但未检查 inf。

```python
# 当前代码
close_shifted = close.shift(window)
roc_value = np.where(
    close_shifted == 0, np.nan, (close - close_shifted) / close_shifted * 100
)
```

**建议修复**:
```python
# 添加 inf 检查
close_shifted = close.shift(window)
with np.errstate(divide='ignore', invalid='ignore'):
    roc_value = np.where(
        (close_shifted == 0) | np.isinf(close_shifted) | np.isinf(close),
        np.nan,
        (close - close_shifted) / close_shifted * 100
    )
```

---

### 3. bias - 缺少 window 参数处理

**文件**: `analysis_v2/indicators/indicators.py`  
**位置**: `bias` 函数  
**严重性**: HIGH

**问题描述**:  
`bias` 函数的测试因缺少必需参数 `window` 而全部失败。

**触发条件**:  
所有调用场景均触发 `TypeError: bias() missing 1 required positional argument: 'window'`

**根因分析**:  
`bias` 函数定义需要 `window` 参数，但调用时未提供。

**建议修复**:  
为 `bias` 添加默认值或在使用测试时正确传递参数。

---

## 中等严重性问题 (建议修复)

### 1. wr - 近零输入产生极大值

**文件**: `analysis_v2/indicators/indicators.py`  
**位置**: `wr` 函数  
**严重性**: MEDIUM

**问题描述**:  
当 `high` 和 `low` 接近零时（如 `1e-15` 量级），`wr` 函数产生极大值（如 `-5e17`）。

**触发条件**:
- 场景 `near_zero`: high=1e-15, low=1e-16

**根因分析**:  
当 `high_n - low_n` 接近零而 `high_n - close` 不接近零时，除法产生极大值。

```python
# 当前代码
denom = high_n - low_n
wr_value = np.where(denom == 0, np.nan, (high_n - close) / denom * -100)
```

**建议修复**:
```python
# 添加接近零的检查
denom = high_n - low_n
with np.errstate(divide='ignore', invalid='ignore'):
    wr_value = np.where(
        np.abs(denom) < 1e-12, np.nan, (high_n - close) / denom * -100
    )
```

---

### 2. close_open_ratio / high_low_ratio - 近零除法未产生 NaN

**文件**: `analysis_v2/indicators/indicators.py`  
**位置**: `close_open_ratio`, `high_low_ratio` 函数  
**严重性**: MEDIUM

**问题描述**:  
当分母接近零（如 `1e-16`）时，比率产生极大值（如 `1e10`）而非 NaN。

**触发条件**:
- `close_open_ratio.near_zero`: 产生 `1.01e10`
- `high_low_ratio.near_zero`: 产生 `2.0` (正确但值得注意)

**根因分析**:  
未对接近零的分母进行阈值检查。

**建议修复**:
```python
def close_open_ratio(close: pd.Series, open_: pd.Series) -> pd.Series:
    """收开比"""
    return (close / open_.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    # 建议添加接近零检查
    # open_safe = open_.where(np.abs(open_) > 1e-12, np.nan)
    # return (close / open_safe).replace([np.inf, -np.inf], np.nan)
```

---

## 已正确处理的场景

以下函数在所有测试场景中表现良好：

| 函数 | 说明 |
|------|------|
| `volatility` | 全零返回 NaN，溢出返回 0 |
| `rsi` | 全零返回 50（中性），溢出返回 50 |
| `kdj` | 所有场景均正常返回 tuple |
| `cci` | 正确处理除零和 NaN |
| `atr` | 全零返回 0，溢出产生极大值但可追踪 |
| `parkinson_volatility` | 所有场景正确处理 |
| `garman_klass_volatility` | 所有场景正确处理 |
| `downside_risk` | 正确返回 0 表示无下行风险 |
| `var_95` | 全零返回 NaN |
| `atr_norm` | 正确标准化 |
| `variance` | 全零返回 0 |
| `skewness` / `kurtosis` | 全零返回预期值 |
| `efficiency_ratio` | 正确处理边界 |

---

## 审计因子列表

本次审计覆盖以下技术指标（按类别分组）：

### 波动率类
- `volatility`, `parkinson_volatility`, `garman_klass_volatility`
- `downside_risk`, `var_95`, `sortino_ratio`, `atr_norm`
- `variance`, `skewness`, `kurtosis`

### 趋势动量类
- `rsi`, `kdj`, `wr`, `cci`, `macd`, `atr`, `kama`
- `roc`, `bias`, `efficiency_ratio`

### 比率类
- `high_low_ratio`, `close_open_ratio`

---

## 修复优先级建议

| 优先级 | 问题 | 影响 |
|--------|------|------|
| P0 | `sortino_ratio` inf 问题 | 数据污染、计算错误 |
| P0 | `roc` inf 传播 | 数据污染 |
| P1 | `wr` 近零除法 | 极端值异常 |
| P1 | `close_open_ratio` 近零处理 | 极端值异常 |
| P2 | `bias` 参数问题 | 测试问题（不影响生产） |

---

## 审计方法

本次审计使用以下测试场景：
- **正常数据**: 常规数值范围 (90-110)
- **全零数据**: 分母为 0 的边界情况
- **近零数据**: 1e-15 量级的接近零值
- **溢出数据**: 1e308 的浮点溢出边界
- **含 NaN 数据**: 部分数据缺失
- **含 Inf 数据**: 包含正负无穷
- **常数数据**: 全为同一值的输入

验证标准：
- 不应抛出未捕获的异常
- NaN 应合理传播或明确处理
- 不应产生意外的 inf
- 精度损失应在可接受范围内 (相对误差 < 1e-10)

---

*报告生成时间: 2026-05-23 03:03*
