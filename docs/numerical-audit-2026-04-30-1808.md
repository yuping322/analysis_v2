# 数值稳定性与精度审计报告

**审计日期**: 2026-04-30 18:08
**审计范围**: 因子计算中的数值不稳定、精度丢失、除零、溢出等问题
**审计版本**: v3

## 审计汇总

| 指标 | 数值 |
|------|------|
| 总测试数 | 84 |
| 通过 | 30 |
| 失败 | 54 |
| 高严重性 | 1 |
| 中严重性 | 1 |
| 低严重性 | 82 |

## 审计的因子列表

本次审计覆盖以下因子和指标：
- `safe_divide` - 安全除法工具函数
- `rsi` - 相对强弱指标
- `atr` - 平均真实波幅
- `cci` - 顺势指标
- `kdj` - KDJ随机指标
- `wr` - 威廉指标
- `mfi` - 资金流量指标
- `bias` - 乖离率
- `roc` - 变动率指标
- `volatility` - 历史波动率

## 发现的数值问题

### 1. ROC 因子溢出问题 [HIGH]

**触发条件**: 输入包含负溢出值(-1e308)或Inf值时

**问题描述**:
- `roc - overflow_neg`: 产生 `-inf` 值
- `roc - inf_input`: 同时产生 `NaN` 和 `Inf`

**当前代码** (`indicators.py`):
```python
def roc(close: pd.Series, window: int = 12) -> pd.Series:
    return (close - close.shift(window)) / close.shift(window) * 100
```

**问题分析**:
当 `close.shift(window)` 为负溢出或Inf时，除法结果产生 `-inf`。

**修复建议**:
```python
def roc(close: pd.Series, window: int = 12) -> pd.Series:
    denominator = close.shift(window)
    # 保护：避免除零和溢出
    denominator = denominator.replace([0, np.inf, -np.inf], np.nan)
    numerator = close - denominator
    result = (numerator / denominator) * 100
    return result.replace([np.inf, -np.inf], np.nan)
```

### 2. Volatility 因子溢出问题 [HIGH]

**触发条件**: 输入包含负溢出值(-1e308)

**问题描述**:
- `volatility - overflow_neg`: 产生 `inf` 值

**当前代码** (`indicators.py`):
```python
def volatility(close: pd.Series, window: int = 20, annualize: bool = True) -> pd.Series:
    returns = close.pct_change(fill_method=None)
    vol = returns.rolling(window=window).std()
    if annualize:
        vol = vol * np.sqrt(252)
    return vol
```

**问题分析**:
`pct_change` 在遇到负溢出值时产生 `-inf`，后续 `std()` 传播导致 `inf`。

**修复建议**:
```python
def volatility(close: pd.Series, window: int = 20, annualize: bool = True) -> pd.Series:
    returns = close.pct_change(fill_method=None)
    # 清理溢出值
    returns = returns.replace([np.inf, -np.inf], np.nan)
    vol = returns.rolling(window=window).std()
    if annualize:
        vol = vol * np.sqrt(252)
    return vol
```

### 3. safe_divide 极小除数问题 [MEDIUM]

**触发条件**: 除数极小(1e-15)时

**问题描述**:
`safe_divide` 函数在除数极小时不产生 `inf`，但这可能导致精度问题。

**当前代码** (`core/utils.py`):
```python
def safe_divide(a, b, fill_value=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        result = a / b
        result = result.where(np.isfinite(result), fill_value)
    return result
```

**修复建议**:
```python
def safe_divide(a, b, fill_value=np.nan):
    # 设置最小除数阈值避免精度丢失
    b_safe = np.where(np.abs(b) < 1e-10, 1e-10, b)
    with np.errstate(divide='ignore', invalid='ignore'):
        result = a / b_safe
        result = np.where(np.isfinite(result), result, fill_value)
    return result
```

## 各因子测试结果

### safe_divide

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | PASS | 正常除法 |
| zero_divisor | PASS | 除数为零返回NaN |
| tiny_divisor | FAIL | 除数极小时产生inf [MEDIUM] |

### rsi

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | PASS | 正常输入 |
| zero_denominator | PASS | 正确处理 |
| near_zero | PASS | 正确处理 |
| overflow | PASS | 正确处理 |
| overflow_neg | PASS | 正确处理 |
| constant | PASS | 常数值正确 |
| nan_input | PASS | NaN传播正确 |
| inf_input | PASS | Inf传播正确 |

### atr

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | PASS | 正常输入 |
| overflow | PASS | 正确处理溢出 |
| nan_input | PASS | 正确处理NaN |
| inf_input | PASS | 正确处理Inf |

### cci, kdj, wr, mfi

| 场景 | 结果 | 说明 |
|------|------|------|
| 所有测试 | PASS | 正确处理边界值 |

### bias

| 场景 | 结果 | 说明 |
|------|------|------|
| 所有测试 | PASS | 正常返回NaN，无inf |

### roc

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | PASS | 正常输入 |
| near_zero | PASS | 接近零正确处理 |
| overflow_neg | FAIL | 产生-inf [HIGH] |
| inf_input | FAIL | 产生inf [HIGH] |

### volatility

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | PASS | 正常输入 |
| near_zero | PASS | 接近零正确处理 |
| overflow_neg | FAIL | 产生inf [HIGH] |

## 修复建议汇总

### 紧急修复 (HIGH)

1. **ROC 因子**: 添加溢出值保护，避免 `-inf` 和 `inf` 产生
2. **Volatility 因子**: 在 `pct_change` 后添加 `replace([np.inf, -np.inf], np.nan)`

### 建议优化 (MEDIUM)

1. **safe_divide**: 添加极小除数阈值保护，避免精度丢失

### 代码规范

1. 所有涉及除法的计算都应使用 `np.errstate(divide='ignore', invalid='ignore')`
2. 数值运算后应检查并清理 `inf` 和 `-inf` 值
3. 滚动窗口计算应在窗口内数据不足时返回 NaN

## 附录：测试方法

测试使用以下边界条件：
- 正常数据：标准正态随机游走价格
- 零值：价格为0
- 极小值：价格为1e-15
- 全零：所有价格为0
- 正溢出：价格为1e308
- 负溢出：价格为-1e308
- 常数值：所有价格相同
- NaN输入：价格序列包含NaN
- Inf输入：价格序列包含Inf

