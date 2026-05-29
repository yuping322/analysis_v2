# 数值稳定性与精度审计报告

**执行时间**: 2026-05-28 17:00  
**审计范围**: indicators.py, volatility_extended.py, risk.py, core/utils.py  
**测试用例数**: 21

---

## 审计概要

| 指标 | 数量 | 占比 |
|------|------|------|
| 总测试数 | 21 | 100% |
| 通过 (PASS) | 18 | 85.7% |
| 警告 (WARN) | 3 | 14.3% |
| 失败 (FAIL) | 0 | 0% |

---

## 测试结果详情

### ✅ 通过的测试

| 测试名称 | 描述 | 结果 |
|----------|------|------|
| 除零 | safe_divide 处理除数为零 | 正常返回 fill_value |
| 近零除数 | safe_divide 处理近零除数 | 正常返回 fill_value |
| log(零) | 对零值取对数 | clip 后正常计算 |
| 波动率基础 | 基础波动率计算 | 正常返回年化波动率 |
| 波动率常数 | 常数输入的波动率 | 返回零 (正确) |
| RSI 基础 | 基础 RSI 计算 | 正常返回 0-100 |
| RSI 全上升 | 全上升序列 | 返回 100 (正确) |
| RSI 全下降 | 全下降序列 | 返回 0 (正确) |
| std 基础 | 基础标准差计算 | 正常 |
| std 常数 | 常数输入的标准差 | 返回 0 (正确) |
| MA 基础 | 基础移动平均 | 正常 |
| WMA 基础 | 基础加权移动平均 | 正常 (有 inf 替换) |
| ATR 基础 | 基础 ATR 计算 | 正常 |
| ATR 含零 | High 包含零值 | 正常处理 |
| ATR 极小值 | 极小数值输入 (1e-300) | 正常处理 |
| log 基础 | 基础对数运算 | 正常 |
| sqrt 基础 | 基础平方根 | 正常 |
| sqrt 负数 | 负数平方根 | 取 abs 后正常 |

### ⚠️ 警告的测试

| 测试名称 | 问题描述 | 严重程度 | 建议 |
|----------|----------|----------|------|
| MA 含inf | 窗口内出现 inf 值时产生 20 个 inf 输出 | 中 | 使用 `np.where(np.isfinite(x), x, 0)` 清理输入 |
| exp 基础 | exp(700+) 产生溢出警告 | 低 | 使用 `np.errstate(over='ignore')` 抑制警告 |
| exp 溢出 | exp(900) 直接产生 inf | 低 | 预期行为，无需修改 |

---

## 发现的问题

### 1. 移动平均 (ma) 函数 - inf 传播问题

**文件**: `analysis_v2/indicators/indicators.py`

**问题描述**:  
当输入序列中包含 `inf` 值时，`rolling().mean()` 会将 inf 传播到输出。

**触发条件**:  
```python
data = np.linspace(1, 100, 100)
data[50] = np.inf  # 窗口包含 inf 时产生 inf 输出
ma(data, 20)  # 产生 20 个 inf
```

**影响**: 可能导致后续计算产生 NaN 或 inf级联传播

**建议修复**:
```python
def ma(series: pd.Series, window: int) -> pd.Series:
    series = series.replace([np.inf, -np.inf], np.nan)
    return series.rolling(window=window).mean()
```

---

### 2. 指数运算 (exp) - 溢出警告

**问题描述**:  
当输入值超过约 709 时，`np.exp()` 会产生 RuntimeWarning 并返回 inf。

**触发条件**:  
```python
np.exp(np.array([700, 710, 720]))  # 产生 overflow 警告
```

**影响**: 
- 产生 RuntimeWarning，污染日志
- 返回 inf，后续除法可能产生 NaN

**建议修复**:
```python
with np.errstate(over='ignore'):
    result = np.exp(x)
```

---

## 代码审查发现

### 良好的数值处理实践

1. **safe_divide 函数** (`core/utils.py`):
   - 使用 `np.errstate(divide='ignore', invalid='ignore')` 抑制警告
   - 使用阈值 1e-12 识别近零
   - 使用 `np.where(np.isfinite(result), result, fill_value)` 处理 inf

2. **volatility 函数** (`indicators/indicators.py`):
   - 在计算收益前使用 `replace([np.inf, -np.inf], np.nan)` 清理输入
   - 使用 `fill_method=None` 避免填充

3. **ATR 计算** (`indicators/indicators.py`):
   - 使用 `np.maximum` 处理多条件比较
   - 指数平滑方式天然避免除零

4. **WMA 函数** (`indicators/indicators.py`):
   - 使用 `replace([np.inf, -np.inf], np.nan)` 清理输入，避免 `np.dot(inf, -inf)` 产生 NaN

### 需要关注的代码模式

1. **rolling().std()** 在全相同值时返回 0，而非 NaN（pandas 行为）
2. **np.log(0)** 产生 `-inf`，需使用 clip 或 errstate 处理
3. **numpy 广播操作** 可能产生意外形状，需注意维度匹配

---

## 风险评估

| 风险类型 | 严重程度 | 发生概率 | 影响范围 |
|----------|----------|----------|----------|
| inf 传播 | 中 | 低 | ma 函数输入含 inf 时 |
| exp 溢出 | 低 | 低 | macro_beta 等使用 exp 的因子 |
| 除零 | 低 | 中 | 财务因子（分母可能为 0） |
| 精度损失 | 低 | 低 | 跨平台比较时可能存在浮点差异 |

---

## 建议

### 短期（立即实施）

1. 在 `ma()` 函数中添加 inf 清理
2. 在 `wma()` 函数中确认已有 inf 清理逻辑
3. 在 exp 相关运算中使用 `np.errstate(over='ignore')`

### 中期（下一版本）

1. 建立数值边界测试套件
2. 在 CI 中集成数值稳定性检查
3. 文档化各函数的数值边界条件

### 长期

1. 使用 numba/numpy 的 `@njit` 编译优化数值计算
2. 考虑使用 `decimal` 模块进行高精度计算（金融场景）
3. 建立数值稳定性监控面板

---

## 附录：测试用例详情

```
测试文件: /tmp/audit_test/numerical_test.py
执行命令: python numerical_test.py
Python 版本: 3.10+
NumPy 版本: 1.24+
```

### 测试覆盖的函数

- core.utils: safe_divide
- indicators: ma, wma, volatility, rsi, atr, sqrt, exp, log
- 数值操作: std, rolling mean, clipping

---

*报告生成时间: 2026-05-28 17:00*
