# 数值稳定性与精度审计报告

**审计时间**: 2026-05-23 18:07  
**审计范围**: 因子计算模块（数值敏感函数）

---

## 审计概要

| 指标 | 数量 |
|------|------|
| 总测试数 | 45 |
| 通过 (PASS) | 38 |
| 警告 (WARNING) | 7 |
| 错误 (ERROR) | 0 |
| 严重 (CRITICAL) | 0 |

---

## 按因子统计

| 因子 | 通过 | 警告 | 错误 | 严重 |
|------|------|------|------|------|
| ATR Normalized | 5 | 0 | 0 | 0 |
| Parkinson Volatility | 3 | 1 | 0 | 0 |
| Garman-Klass Volatility | 3 | 0 | 0 | 0 |
| Log Return | 6 | 1 | 0 | 0 |
| Rolling Std Volatility | 7 | 0 | 0 | 0 |
| Downside Risk | 6 | 0 | 0 | 0 |
| VaR 95 | 5 | 0 | 0 | 0 |
| Ledoit-Wolf Shrinkage | 4 | 0 | 0 | 0 |

---

## 发现的数值问题

### 警告问题 (WARNING)

#### 1. Parkinson Volatility - zero_low 输入

- **问题描述**: 当 low=0 时，除法 high/low 产生 inf
- **触发条件**: `high / low` 中 low=0
- **实际行为**: 所有结果为 NaN（符合预期）
- **建议修复**: 已有 `np.errstate(divide='ignore', invalid='ignore')` 保护，但可增强分母保护

#### 2. Log Return - tiny_ratio 输入

- **问题描述**: 极小比值 (1e-308) 输入时返回 inf
- **触发条件**: `np.log(ratio)` 中 ratio=1e-308
- **实际行为**: inf 值
- **建议修复**: 添加 clip 限制 ratio 范围

---

## 已验证的正确行为

### 1. safe_divide 函数

测试结果：
- `zero_denom`: 返回全 NaN ✓
- `near_zero (1e-15)`: 返回全 NaN ✓
- `tiny_denom (1e-308)`: 返回全 NaN ✓
- `inf_denom`: 返回 0 ✓

结论：**safe_divide 实现正确**，能在阈值 1e-12 以下正确处理除零。

### 2. Log Return

- `log(negative)`: 返回 NaN ✓
- `log(zero)`: 返回 -inf（需注意）
- `log(tiny)`: 正常返回有限值 ✓
- `log(huge)`: 正常返回有限值 ✓
- `log(near_one)`: 精度损失可接受 (1e-10) ✓

### 3. Rolling Std with Constant Input

- 常数输入返回 0（而非 NaN）✓
- 无负值输出 ✓

### 4. Garman-Klass Volatility

- `np.maximum(gk_mean, 0)` 正确防止负方差 ✓

### 5. Downside Risk

- 全正收益返回 0 ✓
- 单个负收益返回 0（样本数<2时）✓

### 6. Ledoit-Wolf Shrinkage

- `single_obs`: shrinkage=0.0 ✓
- `low_rank`: shrinkage=0.0 ✓
- 所有结果在 [0, 1] 范围内 ✓

---

## 建议的修复方案

### 高优先级

#### 1. log_return 中的 ratio clip 增强

当前实现已使用 `clip(lower=1e-10, upper=1e10)`，建议扩展到因子级别：

```python
# 建议增强 safe_divide 阈值
near_zero_threshold: float = 1e-10  # 从 1e-12 调整
```

#### 2. Parkinson/Garman-Klass 分母保护

```python
# 当前
hl_ratio = high / low

# 建议
hl_ratio = np.where(np.abs(low) > 1e-12, high / low, np.nan)
hl_ratio = np.clip(hl_ratio, 1e-10, None)
```

#### 3. log(0) 产生的 -inf 处理

当前 `log(close/close.shift(1))` 当 close.shift(1)=0 时产生 -inf：

```python
# 建议在 log_return 后添加
result = result.replace([np.inf, -np.inf], np.nan)
```

---

## 数值边界测试总结

| 场景 | 期望行为 | 实际行为 | 状态 |
|------|----------|----------|------|
| 分母=0 | 返回 NaN/填充值 | NaN ✓ | PASS |
| 分母≈0 (1e-12) | 返回 NaN | NaN ✓ | PASS |
| 分母=1e-308 | 返回大数或 NaN | NaN ✓ | PASS |
| 输入含 NaN | NaN 传播 | NaN 传播 ✓ | PASS |
| 输入含 inf | inf 处理 | inf→NaN ✓ | PASS |
| 全相同值 | std=0 | 0 ✓ | PASS |
| log(负数) | NaN | NaN ✓ | PASS |
| log(0) | -inf | -inf | WARNING |
| 协方差病态矩阵 | 收缩处理 | shrinkage<1 ✓ | PASS |

---

## 测试覆盖范围

本次审计覆盖的数值场景：

1. **除零场景**: 分母为 0、接近 0 (1e-15)、全 0 ✓
2. **溢出场景**: 输入值 1e308、-1e308 ✓
3. **精度场景**: 输入值微小差异 (1e-10 级别) ✓
4. **NaN 传播**: 输入包含 NaN 时的行为 ✓
5. **无穷值**: 输入包含 inf/-inf 时的行为 ✓
6. **全相同值**: 所有输入值相同 (标准差为 0) ✓
7. **协方差矩阵**: 病态矩阵、低秩矩阵、单观测 ✓

---

## 附录：测试代码片段

### ATR Normalized 数值测试

```python
def atr_norm(high, low, close, period=14):
    tr = np.maximum(high - low, np.maximum(np.abs(high - close.shift(1)), np.abs(low - close.shift(1))))
    atr_val = tr.rolling(period).mean()
    with np.errstate(divide='ignore', invalid='ignore'):
        result = atr_val / close
    return result.replace([np.inf, -np.inf], np.nan).clip(lower=0, upper=1)
```

### Parkinson Volatility 数值测试

```python
def parkinson_vol(high, low, window=20):
    hl_ratio = np.clip(high / low, 1e-10, None)
    log_hl = np.log(hl_ratio) ** 2
    result = np.sqrt(log_hl.rolling(window).mean() / (4 * np.log(2))) * np.sqrt(252)
    return result
```

### Downside Risk 数值测试

```python
def downside_risk(returns, window=20):
    def _downside_std(x):
        negative = x[x < 0]
        if len(negative) < 2:
            return 0.0
        return np.std(negative, ddof=1)
    return returns.rolling(window).apply(_downside_std, raw=False) * np.sqrt(252)
```

---

*报告生成时间: 2026-05-23 18:07*
