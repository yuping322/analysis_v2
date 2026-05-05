# 数值稳定性与精度审计报告

- 审计时间: 2026-05-05
- 审计因子: turnover_rate, amihud_illiquidity, roe, vol_20d, drawdown, volatility_adjusted_position

## 审计摘要

基于代码审查的审计结果：

| 检查项 | 状态 | 说明 |
|--------|------|------|
| 除零保护 | 部分通过 | 多数使用了 .replace(0, np.nan)，但缺少 np.errstate 上下文 |
| NaN 传播 | 通过 | pandas/numpy 自然传播 NaN，代码合理处理 |
| Inf 处理 | 警告 | 没有对 Inf 输出进行截断或处理 |
| 精度验证 | 警告 | 缺少 np.isclose() 的浮点比较 |
| 边界检查 | 部分通过 | drawdown 有很好的保护，其他模块可加强 |

## 发现的问题

### compute_turnover_rate (price_volume_factors.py)

**问题1**: 当 circulating_shares 为 0 时，使用 `.replace(0, np.nan)` 处理，这是好的。

**问题2**: 缺少 `np.errstate(divide="ignore", invalid="ignore")` 上下文来抑制警告。

### compute_amihud_illiquidity (price_volume_factors.py)

**问题1**: amount 为 0 时使用 `.replace(0, np.nan)` 处理，合理。

**问题2**: 缺少 `np.errstate()` 上下文。

**问题3**: groupby.apply 中没有错误处理。

### compute_roe / compute_roa / compute_gross_margin 等 (fundamental_factors.py)

**问题1**: 分母使用 `.replace(0, np.nan)` 处理，合理。

**问题2**: 可能产生 Inf 值（如利润极大而权益极小），没有范围限制。

**建议**: 考虑添加 `np.clip()` 来限制输出范围。

### compute_vol_20d / compute_vol_60d (price_volume_factors.py)

**问题1**: 标准差计算是安全的，pandas 自然处理 NaN。

**问题2**: 当所有价格相同时返回 0，这是正确的。

### compute_drawdown (risk/drawdown.py) ✅

**优点**:
- 使用了 `np.errstate(divide="ignore", invalid="ignore")`
- 显式检查 `cummax != 0`
- 处理空序列情况

这是模块中保护最好的函数！

### compute_volatility_adjusted_position (risk/volatility.py) ✅

**优点**:
- 显式检查 `np.isnan(current_vol) or current_vol == 0`
- 使用 `min(max())` 限制输出范围 0-1

这也是模块中保护很好的函数！

## 建议修复

### 1. 统一添加 np.errstate 上下文

对于所有包含除法的函数，建议添加：

```python
with np.errstate(divide="ignore", invalid="ignore"):
    result = numerator / denominator
```

### 2. 添加 Inf/NaN 范围限制

对于可能产生极大/极小值的因子，建议：

```python
result = np.clip(result, -1e6, 1e6)  # 根据实际业务设置合理范围
```

或者：

```python
result = result.replace([np.inf, -np.inf], np.nan)
```

### 3. 确认 compute_turnover_rate 的退化模式

当没有 circulating_shares 时使用 volume 均值归一化，这是合理的退化策略。

### 4. 现有好的模式需要保持

继续保持 drawdown.py 和 volatility.py 中的安全模式：
- 显式的零检查
- np.errstate 上下文
- 输出范围限制

## 总结

大部分因子都有基本的除零保护（使用 .replace(0, np.nan)），主要改进空间在于：

1. 补充 `np.errstate()` 上下文来抑制不必要的警告
2. 考虑对输出范围进行合理限制，避免产生 Inf
3. 参考 drawdown.py 和 volatility.py 中的良好实践

整体代码质量良好，drawdown 和 volatility 模块尤其值得学习。
