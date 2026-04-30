# 数值稳定性与精度审计报告

**审计日期**: 2026-04-29  
**审计人**: Claude Agent (scheduled task)  
**审计目标**: 发现因子计算中的数值不稳定、精度丢失、除零、溢出等问题

---

## 1. 审计概述

### 1.1 审计范围

本次审计选择了 8 个核心指标/因子进行数值稳定性测试：

| 指标/因子 | 类型 | 测试场景数 |
|---------|------|-----------|
| RSI | 技术指标 | 8 |
| Volatility (历史波动率) | 技术指标 | 7 |
| ATR (平均真实波幅) | 技术指标 | 6 |
| Parkinson Volatility | 高阶波动率因子 | 5 |
| Garman-Klass Volatility | 高阶波动率因子 | 5 |
| MACD | 技术指标 | 8 |
| Downside Risk | 风险因子 | 4 |
| VaR (在险价值) | 风险因子 | 4 |

**总计**: 47 个测试用例

### 1.2 测试结果总览

| 指标 | 通过 | 失败 | 通过率 |
|-----|------|------|--------|
| RSI | 6 | 2 | 75.0% |
| Volatility | 7 | 0 | 100.0% |
| ATR | 6 | 0 | 100.0% |
| Parkinson Volatility | 5 | 0 | 100.0% |
| Garman-Klass Volatility | 5 | 0 | 100.0% |
| MACD | 8 | 0 | 100.0% |
| Downside Risk | 4 | 0 | 100.0% |
| VaR | 4 | 0 | 100.0% |
| **总计** | **45** | **2** | **95.7%** |

---

## 2. 测试场景

### 2.1 测试的数值场景

| 场景 | 描述 | 触发条件 |
|-----|------|---------|
| 除零 (精确0) | 分母为 0 | `np.zeros(n)` |
| 除零 (接近0) | 分母接近机器精度 | `1e-15` 量级 |
| 全零输入 | 所有输入值为 0 | `np.zeros(n)` |
| 常数值 | 所有输入相同 (std=0) | `np.ones(n) * 100` |
| NaN 输入 | 输入中包含 NaN | `np.nan` |
| Inf 输入 | 输入中包含 Inf | `np.inf` |
| 溢出场景 | 输入值 1e308 | `np.array([1e308])` |
| 精度场景 | 微小差异 1e-10 | `100 + np.arange(n) * 1e-10` |
| 负值场景 | 价格为负数 | `np.linspace(100, -50, n)` |
| 高=低场景 | 无波动范围 | `high == low` |

### 2.2 验证标准

- 不应抛出未捕获的异常
- NaN 应合理传播或明确处理
- 不应产生意外的 inf
- 精度损失应在可接受范围内 (相对误差 < 1e-10)

---

## 3. 发现的问题

### 3.1 问题 1: RSI 中 `fillna(100)` 静默掩盖 NaN 输入

**严重程度**: 中等

**问题描述**:

RSI 实现 (`analysis_v2/indicators/indicators.py:181-200`) 在计算结束时使用 `fillna(100)` 将所有 NaN 值填充为 100。这导致当输入数据包含 NaN 或 Inf 时，错误被静默掩盖，用户无法区分"真正的 RSI=100"和"因输入错误导致的 NaN 被填充为 100"。

**触发条件**:

```python
# 当输入包含 NaN 时
nan_input = np.array([np.nan] * 10 + list(range(100, 140)))
result = rsi(pd.Series(nan_input), window=14)
# 结果: 全部返回 100.0，而非 NaN
```

**当前代码**:

```python
def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window=window).mean()
    with np.errstate(divide='ignore', invalid='ignore'):
        rs = gain / loss
        rsi_value = 100 - (100 / (1 + rs))
        rsi_value = rsi_value.where(~((gain == 0) & (loss == 0)), 50)
        rsi_value = rsi_value.fillna(100)  # ← 问题所在
        rsi_value = rsi_value.clip(0, 100)
    return rsi_value
```

**影响**:

- 停牌股票恢复交易后被误判为"极端超买"
- 输入数据质量问题被静默掩盖
- 下游因子和信号可能基于错误的 RSI 值做出决策

**修复建议**:

```python
def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window=window).mean()
    
    # 记录哪些位置原本有有效数据
    valid_mask = ~(pd.isna(gain) | pd.isna(loss))
    
    with np.errstate(divide='ignore', invalid='ignore'):
        rs = gain / loss
        rsi_value = 100 - (100 / (1 + rs))
        rsi_value = rsi_value.where(~((gain == 0) & (loss == 0)), 50)
        # 只在有效数据区域填充，保留 NaN 的传播
        rsi_value = rsi_value.where(valid_mask, np.nan)
        rsi_value = rsi_value.clip(0, 100)
    return rsi_value
```

---

### 3.2 问题 2: RSI Inf 输入处理不当

**严重程度**: 中等

**问题描述**:

与 NaN 问题类似，当输入包含 Inf 时，RSI 计算链中的 `Inf - Inf` 或 `Inf / Inf` 操作产生 NaN，但随后被 `fillna(100)` 静默掩盖。

**触发条件**:

```python
inf_input = np.array([np.inf] * 10 + list(range(100, 140)))
result = rsi(pd.Series(inf_input), window=14)
# 结果: 全部返回 100.0，而非 NaN
```

**影响**: 与问题 1 相同

**修复建议**: 与问题 1 的修复方案相同

---

## 4. 通过测试的因子分析

以下因子在所有数值测试场景中表现良好：

### 4.1 Volatility (历史波动率)

```python
def volatility(close: pd.Series, window: int = 20, annualize: bool = True) -> pd.Series:
    returns = close.pct_change(fill_method=None)
    vol = returns.rolling(window=window).std()
    if annualize:
        vol = vol * np.sqrt(252)
    return vol
```

- 使用 `pct_change` 自动处理零值和负值
- `rolling().std()` 自然产生 NaN 用于 warmup 期
- 未使用 `fillna()` 掩盖错误

### 4.2 ATR (平均真实波幅)

- `np.errstate` 上下文管理器正确处理除零
- `pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)` 自然传播 NaN
- 零值输入返回 0（符合数学定义）

### 4.3 Parkinson Volatility

- 使用 `safe_divide` 避免除零
- `np.log(hl_ratio) ** 2` 在 `hl_ratio <= 0` 时产生 NaN，自然传播
- 零值和高/低相等时行为正确

### 4.4 Garman-Klass Volatility

- `gk_mean.clip(lower=0)` 防止负值开平方根
- 负的 close/open 比率产生 NaN（符合预期）
- 零值处理正确

### 4.5 MACD

- EMA 计算自然处理 NaN
- 三元素返回 (dif, dea, hist) 结构清晰
- 无 `fillna()` 掩盖问题

### 4.6 Downside Risk 和 VaR

- `safe_divide` 正确处理除零
- `rolling().apply()` 自然传播 NaN
- 零波动时返回 0（VaR 返回 NaN，符合预期）

---

## 5. 已知问题的修复状态

根据 `docs/data_integrity_calculation_correctness.md` 中记录的问题：

| 问题 | 状态 |
|-----|------|
| RSI 零波动返回 100 | 部分修复（现返回 50） |
| OBV 初始方向硬编码 | **未复现**（代码已修复为 `direction.iloc[0] = 0`） |
| `_find_local_extrema` 未来信息偏差 | 未测试（不在本轮审计范围） |
| `batch_compute` `.values` 静默错位 | 未测试（需要集成测试） |

---

## 6. 建议

### 6.1 立即修复

1. **RSI 的 `fillna(100)` 问题**应尽快修复，建议使用修复方案见 3.1 节

### 6.2 建议改进

1. **添加数值边界测试到 CI**: 将本报告中的测试场景集成到持续集成流程
2. **文档化 NaN 传播策略**: 明确哪些因子会传播 NaN，哪些会用默认值填充
3. **添加数值精度基准测试**: 对关键因子添加已知的精度基准，确保重构不降低精度

### 6.3 后续审计建议

1. 审计 `batch_compute.py` 中的 `.values` 静默错位问题
2. 审计 `signals/` 目录下的信号计算
3. 审计 `factors/` 目录下的其他因子实现

---

## 7. 附录：测试详情

### 7.1 测试执行命令

```bash
python test_numerical_audit_fixed.py
```

### 7.2 完整测试结果 JSON

测试结果已保存至 `numerical_audit_results.json`

---

*报告生成时间: 2026-04-29 15:03*
*审计任务 ID: numerical-audit-20260429-1503*
