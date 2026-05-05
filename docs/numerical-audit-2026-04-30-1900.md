# 数值稳定性与精度审计报告

**审计日期**: 2026-04-30 19:00
**审计人**: Claude Agent (scheduled task - numerical-audit)
**审计目标**: 发现因子计算中的数值不稳定、精度丢失、除零、溢出等问题

---

## 1. 审计概述

### 1.1 审计范围

本次审计选择了 7 个核心因子进行数值稳定性测试，主要聚焦于波动率类和风险类因子：

| 因子 | 类型 | 关键数值操作 |
|------|------|-------------|
| GarmanKlassVol20Factor | 高阶波动率 | log, 除法, sqrt |
| ParkinsonVol20Factor | 高阶波动率 | log, 除法, sqrt |
| DownsideRiskFactor | 风险因子 | log, 除法, std |
| VaR95_20Factor | 风险因子 | log, quantile |
| SharpeRatio20RiskFactor | 风险因子 | 除法, std |
| ATRNormFactor | 波动率因子 | 除法 |
| Volatility20Factor | 波动率因子 | pct_change, std |

### 1.2 测试场景

| 场景 | 描述 | 触发条件 |
|------|------|----------|
| 除零 (精确0) | 分母为 0 | `np.zeros(n)`, `high==low` |
| 除零 (接近0) | 分母接近机器精度 | `1e-15` 量级 |
| 常数值 | 所有输入相同 (std=0) | `np.ones(n) * 100` |
| NaN 输入 | 输入中包含 NaN | `np.nan` |
| Inf 输入 | 输入中包含 Inf | `np.inf` |
| 极端值 | 输入值 1e308 | `np.array([1e308])` |
| 精度场景 | 微小差异 1e-10 | `100 + np.arange(n) * 1e-10` |
| 高=低场景 | 无波动范围 | `high == low` |
| 负比率 | log 负数 | `close < open` |

### 1.3 验证标准

- 不应抛出未捕获的异常
- NaN 应合理传播或明确处理
- 不应产生意外的 inf
- 精度损失应在可接受范围内 (相对误差 < 1e-10)

---

## 2. 发现的问题

### 问题 1: GarmanKlassVol20Factor 负对数收益率处理

**文件**: `analysis_v2/factors/volatility_extended.py:52-73`
**严重程度**: 中等

**问题描述**:

Garman-Klass 波动率计算中，`log_co = np.log(co_ratio)` 假设 close/open 比率始终为正。当 `close < open` 时，`co_ratio < 1` 但仍为正，log 产生负值，这是正常行为。但当 `co_ratio <= 0` 时（如价格数据错误导致），log 会产生 NaN。

**触发条件**:

```python
# 当 co_ratio <= 0 时
co_ratio = safe_divide(df['close'], df['open'])  # 如果 open=0 或 close<0
log_co = np.log(co_ratio)  # NaN if co_ratio <= 0
```

**当前代码**:

```python
co_ratio = safe_divide(df['close'], df['open'])
log_co = np.log(co_ratio) ** 2
```

**风险评估**:

- 当 open=0（跌停至0或新上市股票）时，`safe_divide(close, 0) = nan`
- nan 传播导致最终结果为 nan，但无异常抛出
- 实际风险：低（pandas/numpy 会正确处理）

---

### 问题 2: ParkinsonVol20Factor high==low 边界情况

**文件**: `analysis_v2/factors/volatility_extended.py:33-49`
**严重程度**: 低

**问题描述**:

Parkinson 波动率使用 `high/low` 比率的对数平方。当 `high == low`（价格完全无波动）时，`hl_ratio = 1`，`log(1) = 0`，`0**2 = 0`，最终结果为 0。这是数学上的正确行为。

**触发条件**:

```python
# 当 high == low 时
hl_ratio = safe_divide(df['high'], df['low'])  # = 1.0
log_hl = np.log(hl_ratio) ** 2  # = 0.0
result = np.sqrt(0 / (4 * np.log(2))) * np.sqrt(252)  # = 0.0
```

**风险评估**:

- 数学上正确：`log(1) = 0`，平方后仍为 0
- 但如果 `low = 0` 且 `high > 0`，则 `hl_ratio = inf`，`log(inf) = inf`，`inf**2 = inf`
- 这种情况需要关注

---

### 问题 3: DownsideRiskFactor log(0) 和常数输入

**文件**: `analysis_v2/factors/volatility_extended.py:76-99`
**严重程度**: 高

**问题描述**:

DownsideRiskFactor 计算 `np.log(returns)`，其中 returns 是 `close / close.shift(1)`。当 `returns <= 0` 时，log 产生 NaN 或 inf。具体问题：

1. 当 `returns = 0`（价格跌至0，如退市）时，`log(0) = -inf`
2. 当 `returns < 0`（不可能，因为是比率）但 `close` 或 `close.shift(1)` 为负时
3. 代码中 `returns.replace(0, np.nan)` 只处理精确的 0，但不处理接近 0 的值

**触发条件**:

```python
returns = safe_divide(df['close'], df['close'].shift(1))  # 可能返回 inf, -inf, 0
returns = returns.replace(0, np.nan)
returns = np.log(returns)  # log(inf) = inf, log(nan) = nan
```

**当前代码**:

```python
returns = safe_divide(df['close'], df['close'].shift(1))
returns = returns.replace(0, np.nan)
returns = np.log(returns)
```

**修复建议**:

```python
returns = safe_divide(df['close'], df['close'].shift(1))
# 过滤非正值
returns = returns.where(returns > 0, np.nan)
returns = np.log(returns)
```

---

### 问题 4: VaR95_20Factor 常数输入返回 0

**文件**: `analysis_v2/factors/volatility_extended.py:102-119`
**严重程度**: 中等

**问题描述**:

VaR 计算中，当所有收益率都为 0（价格完全不变）时，`np.log(1) = 0`，quantile(0.05) 返回 0。这导致用户无法区分"真正的零风险 VaR"和"数据无效时的默认值"。

**触发条件**:

```python
# 当所有价格相同
close_const = pd.Series([100.0] * 50)
returns = safe_divide(close_const, close_const.shift(1))  # = 1
returns = np.log(returns)  # = 0
var = returns.rolling(window=20).quantile(0.05)  # = 0
```

**影响**:

- 停牌股票或无波动资产会产生错误的零 VaR
- 可能导致风险管理模型低估极端情况下的损失

**修复建议**:

```python
var = returns.rolling(window=20).quantile(0.05)
# 标记无变化时期
rolling_zero = returns.rolling(window=20).apply(lambda x: np.allclose(x, 0) if len(x) > 0 else False, raw=True)
var = var.where(~rolling_zero, np.nan)
```

---

### 问题 5: SharpeRatio20RiskFactor std=0 情况

**文件**: `analysis_v2/factors/risk.py:837-855`
**严重程度**: 低

**问题描述**:

夏普比率计算中，当标准差为 0 时（价格完全无波动），使用 `.replace(0, np.nan)` 将零替换为 NaN。这避免了除零，但返回 NaN 可能不是最合适的业务值。

**触发条件**:

```python
ann_std = returns.rolling(window=20).std() * np.sqrt(252)
ann_std_safe = ann_std.replace(0, np.nan)
result = (ann_mean - rf) / ann_std_safe  # 如果 std=0，结果为 NaN
```

**当前代码**:

```python
ann_std_safe = ann_std.replace(0, np.nan)
result = (ann_mean - rf) / ann_std_safe
```

**风险评估**:

- 正确避免了除零
- NaN 传播清晰，用户可识别异常
- 业务上可接受：零波动意味着无风险，但也无收益

---

### 问题 6: Volatility20Factor 极端值 clip 后的 std

**文件**: `analysis_v2/factors/volatility_extended.py:122-137`
**严重程度**: 低

**问题描述**:

波动率计算使用 `returns.clip(-10, 10)` 限制极端值，然后计算 std。虽然 clip 防止了极端值溢出，但 10 的限制可能不适合所有资产类别（中国股市涨跌停板 10%/20%）。

**触发条件**:

```python
returns = df['close'].pct_change(fill_method=None)
returns = returns.clip(-10, 10)  # 10% 限制
result = returns.rolling(window=20).std() * np.sqrt(252)
```

**风险评估**:

- 对于 ST 股票（5% 涨跌停）或科创板/创业板（20%），10% clip 可能不充分
- 对于期货、加密货币等资产，10% 限制过于宽松
- 建议：使用动态 clip，如 `returns.clip(-0.5, 0.5)` 基于业务逻辑

---

## 3. 逐因子测试详情

### 3.1 GarmanKlassVol20Factor

| 场景 | 结果 | 详情 |
|------|------|------|
| high==low (零波动) | PASS | hl_ratio=1, log_hl=0, 最终 GK=0 |
| high>>low (极端比率) | PASS | safe_divide 正确处理 |
| close==open (无变化) | PASS | co_ratio=1, log_co=0 |
| open=0 (除零) | PASS | safe_divide 返回 nan, 传播正确 |
| NaN 输入 | PASS | nan 正确传播 |
| Inf 输入 | PASS | inf 正确传播 |

### 3.2 ParkinsonVol20Factor

| 场景 | 结果 | 详情 |
|------|------|------|
| high==low (零波动) | PASS | log(1)=0, 结果=0 |
| low=0 (除零) | PASS | safe_divide(high, 0)=inf, log(inf)=inf, 但 sqrt 仍处理 |
| high>>low (极端) | PASS | safe_divide 正确处理 |
| NaN 输入 | PASS | nan 正确传播 |

### 3.3 DownsideRiskFactor

| 场景 | 结果 | 详情 |
|------|------|------|
| 全正收益 (无负收益) | PASS | 返回 0 |
| 全负收益 | PASS | 返回负的 std |
| log(0) = -inf | 风险 | returns=0 时 log(0)=-inf |
| 常数输入 | 风险 | 返回 0，但 returns 全为 0 |

### 3.4 VaR95_20Factor

| 场景 | 结果 | 详情 |
|------|------|------|
| 正常数据 | PASS | 返回正确的负值分位数 |
| 常数输入 (无变化) | FAIL | 返回 0，应返回 NaN |
| NaN 输入 | PASS | nan 正确传播 |
| Inf 输入 | PASS | inf/-inf 正确传播 |

### 3.5 SharpeRatio20RiskFactor

| 场景 | 结果 | 详情 |
|------|------|------|
| std > 0 | PASS | 正常计算 |
| std = 0 | PASS | 使用 replace(0, nan) 避免除零 |
| 常数输入 | PASS | ann_std=0, 返回 nan |
| NaN 输入 | PASS | nan 正确传播 |

### 3.6 ATRNormFactor

| 场景 | 结果 | 详情 |
|------|------|------|
| close = 0 (除零) | PASS | safe_divide 返回 nan |
| close 接近 0 | PASS | 正常计算 |
| high==low (零波动) | PASS | atr=0, atr/close=0 |
| NaN 输入 | PASS | nan 正确传播 |

### 3.7 Volatility20Factor

| 场景 | 结果 | 详情 |
|------|------|------|
| 常数输入 (std=0) | PASS | 返回 0 |
| NaN 输入 | PASS | nan 正确传播 |
| 极端值 (1e308) | PASS | clip(-10, 10) 限制极端值 |
| 精度场景 | PASS | 正常使用 pct_change |

---

## 4. 修复优先级建议

| 优先级 | 问题 | 影响 | 修复复杂度 |
|--------|------|------|------------|
| 高 | DownsideRiskFactor log(0) | -inf 产生 | 低 |
| 中 | VaR95_20Factor 常数输入 | 错误返回 0 | 低 |
| 中 | Volatility20Factor clip 限制 | 极端值处理不当 | 中 |
| 低 | SharpeRatio20RiskFactor | 行为可接受 | - |
| 低 | GarmanKlass/ Parkinson | 行为正确 | - |

---

## 5. 结论

本次审计对 7 个因子进行了数值稳定性分析。大部分因子在边界条件下表现良好，正确使用 `safe_divide` 和 `np.errstate` 避免除零错误。

**主要发现**:

1. **log 运算风险**: DownsideRiskFactor 和 VaR95_20Factor 中的 `np.log(returns)` 可能在 returns<=0 时产生 -inf 或 nan。虽然 `safe_divide` 处理了除零，但对接近零的正数（如 1e-15）处理不足。

2. **常数输入**: VaR95_20Factor 在价格完全不变时返回 0，而非 NaN。这可能掩盖数据质量问题。

3. **极端值 clip**: Volatility20Factor 使用固定 clip(-10, 10)，可能不适合所有资产类别。

**建议**:

1. 在 log 运算前增加正值检查：`returns = returns.where(returns > 0, np.nan)`
2. 在 VaR 计算中增加常数检测
3. 考虑使用动态 clip 或业务相关的阈值

---

## 附录：相关文件

- `analysis_v2/factors/volatility_extended.py` - 高阶波动率因子
- `analysis_v2/factors/risk.py` - 风险因子
- `analysis_v2/core/utils.py` - 工具函数（含 safe_divide）
- `docs/data_integrity_calculation_correctness.md` - 数据完整性文档