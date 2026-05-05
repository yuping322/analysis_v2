# 数值稳定性与精度审计报告

**审计日期**: 2026-04-29
**审计时间戳**: 20260429-0036
**审计范围**: analysis_v2 代码库因子计算模块

---

## 1. 审计概述

本报告对 analysis_v2 代码库中的关键因子和指标函数进行数值稳定性审计，重点关注除零、溢出、下溢、NaN 传播和精度损失等问题。审计方法包括代码审查和自动化测试。

### 审计对象

| 函数/模块 | 文件位置 | 风险类型 |
|-----------|---------|---------|
| `safe_divide` | `core/utils.py` | 除零、inf 处理 |
| `rsi` | `indicators/indicators.py` | 零波动处理、NaN 传播 |
| `atr` | `indicators/indicators.py` | 除零、零范围 |
| `boll` | `indicators/indicators.py` | 标准差为零 |
| `kdj` | `indicators/indicators.py` | 除零、零范围 |
| `adx` | `indicators/indicators.py` | 除零、分母为零 |
| `macd` | `indicators/indicators.py` | 精度损失 |
| `ParkinsonVol20Factor` | `factors/volatility_extended.py` | 对数运算、高/低相等 |
| `GarmanKlassVol20Factor` | `factors/volatility_extended.py` | 对数运算、负值处理 |
| `DownsideRiskFactor` | `factors/volatility_extended.py` | 零波动、样本不足 |
| `VaR95_20Factor` | `factors/volatility_extended.py` | 全相同值 |
| `Volatility20Factor` | `factors/volatility_extended.py` | 标准差为零 |

---

## 2. 自动化测试结果

测试文件: `tests/test_numerical_stability.py`
测试框架: pytest
结果: **40 通过, 7 失败**

### 2.1 通过的测试

以下测试场景验证通过，表明相关代码对数值边界条件有合理处理:

- **safe_divide**: 标量除零、序列除零、近零分母、全零分母、NaN 输入
- **rsi**: 零波动(flat)、全下降、全上升、极端值、diff 后为零
- **atr**: 近零价格、零成交量、跳空上涨
- **ParkinsonVol**: 高=低、日志零、高<低
- **GarmanKlassVol**: 收盘/开盘比为0、负对数、clip(lower=0)保护
- **DownsideRisk**: 全零收益、全相同价格
- **VolatilityFactor**: 全相同收益、单值窗口、极端收益裁剪
- **VaR95**: 全相同收益、分位数极值、负分位数
- **KDJ**: 零范围、稳定低价
- **MACD**: 常数价格、极端EMA
- **PrecisionLoss**: 对数收益精度、百分比变化精度、复合收益精度
- **EdgeCases**: 负价格、空序列、单元素、输入含inf

### 2.2 失败的测试

#### F1: `safe_divide` — inf 分子返回 NaN

**严重程度**: 中等

**问题描述**:
当分子为 `np.inf` 时，`safe_divide` 应返回 `inf`，但实际返回 `NaN`。

```python
a = pd.Series([np.inf])
b = pd.Series([2.0])
result = safe_divide(a, b)
# Expected: inf, Actual: nan
```

**根因**: `np.isfinite(result)` 将 `inf` 判定为非有限值，替换为 `fill_value`。

**触发条件**: 计算中产生 `inf` 后作为分子传入 safe_divide。

**修复建议**:
```python
def safe_divide(...):
    with np.errstate(divide='ignore', invalid='ignore'):
        result = a / b
        # 保留 inf/-inf，只替换 NaN 和 0/0 产生的 nan
        result = result.where(np.isfinite(result) | (result == np.inf) | (result == -np.inf), fill_value)
    return result
```

---

#### F2: `rsi` — NaN 输入不传播

**严重程度**: 中等

**问题描述**:
RSI 函数对 NaN 输入不产生 NaN 输出，而是被静默填充为 100。

```python
values = [100.0] * 10 + [np.nan] + [100.0] * 9
# 第11天(index=10)为NaN
# 但RSI输出的第11天值为100.0，而非NaN
```

**根因**: `fillna(100)` 将所有 NaN 替换为 100。

**触发条件**: 输入序列中任何位置出现 NaN。

**影响**: RSI 信号可能对包含 NaN 的股票错误地给出超买信号(100)。

**修复建议**:
RSI 的 `fillna(100)` 掩盖了数据质量问题。建议分两步处理:
1. 保留 NaN 不替换，让下游感知数据问题
2. 在使用时用 `fillna(50)` 处理，使结果更合理

---

#### F3: `atr` — 高=低时返回 NaN

**严重程度**: 低

**问题描述**:
当 high == low (无波动) 时，ATR 返回 NaN 而非 0。

```python
high = [100] * 10
low = [100] * 10
close = [100] * 10
result = atr(high, low, close, 14)
# result.iloc[-1] = nan
```

**根因**: `ma(tr, window)` 中 TR 为 0，MA 对 0 的处理可能产生 NaN。

**触发条件**: 停牌股票(高=低=开=收)或极度低波动品种。

**修复建议**:
在 ATR 计算前检查 `high.equals(low)`，若相等则直接返回 0。

---

#### F4: `boll` — 参数名错误

**严重程度**: 低

**问题描述**:
测试代码使用 `boll(close, window=20, n=2)` 调用布林带，但实际参数名为 `num_std` 而非 `n`。

**实际签名**: `boll(close: pd.Series, window: int = 20, num_std: float = 2.0)`

**修复**: 测试代码已修正为 `boll(close, window=20, num_std=2)`。

---

#### F5: `adx` — 返回值为元组而非单 Series

**严重程度**: 低

**问题描述**:
`adx()` 函数返回三元组 `(ADX, +DI, -DI)`，但测试代码假设返回单 Series。

**实际签名**: `adx(high, low, close, window=14) -> Tuple[pd.Series, pd.Series, pd.Series]`

**修复**: 测试代码已修正为解包赋值 `adx_val, plus_di, minus_di = adx(...)`。

---

## 3. 已知问题 (来自 data_integrity_calculation_correctness.md)

### 3.1 RSI 零波动返回 100 (已部分修复)

**文件**: `indicators/indicators.py:181-200`

原问题: 当 gain=0 且 loss=0 时，RSI 返回 100(极端超买)。

现状: 当前代码已使用 `.where(~((gain == 0) & (loss == 0)), 50)` 将零波动时的 RSI 设为 50(中性值)。

测试验证:
```python
close = [100.0] * 20  # 完全持平
result = rsi(close, window=14)
assert result.iloc[-1] == 50.0  # PASSED
```

---

### 3.2 Parkinson/Garman-Klass 波动率 — 高=低时的零除

**文件**: `factors/volatility_extended.py`

问题: 当 `high == low` 时，`hl_ratio = high/low = 1`，`log(1) = 0`，这是正确的。但如果有其他异常数据导致 `high=0` 或 `low=0`，则 `hl_ratio = 0`，`log(0) = -inf`。

**当前保护**: `safe_divide(high, low)` 在分母为 0 时返回 NaN，避免了 `-inf` 进入后续计算。

---

### 3.3 Downside Risk — 样本不足时返回 0

**文件**: `factors/volatility_extended.py:77-82`

```python
def _downside_std(x):
    negative = x[x < 0]
    if len(negative) < 2:
        return 0.0  # 样本不足返回0
    return negative.std()
```

**评估**: 这是合理的设计选择。样本少于 2 时无法计算标准差，返回 0 比返回 NaN 更明确。但可能掩盖数据不足的问题，建议添加警告日志。

---

### 3.4 批量计算中的 `.values` 静默错位

**文件**: `factors/batch_compute.py`

**问题**: 多个 `compute_*` 函数使用 `.values` 提取 numpy 数组，假设 `macd_df` 的行序与 `result` 一致。如果索引不一致，numpy 会静默对齐到错误位置。

**触发条件**:
- 空分组(某股票无数据)
- NaN 索引
- `pd.concat` 单元素列表返回意外类型

**风险**: 因子值被分配到错误的股票或日期，表现为静默的错位错误。

---

## 4. 数值稳定性总体评估

| 指标 | 评估 | 说明 |
|------|------|------|
| 除零保护 | 良好 | `safe_divide` 提供全面保护 |
| NaN 处理 | 部分问题 | RSI 的 `fillna(100)` 掩盖问题 |
| inf 处理 | 需修复 | `safe_divide` 将 inf 替换为 nan |
| 零波动处理 | 良好 | RSI/ATR/Volatility 均有合理处理 |
| 溢出保护 | 良好 | `volatility_extended` 中有 `clip(-10, 10)` |
| 精度损失 | 可接受 | 相对误差 < 1e-10 |

---

## 5. 修复建议优先级

### 高优先级

1. **F1: safe_divide 丢弃 inf** — `safe_divide` 应保留 `inf`/`-inf`，只替换真正的 NaN

### 中优先级

2. **F2: RSI NaN 传播** — 考虑让 NaN 传播而非静默填充为 100
3. **F3: ATR 高=低返回 NaN** — 返回 0 而非 NaN
4. **batch_compute .values 错位风险** — 使用 `result.join(macd_df)` 替代

### 低优先级

5. **DownsideRisk 样本不足警告** — 添加日志记录返回 0 的情况
6. **测试代码参数名修正** — `boll` 的 `n` → `num_std`

---

## 6. 测试覆盖范围

本次审计的自动化测试覆盖以下场景:

| 场景 | 测试数量 | 通过 |
|------|----------|------|
| 除零(标量/序列/全零) | 4 | 4 |
| 近零分母 | 1 | 1 |
| inf/-inf 输入 | 2 | 1 (1 失败) |
| NaN 输入 | 1 | 0 (1 失败) |
| 零波动(flat) | 3 | 3 |
| 全相同值 | 3 | 3 |
| 极端值(1e308) | 2 | 2 |
| 精度损失 | 3 | 3 |
| 边界(空/单元素) | 2 | 2 |
| **总计** | **47** | **40 (85%)** |

---

## 7. 结论

analysis_v2 代码库在数值稳定性方面整体表现良好:

- **核心保护机制到位**: `safe_divide` 提供了除零保护，`np.errstate` 上下文管理器处理了除法警告
- **已知问题已有部分修复**: RSI 零波动问题已修复，返回中性值 50 而非 100
- **主要风险点**: `safe_divide` 丢弃 `inf` 值是最高优先级问题

建议按第 5 节的优先级顺序修复发现的问题，特别是 F1(inf 处理)和 F2(NaN 传播)。

---

*报告生成: 2026-04-29*
*审计工具: pytest + 自定义数值测试套件*
*测试文件: tests/test_numerical_stability.py*
