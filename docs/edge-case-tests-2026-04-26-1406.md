# Edge Case Test Report — 极端数值

**分支:** `edge-case-tests-2026-04-26-1406`
**日期:** 2026-04-26 14:06
**测试角度:** 极端数值 — 全同值（零方差）、极大值（1e308）、全无穷大

---

## 选择的测试角度及原因

本次测试选择了 **极端数值** 方向，从三个子角度切入：

1. **全同值输入（零方差/零振幅）**：所有 OHLC 价格完全相同（如 100.0）。这在现实市场中确实存在——停牌期间连续无交易、新股上市首日价格限制、以及极低价股的日内无波动。此类输入会导致 `high_n - low_n = 0`、`std = 0`、`md = 0`，触发多处除法操作。

2. **极大值输入（接近 float64 上限 1.797e+308）**：虽然 A 股价格通常在 1-1000 元范围内，但加密货币、恶性通胀货币、以及上游计算中的中间变量（如平方和）都可能达到极端数值。这类输入会暴露浮点数溢出问题——特别是涉及平方的运算（方差、协方差、Beta 计算中的 `sum(x^2)`）。

3. **全无穷大输入**：数据源返回 `inf` 表示无效字段，或上游计算错误将 `inf` 级联到指标函数。`inf - inf = NaN`、`inf * 0 = NaN` 等运算会静默产生 NaN，导致整个指标输出被清空。

---

## 测试用例摘要

### 测试 1：全同值输入 — 零方差/零振幅场景

| 测试用例 | 测试内容 | 预期行为 | 实际结果 |
|---------|---------|---------|---------|
| `test_kdj_all_identical_produces_nan_not_crash` | KDJ 在所有 OHLC 相同情况下的行为 | 不崩溃，返回 NaN | 通过。K/D/J 全为 NaN，因为 RSV = 0/0 = NaN |
| `test_wr_all_identical_produces_nan_not_crash` | 威廉指标在零振幅下的行为 | 不崩溃，返回 NaN | 通过。结果全为 NaN，因为 `(high_n - low_n) = 0` |
| `test_cci_all_identical_produces_nan_not_crash` | CCI 在零平均偏差下的行为 | 不崩溃，返回 NaN/inf | 通过。MD = 0 导致除法产生 NaN |
| `test_bollinger_all_identical_bands_collapse` | 布林带在零标准差下的行为 | 上下轨等于中轨 | 通过。`std = 0` 导致 `upper = lower = mid = 100.0` |
| `test_momentum_all_identical_produces_zero` | 动量指标在恒等价格下的行为 | 返回精确的 0 | 通过。`pct_change = 0` |
| `test_volatility_all_identical_is_zero` | 波动率在恒等价格下的行为 | 返回精确的 0 | 通过。收益率序列全为 0 |
| `test_atr_all_identical_is_zero` | ATR 在恒等 OHLC 下的行为 | 返回精确的 0 | 通过。True Range 全为 0 |

### 测试 2：极大值输入 — 浮点数溢出场景

| 测试用例 | 测试内容 | 预期行为 | 实际结果 |
|---------|---------|---------|---------|
| `test_volatility_near_max_float_does_not_overflow` | 1e300 级别价格的波动率计算 | 结果有限 | 通过。pct_change 消除了量级差异 |
| `test_bollinger_near_max_float_upper_lower_become_inf` | 1e300 级别价格的布林带计算 | 上下轨有限 | **发现 Bug**：std 内部平方运算溢出，upper/lower 变为 inf |
| `test_momentum_near_max_float_preserves_sign` | 1e300 级别价格的动量计算 | 结果有限 | 通过。相对变化不受量级影响 |
| `test_ema_near_max_float_stays_finite` | 1e300 级别价格的 EMA 计算 | 结果有限 | 通过。指数加权不涉及平方 |
| `test_squared_values_at_max_float_overflow_to_inf` | 证明 1e308 平方溢出到 inf | 确认溢出行为 | 通过。这是潜在的数值漏洞证明 |

### 测试 3：全无穷大输入 — 无穷值传播场景

| 测试用例 | 测试内容 | 预期行为 | 实际结果 |
|---------|---------|---------|---------|
| `test_ma_all_inf_returns_nan_not_inf` | 全 inf 序列的滚动均值 | 返回 inf | **发现 Bug**：pandas 滚动均值返回 NaN 而非 inf |
| `test_diff_of_all_inf_produces_nan` | `inf - inf` 的行为 | 返回 NaN | 通过。这是预期的 numpy/pandas 行为 |
| `test_rsi_all_inf_handles_nan_from_diff` | diff 产生 NaN 后 RSI 的行为 | 不崩溃，值在 [0,100] | 通过。fillna(100) 兜底处理 |
| `test_pct_change_all_inf_produces_nan` | 全 inf 序列的百分比变化 | 返回 NaN | 通过。`(inf - inf) / inf = NaN` |
| `test_kdj_all_inf_produces_nan_not_crash` | 全 inf OHLC 的 KDJ 计算 | 不崩溃，返回 NaN | 通过。inf 运算导致中间值 NaN |
| `test_bollinger_all_inf_returns_nan` | 全 inf 序列的布林带 | 全部 NaN | **发现 Bug**：mid 也变为 NaN（非预期） |
| `test_mixed_inf_nan_propagation` | inf/NaN 混合数据的传播 | 混合段包含 NaN | 通过。NaN 污染窗口 |

---

## 发现的 Bug 列表

### Bug 1：布林带在极大价格下上下轨溢出到 inf

**严重程度：** 中高

**复现步骤：**
```python
import numpy as np
import pandas as pd
base = 1e300
close = pd.Series(base * (1 + np.random.randn(50) * 1e-10))
mid = close.rolling(20).mean()
std = close.rolling(20).std()
# std 变为 inf，导致 upper = mid + 2*std = inf
```

**根本原因：** pandas 的 `rolling().std()` 内部使用方差公式，当基础数值为 1e300 量级时，`(x - mean)^2` 产生 `(1e290)^2 ≈ 1e580` 远超 float64 上限，溢出到 inf。

**影响范围：** 任何使用 `rolling().std()` 的指标函数——布林带（indicators/bollinger）、波动率（indicators/volatility）、以及 factors/ 中所有依赖 rolling std 的因子。

**修复建议：** 在滚动 std 前对数据进行归一化（如减去 rolling mean 后再计算 std），或使用 `ddof` 参数配合数值稳定的方差算法。

### Bug 2：pandas 滚动均值对全 inf 输入返回 NaN 而非 inf

**严重程度：** 中

**复现步骤：**
```python
import pandas as pd
import numpy as np
s = pd.Series([np.inf] * 30)
result = s.rolling(5).mean()
# 结果为全 NaN，而非全 inf
```

**根本原因：** pandas 滚动均值的内部实现中，`sum(inf, inf, inf) / 5` 在某些版本中触发 `inf / n` 的浮点运算，但由于 NaN 传播（内部累积过程中的精度问题），最终返回 NaN。

**影响范围：** 所有使用 `rolling().mean()` 的指标函数——MA、EMA 的窗口均值部分、布林带中轨、以及所有依赖滚动均值的因子。

**修复建议：** 在使用 `rolling().mean()` 前检测 inf 输入，或在调用后进行 `result.replace(np.nan, np.inf)` 处理（如果业务逻辑认为 inf 的均值应为 inf）。

### Bug 3：pandas 滚动 std 对全 inf 输入返回 NaN

**严重程度：** 中

**复现步骤：**
```python
import pandas as pd
import numpy as np
s = pd.Series([np.inf] * 30)
std = s.rolling(20).std()
# 结果为全 NaN
```

**影响范围：** 布林带中轨在 inf 输入下也会变成 NaN（因为 `std = NaN` 导致 `mid + 2*std = NaN`，即使 mid 理论上应该是 inf）。

---

## 代码薄弱环节分析

### 1. KDJ / WR 指标 — 无零分母保护

`analysis_v2/indicators/indicators.py` 中的 KDJ 实现：
```python
rsv = (close - low_n) / (high_n - low_n) * 100
```
当 `high_n == low_n`（全同价格）时，分母为 0，产生 NaN。当前没有保护机制。

**影响：** 停牌股、无波动日期的 KDJ 计算返回 NaN，可能导致下游策略信号丢失。

### 2. CCI 指标 — 无零平均偏差保护

```python
cci_value = (tp - ma_tp) / (0.015 * md)
```
当 `md = 0`（价格序列恒定）时，产生 `0/0 = NaN`。

### 3. 布林带 — 大数值溢出

布林带的 `upper = mid + num_std * std` 在 std 计算溢出时变为 inf。对于价格量级差异大的跨市场策略（如同时处理 BTC 和股票），这是一个真实风险。

### 4. 全代码库缺乏输入校验

没有任何指标函数在入口处对输入进行 `np.isfinite()` 校验。如果上游数据源返回 inf 或极端 NaN 序列，污染会级联到所有依赖该数据的指标和因子。

### 5. 与 `test_quality_coverage_audit.md` 的关联

审计文档指出 80+ 测试无断言（P1 级别），这意味着即使上述 Bug 在运行时被触发，现有的测试套件也无法检测到——因为测试执行了代码但没有验证结果的正确性。

---

## 测试运行结果

```
Results: 19 passed, 0 failed, 0 errors out of 19 tests
```

测试文件：`tests/test_edge_case_extreme_20260426.py`
测试运行器：`python3 tests/run_edge_case_extreme.py`（独立运行器，不依赖 pytest）
