# 刁钻角度边界测试报告 - 2026-05-23 0600

## 任务概述

执行时间: 2026-05-23 06:00
测试文件: `tests/test_edge_case_20260523_new.py`

## 测试角度选择

从以下角度池中选择 3 个方向：

| 角度 | 模块 | 选择原因 |
|------|------|----------|
| 1 | `signals/rsrs.py` | RSRS 择时信号的边界情况尚未全面覆盖 |
| 2 | `signals/patterns.py` | K 线形态检测缺少边界测试 |
| 3 | `indicators/indicators.py` | 技术指标的数值稳定性需要验证 |

选择原因：
- `signals/rsrs.py` 的 `RSSRSSignal` 和 `RSSRSIndexSignal` 依赖线性回归，缺少对零波动、极端值的边界测试
- `signals/patterns.py` 的形态检测（如 `GapUpSignal`、`GapDownSignal`）在 amplitude=0 时可能除零
- `indicators/indicators.py` 的基础指标函数（MA、EMA、MACD、BOLL 等）缺少对 window 参数验证和极端值的测试

## 测试用例摘要

### 角度 1: signals/rsrs.py (7 个测试)

| 测试用例 | 测试目标 | 预期行为 | 潜在问题 |
|---------|---------|---------|---------|
| `test_rsrs_with_constant_high_low_ratio` | 最高价/最低价比值恒定 | 正常计算 | R²=1.0 可能导致 z_score 异常 |
| `test_rsrs_with_zero_price_movement` | 价格零波动 | 返回空或处理得当 | beta_std=0 导致除零 |
| `test_rsrs_with_negative_slope` | 下降趋势（β<0） | 正确处理负 β | 右偏修正中 β>0 判断可能使信号消失 |
| `test_rsrs_with_extreme_beta_values` | 极端 β 值 | 不崩溃 | 数值溢出 |
| `test_rsrs_index_with_insufficient_data` | 数据量不足 | 返回空 DataFrame | 可能尝试计算 |
| `test_rsrs_with_duplicate_dates` | 重复日期索引 | 正确处理或报错 | 索引对齐问题 |

### 角度 2: signals/patterns.py (7 个测试)

| 测试用例 | 测试目标 | 预期行为 | 潜在问题 |
|---------|---------|---------|---------|
| `test_three_rising_with_insufficient_data` | 数据刚好 3 天 | 正确处理 | 索引越界 |
| `test_gap_up_with_zero_amplitude_yesterday` | 昨日 amplitude=0 | 跳过或处理得当 | 除零导致 strength 计算问题 |
| `test_gap_down_with_zero_amplitude_today` | 今日 amplitude=0 | 跳过 | 除零 |
| `test_bullish_candle_with_zero_body` | 实体为 0（十字星） | 正确处理 | strength 计算问题 |
| `test_bullish_candle_with_zero_amplitude` | amplitude=0 | 避免除零 | inf |
| `test_golden_cross_with_fast_greater_than_slow` | fast>slow | 报错或返回空 | 逻辑错误 |
| `test_three_rising_with_constant_prices` | 价格恒定的三连阳 | strength=0 | 可能产生问题 |

### 角度 3: indicators/indicators.py (16 个测试)

| 测试用例 | 测试目标 | 预期行为 | 潜在问题 |
|---------|---------|---------|---------|
| `test_ma_with_window_zero` | window=0 | 报错 | ValueError 或 ZeroDivisionError |
| `test_ma_with_negative_window` | window<0 | 报错 | KeyError |
| `test_ma_with_all_nan` | 全 NaN | 返回全 NaN | - |
| `test_ma_with_single_element` | 单元素 | 正确处理 | - |
| `test_ema_with_span_less_than_one` | span<1 | 报错 | ValueError |
| `test_macd_with_insufficient_data` | 数据少于 slow | 返回全 NaN | - |
| `test_macd_with_constant_series` | 常数列 | 返回全 0 | - |
| `test_macd_with_infinity_values` | 包含 inf | 处理得当 | - |
| `test_boll_with_std_zero` | std=0 | 正确处理 | - |
| `test_boll_width_with_zero_mid` | mid=0 | 避免除零 | inf |
| `test_boll_width_with_amplitude_zero` | amplitude=0 | 正确处理 | - |
| `test_wma_with_nan_values` | 包含 NaN | 正确传播 | - |
| `test_wma_with_infinity` | 包含 inf | 替换为 NaN | - |
| `test_ma_with_string_index` | 字符串索引 | 正确处理 | - |
| `test_ma_with_non_monotonic_index` | 非单调索引 | 正确处理 | - |

### 组合测试 (4 个测试)

| 测试用例 | 测试目标 |
|---------|---------|
| `test_rsrs_with_amplitude_zero_and_constant_beta` | RSRS 中 amplitude=0 且 β 恒定 |
| `test_pattern_with_extreme_values` | 形态检测中包含极端值 |
| `test_indicator_with_int64_overflow` | 可能导致 int64 溢出的计算 |
| `test_boll_with_int_max_value` | 接近 int 最大值的输入 |

## 代码薄弱环节分析

### 1. RSRS 信号的除零保护缺失

**位置**: `signals/rsrs.py` 第 92-93 行

```python
beta_mean = beta_series.rolling(window=self.window).mean()
beta_std = beta_series.rolling(window=self.window).std()
z_score = (beta_series - beta_mean) / beta_std  # beta_std 可能为 0
```

**问题**: 当 β 序列的标准差为 0 时（所有 β 值相同），`beta_std` 为 0，导致除零错误。

### 2. GapUp/GapDown 的 amplitude 检查不完整

**位置**: `signals/patterns.py` 第 198-200 行

```python
if prev_high.iloc[i] == 0:
    continue
gap_pct = (df["low"].iloc[i] - prev_high.iloc[i]) / prev_high.iloc[i]
```

**问题**: 只检查 `prev_high == 0`，但没有检查 `prev_high` 为 NaN 或极端小值的情况。

### 3. indicators 模块的 window 参数验证缺失

**位置**: `indicators/indicators.py` 的 `ma()` 函数

```python
def ma(series: pd.Series, window: int) -> pd.Series:
    _check_numeric(series, "ma")
    return series.rolling(window=window).mean()
```

**问题**: `ma()` 函数没有验证 `window` 参数是否为正数。当 `window <= 0` 时，`rolling()` 会抛出错误但错误信息不明确。

### 4. 三连阳/三连阴的 cum_return 计算可能为 0

**位置**: `signals/patterns.py` 第 330-336 行

```python
cum_return = df["close"].iloc[i] / df["close"].iloc[i - 2] - 1
strength = min(abs(cum_return) / 0.05, 1.0)
```

**问题**: 当价格恒定时，`cum_return = 0`，`strength = 0`。虽然不是错误，但 `strength = 0` 的信号可能被下游忽略或产生意外行为。

### 5. Boll 宽度相对模式的除零风险

**位置**: `indicators/indicators.py` 第 184 行

```python
if relative:
    width = width / mid.replace(0, np.nan)
```

**问题**: 虽然有 `replace(0, np.nan)`，但对于非常接近 0 的小数值，相对宽度可能产生非常大的值。

## 发现的潜在问题

### 问题 1: RSRS z_score 除零（高风险）

**严重程度**: 高

**位置**: `signals/rsrs.py` 第 93 行

**描述**: 当 β 序列标准差为 0 时，`z_score = (beta_series - beta_mean) / beta_std` 会产生除零错误。

**触发条件**:
- 数据期间价格完全线性（high/low 比值恒定）
- 数据期间价格完全恒定

**建议修复**:
```python
beta_std = beta_series.rolling(window=self.window).std()
# 添加 epsilon 避免除零
z_score = (beta_series - beta_mean) / beta_std.replace(0, np.nan)
z_score = z_score.fillna(0)  # 或其他处理策略
```

### 问题 2: indicators 缺少参数验证（中风险）

**严重程度**: 中

**位置**: `indicators/indicators.py` 的多个函数

**描述**: `ma()`、`ema()`、`wma()` 等函数没有验证 `window`/`span` 参数是否为正数。

**建议修复**:
```python
def ma(series: pd.Series, window: int) -> pd.Series:
    _check_numeric(series, "ma")
    if window <= 0:
        raise ValueError(f"window must be positive, got {window}")
    return series.rolling(window=window).mean()
```

### 问题 3: patterns 模块的除零保护不完整（低风险）

**严重程度**: 低

**位置**: `signals/patterns.py` 第 198 行

**描述**: `GapUpSignal` 只检查 `prev_high == 0`，但没有检查 NaN 或极端小值。

**建议修复**:
```python
if pd.isna(prev_high.iloc[i]) or prev_high.iloc[i] <= 0:
    continue
```

## 测试执行记录

- 测试文件: `tests/test_edge_case_20260523_new.py`
- 测试类数: 4
- 测试用例数: 34
- 通过数: 待测试环境验证
- 失败数: 待测试环境验证
- 错误数: 待测试环境验证

## 结论

本次刁钻角度测试从以下新角度编写了 34 个测试用例：

1. **RSRS 信号边界**: 测试了零波动、恒定比值、负斜率、极端值、重复日期等边界情况
2. **K线形态边界**: 测试了 amplitude=0、实体为 0、参数配置错误等情况
3. **技术指标边界**: 测试了 window=0/负数、全 NaN、单元素、int64 溢出等边界情况

发现的潜在问题：

| 问题 | 严重程度 | 模块 |
|------|----------|------|
| RSRS z_score 除零 | 高 | signals/rsrs.py |
| indicators 参数验证缺失 | 中 | indicators/indicators.py |
| patterns 除零保护不完整 | 低 | signals/patterns.py |

测试文件已创建，用户可在有完整依赖的环境中运行验证。

---
*报告生成时间: 2026-05-23 06:00*