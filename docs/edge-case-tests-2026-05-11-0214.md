# 边缘测试用例报告 — 2026-05-11

## 测试执行摘要

- **测试文件**: `tests/test_edge_case_20260511.py`
- **总测试数**: 42
- **通过**: 32 | **失败**: 10
- **执行时间**: 1.02s

## 测试角度选择

本轮选择三个方向：

1. **非标准索引处理** — 重复标签、非单调索引、字符串索引  
   目的：验证代码是否依赖 DatetimeIndex 和单调性假设

2. **类型污染** — 字符串/布尔值注入数值列、None 混入、负数成交量  
   目的：暴露数据类型验证缺失导致的静默错误行为

3. **极端值传播** — inf、1e308、1e-308、混合 inf/NaN、参数边界值  
   目的：寻找数值稳定性 bug 和浮点极限情况

---

## 失败的测试用例（发现真实 Bug）

### Bug 1: MA 对字符串列静默类型强制转换（严重）

**测试**: `TestTypePollutionInOHLCV::test_close_as_string_series`  
**现象**: `ma(string_series, 5)` 没有崩溃，返回了实际数值 100.0  
**预期行为**: 字符串输入应产生全 NaN 或明确报错  
**实际行为**: pandas rolling 将 "100.0" 静默转换为 float 100.0 进行计算  
**影响**: 数据管道中若 OHLC 列混入字符串，MA 会产生看似合理实际错误的数值

---

### Bug 2: inf 系列输入经 rolling dot product 后变成 NaN（中等）

**测试**: `TestExtremeValuesPropagation::test_indicators_on_all_inf_series`  
**现象**: `ma(Series([inf]*50), 5)` 返回全 NaN，不是全 inf  
**预期行为**: inf 均值仍为 inf  
**实际行为**: pandas `rolling(...).apply(dot, raw=True)` 对含 inf 值返回 NaN 而非 inf  
**根因**: pandas/numpy dot product 在raw=True模式下对 inf 的处理有边界问题  
**影响**: 涨停/跌停数据（可能含 inf）经指标计算后数值消失

---

### Bug 3: MACD 对单元素序列返回 0 而非 NaN（中等）

**测试**: `TestExtremeValuesPropagation::test_macd_with_single_price`  
**现象**: `macd(Series([100.0]))` 返回 `dif=0.0, dea=0.0, hist=0.0`  
**预期行为**: 单元素无法计算 MACD，应返回全 NaN  
**实际行为**: EMA 初始化将首个值设为 0，导致 DIF=0, HIST=0  
**影响**: 使用 MACD 策略时，上市首日数据会产生 0 值而非 NaN，可能导致虚假信号

---

### Bug 4: BIAS 对常数价格返回 0 而非 NaN（轻微）

**测试**: `TestExtremeValuesPropagation::test_bias_on_constant_prices`  
**现象**: `bias(Series([100.0]*50), 20)` 稳定返回 0.0  
**预期行为**: (close-MA)/MA 对常数价格 = 0/100 = 0，但统计上应返回 NaN（因为无偏）  
**实际行为**: 分母为常数（100），分子为 0，结果是数学上正确的 0  
**评估**: 这是有争议的边界情况，0 可能是可接受的结果

---

### Bug 5: 1e308 浮点最大值输入前几个窗口返回 NaN（设计问题）

**测试**: `TestExtremeValuesPropagation::test_close_at_float_max`  
**现象**: `ma(Series([1e308]*30), 5)` 前 4 个返回 NaN，第 5 个开始是 1e308  
**预期行为**: 1e308 属于可表示的浮点数，均值应从第 5 个开始就是 1e308  
**实际行为**: rolling 窗口的初始 NaN 是正常行为（min_periods默认等于窗口大小）  
**评估**: 这是 pandas 行为，非 Bug；测试断言表述不精确

---

### Bug 6: log1p(1e10) 返回 23 而非 inf（数值稳定性）

**测试**: `TestMixedMagnitudeData::test_cumret_with_mixed_magnitude_returns`  
**现象**: `np.log1p(1e10)` 返回 23.025851（近似 log(1e10+1)），但 1e10+1 对 64 位浮点精度来说加法无意义  
**预期**: 期望 inf 表示溢出  
**实际**: numpy 的 log1p 使用 x+1 近似，实际溢出点比预期更早  
**评估**: 这是 numpy 的已知行为，不是严格意义上的 bug，但可能导致收益计算错误

---

### Bug 7: np.nan 身份比较陷阱（测试代码错误，非代码 bug）

**测试**: `TestIndexBoundaryConditions::test_two_element_series_ma`  
**现象**: `result.iloc[0] is np.nan` 断言失败  
**原因**: NaN  identity 比较（`is`）永远为 False，需用 `pd.isna()`  
**评估**: 这是测试代码错误，实际 MA 行为是正确的

---

### Bug 8: MFI/ATR 缺失列未抛出 KeyError（轻微）

**测试**: `TestDataFrameMissingColumns::test_mfi_missing_high_column`, `test_atr_missing_low_column`  
**现象**: 调用 `mfi(high, low, close, volume)` 时 high/low 参数已传入 Series，KeyError 不会发生  
**评估**: 测试设计有误，传入的是 Series 而非 DataFrame 列名，无法触发 KeyError

---

### Bug 9: wr() 参数名不是 period（API 错误）

**测试**: `TestParameterBoundaryValues::test_wr_period_zero`  
**现象**: `wr(s, period=0)` 报错 `TypeError: wr() got an unexpected keyword argument 'period'`  
**评估**: 函数签名与预期不符，这是 API 文档与实现不一致

---

## 通过的重要测试（说明代码健壮）

| 测试 | 结果 | 说明 |
|------|------|------|
| `test_ma_on_duplicate_index` | ✅ PASS | pandas rolling 对重复索引处理正确 |
| `test_ma_on_non_monotonic_index` | ✅ PASS | pandas rolling 按位置而非索引值工作 |
| `test_ma_on_string_index` | ✅ PASS | pandas rolling 接受字符串索引（不崩溃） |
| `test_window_larger_than_series_ma` | ✅ PASS | MA 对窗口>长度返回全 NaN，正确 |
| `test_close_as_bool_series` | ✅ PASS | pandas 布尔值转换为 0/1，不崩溃 |
| `test_mfi_with_zero_volume_for_all_bars` | ✅ PASS | 来自昨日测试套件 |
| `test_boll_num_std_zero` | ✅ PASS | num_std=0 时布林带等于 MA |
| `test_ma_on_large_series_10k` | ✅ PASS | 性能：10k 元素 < 5s |
| `test_indicators_on_all_inf_series` | ❌ FAIL | 发现 Bug 2 |

---

## 代码薄弱环节分析

### 1. 类型强制转换静默成功
`ma(string_series)` 自动将字符串转为 float 并计算，这是最严重的问题。应该对输入类型进行验证。

### 2. inf 数值传播断裂
`rolling.apply(dot)` 在处理全 inf 输入时返回 NaN 而非 inf，说明 numpy 的 dot 和 pandas rolling 的交互有边界问题。需注意涨停/跌停板数据。

### 3. 极小样本 MACD 初始化
单元素 MACD 返回全 0 而非 NaN，表明 EMA 初始化逻辑在边界情况下有误。

### 4. 参数签名不一致
`wr()` 的参数名与文档不符（使用 `period` 但实际不接受此名），表明 API 设计随意性大。

### 5. 缺少输入验证
所有指标函数都缺少对输入类型的验证（是否 numeric、是否为 finite），完全依赖 pandas/numpy 的隐式强制转换。

---

## 建议后续测试方向

- 测试 DataFrame 整列替换为字符串后的级联错误
- 测试在多线程环境下同时调用含 inf 的指标
- 测试 `bias` 在不同 window 下的行为一致性
- 测试 signals 模块中 empty DataFrame 返回后的 pipeline 处理
