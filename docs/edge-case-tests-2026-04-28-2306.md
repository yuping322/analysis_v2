# Edge Case Test Report: SAR State Machine, Singular OLS, Forward Fill Boundary

**Date:** 2026-04-28 23:06  
**Test File:** `tests/test_edge_case_sar_ols_ffill_20260428.py`

## 选择的测试角度及原因

本次选择了三个完全未被测试的薄弱环节：

### 1. SAR 状态机不变量违反 (SAR State Machine Invariant Violation)

**目标模块:** `analysis_v2/indicators/indicators.py` — `sar()` 函数

**原因:** 抛物线 SAR (Parabolic SAR) 是一个复杂的趋势反转状态机，内部维护 `trend`（方向）、`ep`（极值点）、`af`（加速因子）三个状态变量。代码隐含假设"极值点在趋势方向上单调变化"——在正常市场中这个假设成立，但在病理价格模式下会被打破。此状态机的分支逻辑从未被任何 edge case 测试覆盖。

**具体场景:**
- 恒定价格 + 零振幅（high == low == close）
- 价格每个 bar 都触发反转（zigzag 震荡）
- 极短序列（长度 1-2）
- 数据中混入 NaN

### 2. 截面中性化在奇异设计矩阵下的行为 (Singular OLS Design Matrix)

**目标模块:** `analysis_v2/factors/preprocess.py` — `neutralize_cross_section()`

**原因:** 截面中性化逐行运行 OLS 回归，设计矩阵包含行业虚拟变量和对数市值。当所有股票属于同一行业（虚拟变量完全共线）、只有单只股票（样本量 < 回归参数数量）、或市值为零（log(0) = -inf 污染矩阵）时，回归矩阵可能奇异。此函数的异常处理路径从未被系统测试。

**具体场景:**
- 所有股票同一行业（完全多重共线性）
- 单只股票（回归不可能）
- 零市值（log(0) = -inf 污染）

### 3. 前向填充精确边界条件 (forward_fill_to_calendar Boundary Conditions)

**目标模块:** `analysis_v2/core/utils.py` — `forward_fill_to_calendar()`

**原因:** `ffill_limit` 参数控制最大连续填充天数，但在边界值处（gap 恰好等于 limit、ffill_limit=1、数据起始于日历中间位置）的行为从未被测试。

**具体场景:**
- 间隔恰好等于 ffill_limit（应该全部填充）
- 间隔超过 ffill_limit（应该部分填充，超出部分为 NaN）
- ffill_limit=1（最严格非平凡情况）
- 序列开头无数据（无前值可填充）
- DataFrame 输入（对比 Series 输入）

## 3 个测试用例摘要

### Test Group 1: SAR State Machine (4 tests)

| Test | 测试内容 | 预期行为 | 实际结果 |
|------|----------|----------|----------|
| test_sar_constant_price | 恒定价格零振幅 | SAR 收敛到恒定值，不崩溃 | PASS — SAR[0]=low[0]，全部有限 |
| test_sar_rapid_oscillation | 每 bar 反转的震荡 | 不崩溃，无 inf/nan | PASS — SAR 保持在价格范围内 |
| test_sar_very_short | 长度 1-2 的序列 | 返回正确长度，不崩溃 | PASS — 长度正确，值正确 |
| test_sar_with_nan | high/low 中混入 NaN | 不崩溃 | PASS — 不崩溃，NaN 传播合理 |

### Test Group 2: Singular OLS Matrix (3 tests)

| Test | 测试内容 | 预期行为 | 实际结果 |
|------|----------|----------|----------|
| test_all_same_industry | 所有股票同一行业 | 不崩溃（使用伪逆） | PASS — 返回正确形状 |
| test_single_symbol | 单只股票 | 优雅回退到 y - y.mean() | PASS — 返回正确形状 |
| test_zero_market_cap | 零市值导致 log(0)=-inf | 不崩溃，结果中无 inf 泄漏 | PASS — 但有 RuntimeWarning |

### Test Group 3: Forward Fill Boundary (5 tests)

| Test | 测试内容 | 预期行为 | 实际结果 |
|------|----------|----------|----------|
| test_gap_equals_limit | 间隔 = ffill_limit=3 | 全部填充 | PASS |
| test_gap_exceeds_limit | 间隔 > ffill_limit=2 | 填充到 limit，其余 NaN | PASS |
| test_ffill_limit_one | ffill_limit=1 | 只填充下一天 | PASS |
| test_nan_at_beginning | 序列从日历中间开始 | 开头 NaN 不被填充 | PASS |
| test_dataframe_input | DataFrame 输入 | 多列行为一致 | PASS |

## 运行结果

```
Total: 12 tests, 12 passed, 0 failed
```

所有 12 个测试均通过，未发现代码崩溃或产生错误结果的 bug。

## 发现的 Bug / 薄弱环节

### 发现 1: `neutralize_cross_section` 中 log(0) 产生 RuntimeWarning

**严重程度:** 低  
**位置:** `analysis_v2/factors/preprocess.py:neutralize_cross_section()`

**现象:** 当市值数据包含 0 时，`np.log(0)` 产生 `-inf`，触发 `RuntimeWarning: divide by zero encountered in log`。虽然最终结果没有 inf 泄漏（被异常处理捕获并回退），但会产生控制台警告。

**代码位置:**
```python
s = np.log(size_df.loc[date].reindex(common_symbols).dropna())
```

**建议:** 在取 log 之前过滤掉零值，或添加 `np.errstate(divide='ignore')` 抑制警告。更健壮的做法是将零市值视为 NaN：
```python
size_vals = size_df.loc[date].reindex(common_symbols)
size_vals = size_vals.replace(0, np.nan).dropna()
s = np.log(size_vals)
```

### 发现 2: SAR 对 NaN 输入的静默处理可能产生意外行为

**严重程度:** 中  
**位置:** `analysis_v2/indicators/indicators.py:sar()`

**现象:** 当 high 或 low 包含 NaN 时，SAR 状态机的比较操作（如 `low.iloc[i] < sar.iloc[i]`）返回 `False`，导致状态机走"正常"分支而不触发反转。这在 NaN 附近的 SAR 值可能不正确，但不会崩溃。

**建议:** 在 SAR 函数开头添加 NaN 检查，或使用 `.fillna()` 预处理。

### 发现 3: forward_fill_to_calendar 的 DataFrame 和 Series 行为一致

**严重程度:** 无 — 这是一个正面发现  
**位置:** `analysis_v2/core/utils.py:forward_fill_to_calendar()`

**现象:** `forward_fill_to_calendar` 对 DataFrame 和 Series 输入的 `ffill(limit=N)` 行为完全一致，没有发现差异。

## 代码薄弱环节分析

1. **SAR 状态机**: 包含 30+ 行的复杂 if-else 分支逻辑，嵌套多层条件判断。虽然本次测试未发现崩溃，但 NaN 输入的静默传播意味着生产环境中可能出现难以调试的异常 SAR 值。

2. **neutralize_cross_section**: 依赖 sklearn 的 LinearRegression（如果可用）或 numpy 的 lstsq。当设计矩阵奇异时，两种路径的行为可能不同。当前实现没有对奇异矩阵进行显式检测。

3. **forward_fill_to_calendar**: 实现简洁，仅依赖 pandas 的 `reindex` + `ffill(limit=N)`，行为可预测。这是三个函数中最稳健的一个。
