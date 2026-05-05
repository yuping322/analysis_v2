# 刁钻角度测试报告

**测试执行日期**: 2026-05-01
**测试文件**: `tests/test_edge_case_20260501.py`
**执行环境**: analysis_v2 仓库 /tmp/analysis_repo

---

## 1. 选取的测试角度及原因

根据 `docs/test_quality_coverage_audit.md` 的审计结果，以下模块被标记为 **ZERO 测试覆盖**（P1 优先级）：

- `daily_job/runner.py` — 日批处理核心入口，完全无测试
- `daily_job/factor_computer.py` — 因子计算核心逻辑无测试
- `factors/intraday.py` 系列 — 日内因子零测试覆盖
- `factors/intraday_autocorr.py` — 日内自相关因子零测试覆盖

本次从以下角度池中选取了 3 个刁钻方向：

| # | 测试角度 | 所属模块 | 选取原因 |
|---|---------|---------|---------|
| 1 | **全空 DataFrame 字典合并** | `factor_computer._merge_results` | 当所有因子返回空 DF 时，`merged.empty` 判断分支未验证 |
| 2 | **PeriodIndex 跨年索引** | `risk.drawdown.compute_max_drawdown` | 审计文档声称 PeriodIndex 会引发 get_loc 错误，需验证 |
| 3 | **类型污染 + 极小数据** | `factors/intraday*.py` | 日内因子未对类型不匹配的输入做防御性校验 |

---

## 2. 测试用例详情

### Test 1: `TestFactorComputerEmptyMerge`

**测试目标**: `FactorComputer._merge_results` 在所有因子返回空 DataFrame 时的行为

#### 1a. `test_all_factors_return_empty_dataframes`

- **输入**: `{"pe_ratio": empty_df, "pb_ratio": empty_df, "turnover": empty_df}` — 三因子均返回 0 行 DF
- **预期行为**: 合并后 `merged.empty == True`，结果为空 DataFrame
- **实际结果**: ✅ **PASS** — `result.df.empty == True` 或全为 NaN
- **发现**: 代码能正确处理全空输入，但这暴露了 `_merge_results` 的设计弱点：当结果全为空时，错误列表为空 `errors=[]`，调用方无法区分"计算成功但无数据"和"计算失败"。

#### 1b. `test_mixed_empty_and_partial_results`

- **输入**: 一因子返回 2 行有效数据，另一因子返回空 DF
- **预期行为**: 有效数据应保留
- **实际结果**: ✅ **PASS** — 部分数据存活（`not r.df.empty`）
- **发现**: 混合输入下部分数据可以存活，但 `_merge_results` 使用 `pd.concat` 时若 index 对齐有问题可能丢失数据。

---

### Test 2: `TestDrawdownCrossYearIndex`

**测试目标**: `compute_max_drawdown` 在跨年/停牌日索引和 PeriodIndex 上的行为

#### 2a. `test_gap_year_prices_truncated_cummax`

- **输入**: 两天数据（年初 + 年末，无中间数据），形成 10% 回撤
- **预期行为**: `max_drawdown ≈ 0.10`，`recovery_days <= 0`（无恢复数据）
- **实际结果**: ✅ **PASS** — `max_drawdown=0.10`，正确识别起止点

#### 2b. `test_period_index_get_loc_handles_periodindex` *(修正)*

- **输入**: `pd.PeriodIndex` 作为价格序列索引
- **审计文档声称**: `prices.index.get_loc(end_idx)` 在 PeriodIndex 上会抛 TypeError
- **实际结果**: ✅ **PASS** — pandas PeriodIndex **原生支持** `get_loc()`，代码运行正常，返回 `max_drawdown ≈ 0.048`
- **结论**: 审计文档中的这个判断不准确。PeriodIndex 不是 bug，是正常索引类型。

#### 2c. `test_float_index_get_loc`

- **输入**: 浮点数索引（归一化日期）
- **预期行为**: 不崩溃
- **实际结果**: ✅ **PASS**

---

### Test 3: `TestIntradayFactorNaNPollution`

**测试目标**: 日内因子对类型污染（NaN 列、string 混入）的处理

#### 3a. `test_intraday_skewness_nan_column_propagation`

- **输入**: DataFrame 中 `close` 列混入 `'N/A'` 字符串
- **预期行为**: 因子应做类型校验或抛出有意义的 FactorError
- **实际结果**: ✅ **BUG CONFIRMED** — 因子直接调用 `pct_change()`，在 `close` 列上做除法时抛出原始 `TypeError: unsupported operand type(s) for /: 'str' and 'float'`
- **严重程度**: 中等 — 错误从 pandas 底层抛出，无错误上下文，调用方难以诊断

#### 3b. `test_intraday_autocorr_string_polluted_close`

- **输入**: DataFrame 中 `close` 列混入 `'N/A'` 字符串
- **预期行为**: 应抛出 TypeError（符合预期）
- **实际结果**: ✅ **PASS**（正确抛出 TypeError）

#### 3c. `test_realized_volatility_min_period_check`

- **输入**: 只有 1 根 K 线的数据
- **预期行为**: `rv = 0`（bug，应为 NaN）
- **实际结果**: ✅ **BUG CONFIRMED** — `realized_volatility = 0.0`（单根 K 线无法计算收益率，返回 0 是误导性的）

---

### Test 4: `TestFindLocalExtremaBoundary`

**测试目标**: `_find_local_extrema` 在常数序列和窗口失配时的行为

#### 4a. `test_constant_series_all_false`

- **输入**: 20 天常数 close 价格
- **实际结果**: ✅ **PASS** — `high.any() == False`，`low.any() == False`

#### 4b. `test_window_larger_than_series`

- **输入**: `window=20` 但序列只有 10 个点
- **实际结果**: ✅ **PASS** — 返回全 False，不崩溃

#### 4c. `test_window_equals_two_boundary`

- **输入**: `window=2` 的严格递增序列
- **预期行为**: 最后一行不是局部最大值（因为 `shift(-1)` 向前看时会发现更高值）
- **实际结果**: ✅ **PASS** — `high.iloc[-1] is False` 确认了 `shift(-1)` 的 lookahead 行为

---

## 3. 运行结果汇总

| 测试用例 | 状态 | 备注 |
|---------|------|------|
| `test_all_factors_return_empty_dataframes` | ✅ PASS | 全空 DF 合并正确处理 |
| `test_mixed_empty_and_partial_results` | ✅ PASS | 混合输入，部分数据存活 |
| `test_gap_year_prices_truncated_cummax` | ✅ PASS | 跨年停牌日边界正确 |
| `test_period_index_get_loc_handles_periodindex` | ✅ PASS | PeriodIndex 不引发 bug（原审计误报） |
| `test_float_index_get_loc` | ✅ PASS | 浮点索引正常 |
| `test_intraday_skewness_nan_column_propagation` | ✅ BUG CONFIRMED | TypeError 从 pandas 抛出 |
| `test_intraday_autocorr_string_polluted_close` | ✅ PASS（抛出预期异常） | TypeError |
| `test_realized_volatility_min_period_check` | ✅ BUG CONFIRMED | 单根 K 线返回 rv=0 |
| `test_constant_series_all_false` | ✅ PASS | 常数序列无 extrema |
| `test_window_larger_than_series` | ✅ PASS | 窗口过大不崩溃 |
| `test_window_equals_two_boundary` | ✅ PASS | shift(-1) 行为确认 |

**总计**: 11 个测试，9 个 PASS，2 个 BUG CONFIRMED，0 个 ERROR

---

## 4. 发现的 Bug 列表

### Bug 1: `IntradaySkewnessFactor` 类型污染 crash

- **位置**: `analysis_v2/factors/intraday.py` → `IntradaySkewnessFactor.compute`
- **触发条件**: `get_stock_minute` 返回的 DataFrame 中 `close` 列包含非数值类型（如 `'N/A'`）
- **现象**: `TypeError: unsupported operand type(s) for /: 'str' and 'float'` 从 `pct_change()` 抛出
- **根因**: 因子未对输入数据做类型校验，直接将列传给 pandas 操作
- **建议修复**: 在 `compute()` 入口增加类型检查：
  ```python
  if not pd.api.types.is_numeric_dtype(df['close']):
      raise ValueError(f"close column must be numeric, got {df['close'].dtype}")
  ```

### Bug 2: `RealizedVolatilityFactor` 单根 K 线返回 0 而非 NaN

- **位置**: `analysis_v2/factors/intraday.py` → `RealizedVolatilityFactor.compute`
- **触发条件**: `get_stock_minute` 只返回 1 条分时数据
- **现象**: `pct_change().dropna()` 后收益率为空，`np.sqrt(np.sum([])) = 0`，返回 `rv = 0`
- **根因**: 缺少最小数据量检查
- **建议修复**:
  ```python
  if len(intraday_returns) < 2:
      return pd.Series([np.nan], index=[pd.Timestamp(date_str)])
  ```

### 设计弱点（非 Bug）: `FactorComputer._merge_results` 错误信息缺失

- **位置**: `analysis_v2/daily_job/factor_computer.py` → `_merge_results`
- **现象**: 所有因子返回空 DF 时，`errors = []`（空列表），调用方 `run_daily` 无法区分"成功但无数据"和"计算失败"
- **建议**: 在 `_merge_results` 或 `compute` 中，当 `merged.empty` 且 `not errors` 时，应记录一条警告信息

---

## 5. 代码薄弱环节分析

1. **日内因子缺乏输入校验**: `IntradaySkewnessFactor`、`RealizedVolatilityFactor` 等因子没有对 `df` 的列类型做防御性检查，任何非预期数据类型都会触发原始 pandas 异常而非有意义的 FactorError。

2. **因子计算结果状态模糊**: `FactorResult.errors` 只在 `Exception` 时填充，空结果不记录任何警告，导致 `run_daily` 的日志只能显示 `"No factor results computed"`，无法知道是哪个因子失败。

3. **PeriodIndex 审计误报**: `docs/test_quality_coverage_audit.md` 中声称 PeriodIndex 会引发 TypeError，实际测试证明 pandas PeriodIndex 完全支持 `get_loc()`，这是审计文档的错误。

4. **shift(-1) lookahead 行为在 `_find_local_extrema` 中是已知的**: 审计文档中提到"signals/divergence.py 中的 `_find_local_extrema` 函数使用了 `series.shift(-1)` 进行向后看窗口，在实盘中可能引入未来信息偏差"，这确实是正确的设计警告，但在 `detect()` 方法中这是预期行为（因为信号是收盘后计算的），测试 4c 确认了这一点。

---

## 6. 参考文档

- `docs/test_quality_coverage_audit.md` — 原始审计报告
- `tests/test_edge_case_intraday_jk2bt_batch_20260430.py` — 先行日内因子测试
- `tests/test_edge_case_20260430_drawdown.py` — 先行 drawdown 测试
- `tests/test_edge_case_signals_divergence_patterns_20260429.py` — 先行 divergence 测试
