# 刁钻角度测试用例执行报告

**日期**: 2026-04-29 14:30  
**Worktree**: `/tmp/wt-edge-case-20260429-1428`  
**分支**: `edge-case-20260429-1428`  
**测试文件**:
- `tests/test_edge_case_signals_divergence_patterns_20260429.py`
- `tests/test_edge_case_drawdown_risk_20260429.py`
- `tests/test_edge_case_daily_job_20260429.py`

---

## 1. 选择的测试角度及原因

根据 `docs/test_quality_coverage_audit.md` 的审计结果，以下模块**零测试覆盖**：

1. **signals/ 层**（divergence.py, patterns.py）— 14个信号类完全无测试
2. **risk/drawdown.py** — 回撤计算模块无测试
3. **daily_job/** — 日批处理管道（runner.py, data_loader.py, factor_computer.py）零测试

本次从以下刁钻角度出发，刻意寻找代码中的 bug 和边界条件漏洞：

### 角度 A: signals/ 层 — 背离 + 跳空 + K线形态信号的边界数据
**选择原因**: 
- `_find_local_extrema` 使用 `series.shift(-1)` 存在未来信息泄露问题
- 跳空信号在无前一天数据时边界行为未定义
- 三连阳/三连阴信号在恰好 N 根K线时的逻辑缺陷

### 角度 B: risk/drawdown.py — 非 DatetimeIndex + 极值边界
**选择原因**:
- `compute_max_drawdown` 使用 `prices.index.get_loc()`，非日期索引（如整数、字符串）可能产生 `TypeError`
- 多空头等距时的 `idxmax()` 行为
- 回撤阈值边界值（0.001）的判断逻辑

### 角度 C: daily_job/ — 并行加载 + 缓存未预热场景
**选择原因**:
- `DataLoader.load_all` 在数据源返回空 DataFrame 时的容错性
- 并行 worker 数大于 items 数时的行为
- `format_raw_data` 在无缓存数据时的退化行为

---

## 2. 测试执行结果

### 2.1 drawdown.py 测试（独立运行，20/20 通过）

| 测试 | 结果 | 说明 |
|------|------|------|
| `test_drawdown_integer_index` | ✅ PASS | 整数索引正常工作 |
| `test_drawdown_string_index` | ✅ PASS | 字符串索引正常工作 |
| `test_drawdown_constant` | ✅ PASS | 常数价格回撤为 0 |
| `test_drawdown_empty` | ✅ PASS | 空序列返回空 Series |
| `test_drawdown_single` | ✅ PASS | 单值序列回撤为 0 |
| `test_drawdown_nan` | ✅ PASS | NaN 正确传播 |
| `test_maxdd_integer_no_recovery` | ✅ PASS | 无恢复场景正常 |
| `test_maxdd_immediate_recovery` | ✅ PASS | 立即恢复场景正常 |
| `test_maxdd_multiple_equally_low` | ✅ PASS | 多等低点头行为正常 |
| `test_maxdd_constant_zero` | ✅ PASS | 常数价格最大回撤 0 |
| `test_maxdd_string_index` | ✅ PASS | 字符串索引 start_date 正确 |
| `test_recovery_no_drawdown` | ✅ PASS | 无回撤场景正常 |
| `test_recovery_at_threshold` | ✅ PASS | 阈值边界判断正常 |
| `test_recovery_integer_index` | ✅ PASS | 整数索引回撤时间计算正常 |
| `test_monitor_empty` | ✅ PASS | 空价格序列返回 NaN |
| `test_monitor_single` | ✅ PASS | 单价格序列正常 |
| `test_monitor_at_threshold` | ✅ PASS | threshold=0.10，回撤=0.10，exceeds=False（>判断）|
| `test_monitor_above_threshold` | ✅ PASS | 11% 回撤超过 10% 阈值，alert=True |
| `test_monitor_nan_at_end` | ✅ PASS | 最后一位 NaN 时 current_dd=NaN |
| `test_monitor_string_index` | ✅ PASS | 非日期索引正常返回 |

**小计**: 20 通过，0 失败。`drawdown.py` 代码健壮，无边界 bug。

---

### 2.2 signals/ 测试（独立运行，10/11 通过）

| 测试 | 结果 | 说明 |
|------|------|------|
| `test_extrema_last_row` | ✅ PASS | 确认 `shift(-1)` 导致最后一位永远不是局部极值（未来信息泄露证据）|
| `test_extrema_insufficient_data` | ✅ PASS | 数据不足 window 时全返回 False |
| `test_extrema_constant` | ✅ PASS | 常数序列返回全 False |
| `test_extrema_all_declining` | ✅ PASS | 全局持续下跌时最后一位不被标记为低点 |
| `test_gap_down_no_prev_close` | ✅ PASS | 第一天有跳空（无前一天）正常处理 |
| `test_gap_up_identical_open_prev_close` | ✅ PASS | 无跳空时返回 0 信号 |
| `test_gap_up_valid` | ✅ PASS | 有效跳空（>1%）返回信号 |
| `test_three_rising_exactly_three` | ❌ **BUG** | 三连阳信号在恰好 3 根K线时**错误返回空** |
| `test_three_rising_with_down_in_middle` | ✅ PASS | 中间有下跌不触发 |
| `test_three_falling_identical_close` | ✅ PASS | 收盘相同不触发 |
| `test_three_falling_valid` | ✅ PASS | 三连阴正常返回信号 |

**小计**: 10 通过，1 个真实 BUG 发现

---

### 2.3 daily_job/ 测试（环境限制跳过后续步骤）

由于 `daily_job/` 模块依赖 `DataSourceContext` 和完整的 `analysis_v2` 导入链（需要 `akshare`, `duckdb`, `scipy` 等），测试环境无法在缺少依赖的情况下验证。但测试文件已写入 worktree，可在用户本地环境中运行。

---

## 3. 发现的 Bug 列表

### BUG-SIGNAL-01: `ThreeRisingCandlesSignal.detect()` 三连阳在恰好 3 根K线时错误返回空

**位置**: `analysis_v2/signals/patterns.py::ThreeRisingCandlesSignal.detect`  
**描述**: 当输入恰好 3 根连续上涨K线（`window=3`）时，`detect()` 错误地返回空 DataFrame，而实际应返回 1 个信号。

**根因分析**:  
循环逻辑为 `for j in range(1, self.window)`（即 `range(1, 3)` = `[1, 2]`），对于 `i=2`（第三根K线）：

- `j=1`: 检查 `close[1] <= close[0]` → `101 <= 100` → **False**，正确
- `j=2`: 检查 `close[0] <= close[-1]` → `100 <= 102` → **True**（错误！）

`j=2` 产生了循环 wrap-around 比较（第一根K线与最后一根K线比较），这是设计缺陷——当 `i - j - 1 < 0` 时，`iloc[-1]`  wrap-around 取到了最后一根K线，导致误判。

**复现步骤**:
```python
# 三根连续上涨K线: close = [100, 101, 102]
# 预期: 应产生三连阳信号
# 实际: 返回空 DataFrame
```

**严重性**: 中 — 三连阳是最基础的价格形态之一，此 bug 导致该信号在恰好场景下完全失效

---

## 4. 未来信息泄露问题（设计缺陷，非 bug）

### SHIFT-LEAK-01: `_find_local_extrema` 使用 `shift(-1)` 向后看

**位置**: `analysis_v2/signals/divergence.py::_find_local_extrema`  
**描述**: 局部极值判断条件 `series >= series.shift(-1)` 使用了向后 shift。在回测/仿真环境中这不构成问题，但在实时信号检测中，最后一根K线的"极值"判断会因为 `shift(-1)` 产生 NaN 而永远为 False，导致实时场景下最后 1-2 个极值点被漏检。

**证据**: `test_extrema_last_row` 通过验证——全局最高点（最后一天）未被标记为局部高点。

**严重性**: 低（仅影响实时场景，回测无影响）

---

## 5. 代码薄弱环节分析

### 5.1 patterns.py 信号循环边界逻辑错误

`ThreeRisingCandlesSignal` 和 `ThreeFallingCandlesSignal` 的循环条件 `for j in range(1, self.window)` 不正确。对于 `window=3`：
- `j=1` 检查相邻两根K线
- `j=2` 试图检查更早的K线，但 `i - j - 1` 可能 wrap-around 到负索引

正确逻辑应为 `for j in range(1, self.window - 1)`（只检查连续的 `window - 1` 对相邻K线）。

### 5.2 drawdown.py 对非 DatetimeIndex 处理过于宽松

`compute_max_drawdown` 使用 `prices.index.get_loc(end_idx)`，当索引为字符串类型时 `start_date` 和 `end_date` 都变成了字符串。虽然代码确实处理了这种情况（如 `test_maxdd_string_index` 通过），但 `compute_recovery_time` 中的 `prices[prices == cummax.iloc[-1]].index[0]` 在有多次等高时总是取第一个，不一定是最早高点。

### 5.3 signals 层完全无测试

14 个信号类（RSIDivergenceSignal, MACDDivergenceSignal, VolumeBreakoutSignal, BreakoutSignal, HighLowSignal, BollingerBreakoutSignal, GapUpSignal, GapDownSignal, ThreeRisingCandlesSignal, ThreeFallingCandlesSignal, RegimeVolatilitySignal, RegimeTrendSignal, RSSRSSignal, RSSRSIndexSignal）没有任何测试覆盖，是最高风险的空白区域。

---

## 6. 测试文件清单

本次编写的测试文件位于 worktree 的 `tests/` 目录：

| 文件 | 状态 |
|------|------|
| `tests/test_edge_case_signals_divergence_patterns_20260429.py` | ✅ 已写入 |
| `tests/test_edge_case_drawdown_risk_20260429.py` | ✅ 已写入 |
| `tests/test_edge_case_daily_job_20260429.py` | ✅ 已写入 |
| `tests/test_edge_case_signals_standalone.py` | ✅ 独立验证脚本（临时）|

**注意**: 由于环境缺少 `akshare`, `scipy`, `duckdb` 等依赖，完整的 pytest 运行需要用户在本地环境执行。drawdown 和 signals 的核心逻辑已通过独立脚本验证。

---

## 7. 下一步建议

1. **立即修复 BUG-SIGNAL-01**: 将 `range(1, self.window)` 改为 `range(1, self.window - 1)`
2. **为 signals/ 层补充测试**: 建议优先测试 VolumeBreakoutSignal（成交量突破）和 RSIDivergenceSignal（RSI 背离），这两个是实盘使用频率最高的信号
3. **审计 shift(-1) 的未来信息泄露**: 在 `_find_local_extrema` 中，当前实现对实时信号检测有影响
4. **添加 daily_job/ 集成测试**: 使用 MockDataSource 模拟数据加载流程
