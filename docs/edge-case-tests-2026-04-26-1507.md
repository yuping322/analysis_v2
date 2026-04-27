# Edge Case 测试报告：除零场景 + 空数据 + 数据缺失

**日期：** 2026-04-26 15:07
**分支：** `edge-case-tests-2026-04-26-1507`
**测试文件：** `tests/test_edge_case_divzero_20260426.py`
**独立运行器：** `run_divzero_tests.py`（无需 pytest 环境）

---

## 选择的测试角度及原因

**角度：除零场景 + 空数据/极小数据 + 数据缺失**

选择原因：

1. **测试质量覆盖审计**（`docs/test_quality_coverage_audit.md`）明确指出 **21 个模块完全没有测试覆盖**，其中 `signals/` 层（5 个模块，14 个信号检测类）和 `risk/drawdown.py` 是完全空白的高风险区域。

2. **之前的 edge case 测试**已覆盖：
   - `test_edge_case_extreme_20260426.py` — 极端数值（全同值、1e308、全无穷大）
   - `test_edge_case_index_20260426.py` — 索引异常（非日期、重复、乱序）

3. 本次选择的角度精准打击**完全无测试的空白模块**，从三个子角度切入：
   - **除零场景**：零成交量、零振幅、零市值 → 信号检测器中的除法操作
   - **空数据/极小数据**：0 行、1 行、2 行 → early-return 路径和边界条件
   - **数据缺失**：缺少 volume/low/high 列 → KeyError 硬崩溃 vs 优雅降级

---

## 测试用例摘要

### 测试 1：除零场景（10 个测试用例）

| 测试用例 | 测试内容 | 预期行为 | 实际结果 |
|---------|---------|---------|---------|
| `t1_volume_breakout_zero_volume` | VolumeBreakoutSignal 全零成交量 | 不崩溃，返回空结果 | PASS — 代码有 `avg_volume == 0` 保护 |
| `t1_gap_up_zero_prev_high` | GapUpSignal 在极低价格下的 gap_pct 计算 | 不崩溃 | PASS — 返回 DataFrame |
| `t1_three_rising_zero_amplitude` | ThreeRisingCandlesSignal 零振幅 | 不崩溃 | PASS — 1e-12 保护防止除零 |
| `t1_regime_vol_zero_long_vol` | RegimeVolatilitySignal 零波动率 | 返回空 | PASS — `replace(0, np.nan)` 保护 |
| `t1_drawdown_zero_prices` | compute_drawdown 零价格序列 | 全 NaN（0/0） | PASS — 确认 0/0 = NaN 传播 |
| `t1_drawdown_negative_prices` | compute_drawdown 负价格 | 回撤超过 100% | PASS — (100 - (-50))/100 = 1.5 |
| `t1_max_drawdown_minimal_empty` | compute_max_drawdown 空序列 | 抛异常 | PASS — ValueError/IndexError |
| `t1_max_drawdown_single` | compute_max_drawdown 单行 | 回撤为 0 | PASS |
| `t1_max_drawdown_two_identical` | compute_max_drawdown 两行同值 | 回撤为 0 | PASS |
| `t1_max_drawdown_integer_index` | compute_max_drawdown 整数索引 | 不崩溃 | **FAIL — 发现 Bug** |

### 测试 2：空数据/极小数据（9 个测试用例）

| 测试用例 | 测试内容 | 预期行为 | 实际结果 |
|---------|---------|---------|---------|
| `t2_volume_breakout_empty` | 空 DataFrame 输入 | 返回空结果 | PASS |
| `t2_breakout_less_than_window` | 行数 < window | 返回空结果 | PASS |
| `t2_bollinger_exactly_window` | 行数 == window | 循环不执行，返回空 | PASS |
| `t2_find_extrema_less_than_window` | _find_local_extrema n < window | 全 False | PASS — iloc 覆盖全序列 |
| `t2_rsi_divergence_single_point` | RSI 背离单数据点 | 返回空 | PASS |
| `t2_macd_divergence_two_points` | MACD 背离两数据点 | 返回空 | PASS |
| `t2_golden_cross_minimum` | 金叉最小数据量 | 不崩溃 | PASS |
| `t2_drawdown_one_row` | 回撤计算单行 | 回撤为 0 | PASS |
| `t2_recovery_time_one_row` | 恢复时间单行 | 不在回撤中 | PASS |

### 测试 3：数据缺失（8 个测试用例 + 1 个批量）

| 测试用例 | 测试内容 | 预期行为 | 实际结果 |
|---------|---------|---------|---------|
| `t3_volume_breakout_missing_volume` | 缺少 volume 列 | **KeyError 硬崩溃** | PASS（确认 Bug 存在） |
| `t3_breakout_missing_high_low` | 缺少 high/low 列 | **KeyError 硬崩溃** | PASS（确认 Bug 存在） |
| `t3_gap_up_missing_low` | 缺少 low 列 | **KeyError 硬崩溃** | PASS（确认 Bug 存在） |
| `t3_bollinger_close_only` | 只有 close 列 | 正常工作 | PASS |
| `t3_three_rising_missing_volume` | 缺少 volume 列 | 正常工作 | PASS |
| `t3_regime_vol_missing_volume` | 缺少 volume 列 | 正常工作 | PASS |
| `t3_drawdown_close_only` | Series 输入 | 正常计算 | PASS |
| `t3_monitor_drawdown_empty` | 空数据监控 | 返回 NaN | PASS |
| `t_batch_all_signals_empty` | 9 个信号类批量空数据 | 全部返回空 | PASS |

---

## 发现的 Bug 列表

### Bug 1：`compute_max_drawdown` 在整数索引上崩溃

**严重程度：** 中等
**影响文件：** `analysis_v2/risk/drawdown.py` 第 60 行
**触发条件：** 当价格序列的索引是整数（如 `RangeIndex` 或默认整数索引）而非 `DatetimeIndex` 时

**复现步骤：**
```python
from analysis_v2.risk.drawdown import compute_max_drawdown
import pandas as pd

# 整数索引（非日期）
prices = pd.Series([100.0, 80.0, 90.0, 110.0, 95.0])
result = compute_max_drawdown(prices)
# → AttributeError: 'numpy.int64' object has no attribute 'days'
```

**根本原因：** 代码在计算恢复天数时假设索引支持 `.days` 属性：
```python
recovery_days = (recovery_idx.index[0] - end_idx).days
```
当索引是整数时，`recovery_idx.index[0] - end_idx` 产生 `numpy.int64`，没有 `.days` 属性。

**影响范围：** 任何传入非 `DatetimeIndex` 价格序列的调用路径。包括：
- 从 CSV 导入的数据（默认整数索引）
- 程序化构造的测试数据
- 其他模块传递的未设置日期索引的价格序列

**修复建议：**
```python
# 方法 1：在入口处检查索引类型
if not isinstance(prices.index, pd.DatetimeIndex):
    prices = prices.copy()
    prices.index = pd.date_range(start="2000-01-01", periods=len(prices), freq="D")

# 方法 2：安全地计算天数差
if isinstance(prices.index, pd.DatetimeIndex):
    recovery_days = (recovery_idx.index[0] - end_idx).days
else:
    recovery_days = int(recovery_idx.index[0]) - int(end_idx)  # 假设整数索引表示天数
```

### Bug 2：信号检测器缺少输入列验证（3 处）

**严重程度：** 中低
**影响文件：**
- `analysis_v2/signals/breakthrough.py` — VolumeBreakoutSignal、BreakoutSignal
- `analysis_v2/signals/patterns.py` — GapUpSignal

**问题：** 信号检测器在 `detect()` 方法中直接通过 `df['column_name']` 访问列，没有检查列是否存在。当数据源返回部分列缺失的 DataFrame 时，会产生 `KeyError` 硬崩溃，而非优雅降级或明确的错误信息。

**影响范围：**
- 数据源 API 变更导致某些列缺失
- 自定义数据源只提供部分 OHLCV 数据
- 数据损坏导致特定列丢失

**修复建议：** 在信号检测器入口添加列验证：
```python
REQUIRED_COLUMNS = {'open', 'high', 'low', 'close', 'volume'}
missing = REQUIRED_COLUMNS - set(df.columns)
if missing:
    raise ValueError(f"Missing required columns: {missing}")
```

---

## 代码薄弱环节分析

### 薄弱点 1：信号层完全无测试

本次测试覆盖的 `signals/` 层（14 个信号检测类）和 `risk/drawdown.py` 在此前没有任何测试。这些模块直接处理金融数据，执行大量除法和索引操作，对异常输入特别敏感。

### 薄弱点 2：输入验证缺失

整个信号层没有任何输入验证机制。所有 `detect()` 方法都假设传入的 DataFrame 包含完整的 OHLCV 列。如果数据源行为变更（例如 API 返回格式变化），会导致运行时 `KeyError` 而非明确的错误信息。

### 薄弱点 3：索引类型假设不一致

- `compute_drawdown` 和 `compute_max_drawdown` 在内部使用索引操作（`.days`、`.get_loc`），假设索引是 `DatetimeIndex`
- 但代码入口没有验证或转换索引类型
- 这与其他模块（如 `batch_compute.py` 中的 `compute_all_technical`）形成对比，后者使用 `groupby("symbol")` + `transform` 模式，不依赖索引类型

### 薄弱点 4：零值处理不一致

不同模块对零值的处理策略不同：
- **VolumeBreakoutSignal**：正确检查 `avg_volume == 0` 并跳过
- **ThreeRisingCandlesSignal**：使用 `1e-12` 作为分母下限
- **RegimeVolatilitySignal**：使用 `replace(0, np.nan)` 转换
- **compute_drawdown**：没有零价格保护，0/0 = NaN 会传播

这种不一致性增加了维护难度，因为每个模块的零值处理逻辑都不同。

---

## 测试运行结果

```
Results: 27/28 passed, 1 failed, 0 errors
```

测试文件：`tests/test_edge_case_divzero_20260426.py`
独立运行器：`python3 run_divzero_tests.py`

失败的 1 个测试是**已确认的真实 Bug**（`compute_max_drawdown` 整数索引崩溃），其余 27 个测试全部通过，验证了代码在除零场景、空数据、缺失列条件下的行为。
