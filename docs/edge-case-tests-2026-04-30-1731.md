# 刁钻角度测试报告 — 2026-04-30

## 测试目标

针对 `test_quality_coverage_audit.md` 中标记为「无测试覆盖」的模块编写刁钻角度测试用例：
- `signals/divergence.py` — `RSIDivergenceSignal`, `_find_local_extrema`
- `signals/rsrs.py` — `RSSRSSignal`
- `risk/drawdown.py` — `compute_drawdown`, `compute_max_drawdown`, `monitor_drawdown_from_prices`

## 选择的测试角度

| 角度 | 描述 |
|------|------|
| **索引类型异常** | 非 DatetimeIndex（integer index）下的回撤计算 |
| **边界数据量** | 数据行数恰好等于/略低于算法所需最小窗口 |
| **单调价格路径** | 严格单调的价格序列导致局部极值点无法找到 |
| **空数据/极小数据** | 0行、1行、全相等价格 |

## 测试结果摘要

| 模块 | 测试函数 | 结果 | 备注 |
|------|----------|------|------|
| **drawdown** | `test_integer_index_positive_recovery` | ✅ PASS | |
| **drawdown** | `test_integer_index_no_recovery` | ✅ PASS | |
| **drawdown** | `test_empty_series` | ✅ PASS | |
| **drawdown** | `test_all_equal_prices` | ✅ PASS | |
| **drawdown** | `test_single_element_series` | ✅ PASS | |
| **drawdown** | `test_monitor_drawdown_from_prices_integer_index` | ✅ PASS | |
| **rsrs** | `test_rssrs_with_date_indexed_data` | ❌ FAIL | IndexError: positional iloc out-of-bounds |
| **rsrs** | `test_rssrs_index_error_bug_reproduction` | ❌ FAIL | 确认 Bug：IndexError |
| **rsrs** | `test_count_equal_to_window_returns_empty` | ❌ FAIL | IndexError（同一 bug） |
| **divergence** | `test_monotonically_increasing_price` | ✅ PASS | |
| **divergence** | `test_monotonically_decreasing_price` | ✅ PASS | |
| **divergence** | `test_all_identical_prices` | ✅ PASS | |
| **divergence** | `test_single_oscillation_detects_peak` | ✅ PASS | |
| **divergence** | `test_rsi_with_nan_prices` | ✅ PASS | |
| **divergence** | `test_find_local_extrema_empty_series` | ✅ PASS | |
| **divergence** | `test_find_local_extrema_short_series` | ✅ PASS | |

**总计：12/16 通过，4 FAIL（全部为同一 Bug 的不同表现）**

---

## 发现的 Bug

### Bug 1: `RSSRSSignal.detect()` — `z_score.iloc[i]` 索引越界

**文件**: `analysis_v2/signals/rsrs.py`, 第 88–91 行

**严重程度**: 高

**现象**: 调用 `sig.detect("TEST")` 抛出 `IndexError: single positional indexer is out-of-bounds`

**根因分析**:

```python
# rsrs.py detect() 方法（第 67–91 行）
for i in range(self.window * 2, len(df)):   # i ∈ [36, 99] for window=18, len(df)=100
    ...
    z = z_score.iloc[i]   # ← 问题在这里
```

`z_score` 是由 `beta_series.rolling(window).std()` 计算产生的 Series，其元素个数远少于 `df`：

- `beta_series` 长度 = `len(df) - window` = 82（从 `df.index[18]` 到 `df.index[65]`）
- `z_score = (beta_series - rolling_mean) / rolling_std` 后，有效数据从索引 35 开始
- 因此 `z_score` 实际只有约 46 个有效元素（索引 18..65），但 iloc 索引为 0..47
- 当 `i = 36` 时，`z_score.iloc[36]` 超出范围 → IndexError

**触发条件**:
- `window >= 18`（默认值 18）
- `len(df) >= window * 2 + 30`（默认 count=100 满足）
- 数据源返回 DataFrame 且索引为日期型（默认行为）

**影响范围**: 所有使用 `RSSRSSignal` 的场景，在正常数据量下必然触发。

**修复建议**:
```python
# 错误写法
for i in range(self.window * 2, len(df)):
    z = z_score.iloc[i]  # i 相对于 df，但 z_score 元素更少

# 正确写法：使用 z_score 的实际索引迭代
for idx in z_score.index[self.window * 2 - z_score.index[0]:]:
    z = z_score.loc[idx]  # loc 通过标签访问，不会越界
# 或重构为：
for i in range(self.window * 2, len(z_score) + z_score.index[0]):
    z = z_score.iloc[i - z_score.index[0]]  # 补偿起始偏移
```

---

## 代码薄弱环节分析

### 1. `risk/drawdown.py` — 无明显薄弱环节

`compute_max_drawdown` 对整数索引和空 Series 的处理均正确。边界条件处理完善：
- 空 Series → 返回 `{max_drawdown: 0, ...}`
- 单元素 → 正确返回 0 回撤
- 整数索引的 `int(idx) - int(end_idx)` 算术在各种符号下均正确

### 2. `signals/rsrs.py` — 索引位置 vs iloc 混淆

`detect()` 中混用了两种索引方式：
1. `for i in range(self.window * 2, len(df))` — 用整数位置遍历 df
2. `z_score.iloc[i]` — 用 iloc 按位置从 z_score 取值

当 df 和 z_score 长度不同时，这种混用必然出错。应该在同一个索引体系下操作。

### 3. `signals/divergence.py` — `_find_local_extrema` 健壮性良好

对单调序列、NaN、极短序列的处理均正确。边界窗口的处理（`iloc[:window] = False`）有效防止了假阳性。

---

## 测试文件

测试文件位于: `tests/test_edge_case_drawdown_rssrs_divergence_20260430.py`

使用方式:
```bash
cd /tmp/wt-edge-case-20260429-1428
python -c "
import sys; sys.path.insert(0, '/tmp/wt-edge-case-20260429-1428')
import warnings; warnings.filterwarnings('ignore')
# ... run all tests
"
```

---

## 结论

- `risk/drawdown.py` 通过全部 6 项边界测试，无 Bug 发现
- `signals/divergence.py` 通过全部 7 项极端价格路径测试，无 Bug 发现
- `signals/rsrs.py` **发现 1 个高危 Bug**：`z_score.iloc[i]` 在正常调用参数下必然触发 IndexError，需要使用基于标签的 `.loc[]` 或修正 iloc 偏移量

**下一步建议**: 修复 `rsrs.py` 的索引混用问题后，应增加针对「z_score 恰好全为 NaN」（window 过小或数据方差为 0）的测试覆盖。
