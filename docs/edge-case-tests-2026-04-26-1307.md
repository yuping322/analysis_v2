# Edge Case 测试报告：索引异常

**日期：** 2026-04-26 13:07
**分支：** `edge-case-tests-2026-04-26-1307`
**测试文件：** `tests/test_edge_case_index_20260426.py`
**测试文件：** `run_index_tests.py`（独立运行脚本，用于无 pytest 环境）

---

## 选择的测试角度及原因

**角度：索引异常 — 非日期索引、重复索引、乱序索引**

选择原因：

1. 代码库中有 **100+ 行**使用了 `df.index <= pd.Timestamp(end_date)` 模式（在 `factors/northbound.py`、`factors/style_growth.py`、`factors/custom.py`、`factors/barra.py`、`daily_job/data_loader.py`、`data/akshare_adapter.py` 等模块中），但没有任何代码检查索引类型是否为 DatetimeIndex。如果传入整数索引，在 pandas 2.x + numpy 2.x 环境下会抛出 `TypeError`。

2. 测试质量覆盖审计（`docs/test_quality_coverage_audit.md`）指出 `signals/` 层（14 个信号检测类）和 `daily_job/` 管道完全没有测试，而这些模块大量依赖索引操作（`iloc[0]`、`index.get_loc`、`index.min/max`）。

3. 现有测试（`test_edge_case_20260426.py`）已覆盖缓存一致性角度，`test_numerical_stability.py` 已覆盖极端数值角度，索引异常角度尚未被覆盖。

---

## 测试用例摘要

### Section 1: 非日期索引（7 个测试用例 + 2 个集成测试）

| 测试 | 测试内容 | 预期行为 | 实际结果 |
|------|----------|----------|----------|
| `test_ma_with_integer_index` (parametrize w=5,20,60) | MA 在 RangeIndex 上的行为 | 正常计算，前 window-1 个值为 NaN | PASS |
| `test_rsi_with_integer_index` | RSI 在 RangeIndex 上的行为 | 正常计算，产生有效值 | PASS |
| `test_momentum_with_integer_index` | Momentum 在 RangeIndex 上的行为 | 正常计算 | PASS |
| `test_volatility_with_integer_index` | Volatility 在 RangeIndex 上的行为 | 正常计算 | PASS |
| `test_kdj_with_integer_index` | KDJ 在 RangeIndex 上的行为 | K/D/J 都正常返回 | PASS |
| `test_reindex_to_timestamp_raises_type_error` | `df.index <= pd.Timestamp` 在整数索引上 | **抛出 TypeError**（这是已存在的 bug） | PASS（确认 bug 存在） |
| `test_batch_compute_with_int_date_col` | `compute_ma/rsi/vol_ratio` 在整数日期列上 | 正常执行 | PASS |

### Section 2: 重复索引（5 个测试用例）

| 测试 | 测试内容 | 预期行为 | 实际结果 |
|------|----------|----------|----------|
| `test_rolling_on_duplicate_index` | Rolling 在重复日期索引上的行为 | 不崩溃，按位置计算 | PASS |
| `test_rsi_on_duplicate_index` | RSI 在重复日期索引上的行为 | 不产生 inf | PASS |
| `test_batch_compute_with_duplicate_dates` | `compute_ma` 在重复日期数据上的行为 | 正常执行 | PASS |
| `test_groupby_first_on_duplicate_index` | `groupby().first()` 在重复索引上的行为 | 每组返回一行 | PASS |
| `test_merge_cartesian_on_duplicate_keys` | Merge 在重复键上的行为 | **笛卡尔积膨胀**：2x2=4 行 | PASS（确认隐患） |

### Section 3: 乱序索引（5 个测试用例）

| 测试 | 测试内容 | 预期行为 | 实际结果 |
|------|----------|----------|----------|
| `test_pct_change_on_reversed_data` | 反转数据上的 `pct_change()` | 符号与正向数据相反 | PASS |
| `test_momentum_on_shuffled_data` | 乱序数据上的 Momentum | 结果与排序后不同 | PASS |
| `test_ema_order_dependence` | 反转数据上的 EMA | EMA 值不同（递归依赖顺序） | PASS |
| `test_rolling_max_on_shuffled_data` | 反转数据上的 Rolling Max | 结果不同 | PASS |
| `test_batch_compute_all_technical_on_shuffled_data` | `compute_all_technical` 在乱序数据上 | **应该产生相同结果**（代码内部通过 groupby 处理，不依赖行序） | PASS |

---

## 发现的 Bug

### Bug 1: `df.index <= pd.Timestamp(end_date)` 在整数索引上抛出 TypeError

**严重程度：** 中等
**影响范围：** 100+ 行代码

该模式出现在以下文件中：

- `factors/northbound.py`（4 处）
- `factors/style_growth.py`（2 处）
- `factors/custom.py`（2 处）
- `factors/barra.py`（多处，如 `growth.index <= pd.Timestamp(end_date)`）
- `daily_job/data_loader.py`（1 处）
- `data/akshare_adapter.py`（6+ 处）

**触发条件：** 当 DataFrame 的索引是整数（如 RangeIndex）而非 DatetimeIndex 时，`index <= pd.Timestamp()` 比较在 pandas 2.x + numpy 2.x 下抛出 `TypeError: '<=' not supported between instances of 'numpy.ndarray' and 'Timestamp'`。

**建议修复：** 在比较前添加类型检查：

```python
if pd.api.types.is_datetime64_any_dtype(df.index):
    df = df[df.index <= pd.Timestamp(end_date)]
else:
    # 处理非日期索引的情况（跳过、转换、或抛出明确错误）
    logger.warning(f"Index is not DatetimeIndex, skipping date filter")
```

### Bug 2: Merge 笛卡尔积膨胀（潜在隐患）

**严重程度：** 低（设计层面问题，非代码 bug）
**影响范围：** 任何使用 merge 的代码路径

当 merge 的键存在重复值时，pandas 默认执行笛卡尔积连接。这在因子计算管道中可能导致静默的数据膨胀：

- 如果 `date` 列有重复值（如日内数据混入日频数据）
- merge 操作会将行数从 N 膨胀到 N*M

**建议：** 在 merge 前检查键的唯一性，或在 merge 后验证行数是否合理。

---

## 代码薄弱环节分析

### 薄弱点 1: 缺乏索引类型验证

整个代码库没有统一的入口点来验证 DataFrame 索引是否为 DatetimeIndex、是否唯一、是否排序。因子计算、指标计算、数据加载等各层都隐式假设了索引类型，但没有显式检查。

建议在数据管道入口（`daily_job/runner.py`）和因子计算入口（`factors/batch_compute.py`）添加索引验证。

### 薄弱点 2: 未排序数据的静默错误

虽然 `compute_all_technical` 在乱序数据上能正确工作（因为它使用 `groupby("symbol")` + `transform`），但并非所有因子函数都有这种保护。特别是直接操作索引或使用 `iloc` 的函数（如 `factors/analyst.py:39` 中的 `df.iloc[0]`）可能在乱序数据上返回错误结果。

### 薄弱点 3: 信号层无测试

`signals/breakthrough.py`、`signals/divergence.py`、`signals/patterns.py`、`signals/regime.py`、`signals/rsrs.py` 这 5 个模块共 14 个信号检测类完全没有测试覆盖。这些模块大量使用 `series.shift(-1)` 和 `index.get_loc`，对索引类型和顺序特别敏感。

---

## 测试运行结果

```
Results: 19/19 passed, 0 failed, 0 errors
```

所有 19 个测试通过。其中 `test_reindex_to_timestamp_raises_type_error` 确认了 Bug 1 的存在，其余测试验证了代码在异常索引条件下的行为。
