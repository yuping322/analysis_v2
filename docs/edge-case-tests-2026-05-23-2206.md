# 刁钻角度测试用例报告 (2026-05-23)

## 任务概述

执行日期: 2026-05-23  
测试目标: 从非常规角度编写测试用例，寻找代码中的 bug 和边界条件漏洞  
测试文件: `tests/test_edge_case_20260523.py`

---

## 测试角度选择

本次测试从以下角度池中选择了 **4 个刁钻角度**：

| 角度 | 选择原因 |
|------|----------|
| **空数据/极小数据** | 0行、1行、2行数据是量化系统常见边界情况，容易触发未处理的 edge case |
| **数值溢出场景** | 连续涨跌停会产生极端数值，测试数值稳定性 |
| **数据类型污染** | 传入字符串而非数字列、混入布尔类型 |
| **索引异常** | 非日期索引、重复索引、乱序索引 |

---

## 测试用例摘要

### 角度 1：空数据/极小数据场景 (TestEmptyAndMinimalData)

| 测试用例 | 测试目标 | 预期行为 | 实际结果 |
|---------|----------|----------|----------|
| `test_empty_data_sma_should_return_empty_series` | 空 DataFrame 调用 SMA | 返回空 Series，索引类型保持 DatetimeIndex | **FAILED** - 返回 RangeIndex |
| `test_one_row_data_sma_window_larger_than_data` | 1行数据 + 窗口=5 | 应返回 NaN | **FAILED** - 返回原值 [100.5] |
| `test_two_row_data_stddev_calculations` | 2行数据计算 STD(2) | 第一个值应为 NaN | PASSED |
| `test_empty_data_volume_zeros_check` | 空数据的成交量处理 | 返回空 Series | PASSED |
| `test_one_row_data_division_by_volume` | 单行数据除以成交量 | 不应产生 inf | PASSED |

### 角度 2：数值溢出场景 (TestNumericalOverflow)

| 测试用例 | 测试目标 | 预期行为 | 实际结果 |
|---------|----------|----------|----------|
| `test_limit_up_volume_ratio_calculation` | 连续涨停后计算 (close-open)/volume | 不应产生 inf | PASSED |
| `test_zero_volume_division` | 成交量为 0 时的除法 | 应返回 NaN/0，不应有 inf | PASSED |
| `test_negative_close_price_edge_case` | 负价格处理 | 正常返回 | PASSED |

### 角度 3：数据类型污染 (TestDataTypePollution)

| 测试用例 | 测试目标 | 预期行为 | 实际结果 |
|---------|----------|----------|----------|
| `test_string_instead_of_numeric` | 字符串列参与计算 | 应正确处理或抛出错误 | PASSED |
| `test_mixed_boolean_in_calculations` | 布尔值混入计算 | 不应导致所有结果为 NaN | PASSED |

### 角度 4：索引异常场景 (TestIndexAnomalies)

| 测试用例 | 测试目标 | 预期行为 | 实际结果 |
|---------|----------|----------|----------|
| `test_non_datetime_index` | 整数索引（非日期） | 不应崩溃 | PASSED |
| `test_duplicate_index` | 重复的日期索引 | 保持重复索引 | PASSED |
| `test_misordered_index` | 乱序日期索引 | 保持顺序 | PASSED |

---

## 发现的 Bug 列表

### Bug-A: 空数据 SMA 返回 RangeIndex 而不是保持 DatetimeIndex

**位置**: `analysis_v2/factors/expression/evaluator.py` 的 `evaluate_expression` 函数

**问题描述**:
- 当输入 DataFrame 为空（0行）且索引为 DatetimeIndex 时
- SMA 计算后返回的结果索引被转换为 RangeIndex
- 这破坏了量化系统的日期索引假设

**复现步骤**:
```python
from analysis_v2.factors.expression.evaluator import evaluate_expression
import pandas as pd

empty_df = pd.DataFrame({
    "open": pd.Series(dtype=float),
    "high": pd.Series(dtype=float),
    "low": pd.Series(dtype=float),
    "close": pd.Series(dtype=float),
    "volume": pd.Series(dtype=float),
})
empty_df.index = pd.DatetimeIndex([], freq='D')

result = evaluate_expression("SMA(CLOSE, 5)", empty_df)
# 当前行为: result.index 是 RangeIndex
# 预期行为: result.index 应该是 DatetimeIndex
```

**影响**: 破坏索引类型一致性，可能导致下游计算错误

**建议修复**:
- 在 `evaluate_expression` 中对空结果进行索引重建
- 或在 SMA 函数中保持输入索引类型

---

### Bug-B: SMA 窗口大于数据行数时直接返回原值

**位置**: `analysis_v2/factors/expression/evaluator.py` 的 SMA 实现

**问题描述**:
- 当数据行数 < SMA 窗口大小时
- SMA 应该返回 NaN（无法计算完整的移动平均）
- 但实际返回了原始值（作为首个输出值）

**复现步骤**:
```python
from analysis_v2.factors.expression.evaluator import evaluate_expression
import pandas as pd

one_row_df = pd.DataFrame({
    "open": [100.0],
    "high": [101.0],
    "low": [99.0],
    "close": [100.5],
    "volume": [1000000],
}, index=pd.date_range("2024-01-01", periods=1, freq="D"))

result = evaluate_expression("SMA(CLOSE, 5)", one_row_df)
# 当前行为: result = [100.5]
# 预期行为: result = [NaN] (窗口5 > 数据量1)
```

**影响**: 
- 因子计算结果不准确
- 可能误导交易决策
- 影响 IC 等评估指标的准确性

**建议修复**:
- 检查数据长度是否满足窗口要求
- 不足时返回 NaN 而非原始值

---

## 代码薄弱环节分析

### 1. 空数据处理不一致

代码中缺少对空数据集的统一处理策略。不同因子函数对空数据的处理方式不同：
- 有些返回空 Series
- 有些返回全 NaN Series
- 有些返回 RangeIndex 而非保持原索引类型

### 2. 边界条件验证缺失

部分函数未检查输入数据的有效性：
- 窗口大小与数据长度的关系
- 除零场景的显式处理
- 极端数值（inf, -inf, NaN）的传播控制

### 3. 索引类型假设

代码假设输入数据总是 DatetimeIndex，但实际场景中存在多种索引类型。缺少显式的索引类型验证和转换逻辑。

---

## 测试执行命令

```bash
# 使用独立环境执行
cd /tmp && rm -rf test_env && /usr/bin/python3 -m venv test_env
/tmp/test_env/bin/pip install pytest numpy pandas scipy pyarrow duckdb python-dotenv loguru pydantic sqlalchemy -q
cd /tmp/test_env && PYTHONPATH=/sessions/gallant-happy-pascal/mnt/analysis_v2 /tmp/test_env/bin/python -m pytest test_edge_case_20260523_final.py -v
```

---

## 总结

| 指标 | 数量 |
|------|------|
| 总测试用例数 | 13 |
| 通过 | 11 |
| 失败 | 2 |
| 发现 Bug | 2 |

**结论**: 表达式引擎在处理空数据和边界条件时存在缺陷，需要修复 BUG-A 和 BUG-B 后才能确保因子计算的健壮性。

---

*报告生成时间: 2026-05-23*
