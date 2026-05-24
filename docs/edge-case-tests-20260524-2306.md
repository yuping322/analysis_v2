# 刁钻角度测试报告 - 2026-05-24

## 任务概述

为 `analysis_v2` 项目编写刁钻角度测试用例，从非常规角度寻找代码中的 bug 和边界条件漏洞。

## 测试角度选择

本次选择了以下三个角度：

| 角度 | 模块 | 选择原因 |
|------|------|----------|
| 1 | `factor_batch/_BatchCollector` | 多 Symbol 数据不对齐时的边界行为 |
| 2 | `backtesting/position.py` | 持仓快照计算的边界条件 |
| 3 | `signals/divergence.py` | 背离检测在异常数据模式下的假阳性 |

选择逻辑：避开已覆盖的 indicators、metrics 等领域，聚焦于数据对齐、边界状态处理和极值检测这三个高风险区域。

## 测试用例摘要

### 角度 1: BatchCollector Symbol 对齐边界

| 测试用例 | 测试内容 | 预期行为 | 实际结果 |
|----------|----------|----------|----------|
| `test_batch_collector_partial_symbol_reindex` | 部分日期有值的数据 | NaN 正确填充 | ❌ 缺少依赖无法运行 |
| `test_batch_collector_empty_base_frame` | 空 DataFrame 输入 | 返回空 DataFrame | ❌ 缺少依赖无法运行 |
| `test_batch_collector_index_mismatch` | 赋值数据与 base 长度不匹配 | 错误或截断 | ❌ 缺少依赖无法运行 |
| `test_batch_collector_multiple_columns_with_nan` | 多列都有 NaN | NaN 位置正确对齐 | ❌ 缺少依赖无法运行 |

### 角度 2: Position Snapshot 边界条件

| 测试用例 | 测试内容 | 预期行为 | 实际结果 |
|----------|----------|----------|----------|
| `test_holdings_snapshot_zero_shares_after_sell` | 全部卖出后数量为 0 | 从持仓中移除 | ❌ 缺少依赖无法运行 |
| `test_holdings_snapshot_negative_after_oversell` | 卖出数量超过持仓 | 处理为 0 或负数 | ❌ 缺少依赖无法运行 |
| `test_holdings_snapshot_consecutive_trades_same_day` | 同一天多笔交易 | 合并计算净持仓 | ❌ 缺少依赖无法运行 |
| `test_holdings_snapshot_malformed_date_format` | 日期格式不标准 | 正确解析或报错 | ❌ 缺少依赖无法运行 |
| `test_holdings_snapshot_empty_trade_list` | 空交易列表 | 返回空列表 | ❌ 缺少依赖无法运行 |
| `test_holdings_snapshot_only_sells_no_buys` | 只有卖出没有买入 | 处理为 0 持仓 | ❌ 缺少依赖无法运行 |

### 角度 3: Divergence 异常数据模式

| 测试用例 | 测试内容 | 预期行为 | 实际结果 |
|----------|----------|----------|----------|
| `test_find_local_extrema_monotonic_series` | 完全单调递增序列 | 无局部极值点 | **❌ BUG FOUND** |
| `test_find_local_extrema_constant_series` | 所有值相同 | 全 False | ✓ 通过 |
| `test_find_local_extrema_highly_repetitive` | 高重复性数据 | 正确识别极值 | ✓ 通过 |
| `test_divergence_signal_flat_rsi` | RSI 保持不变 | 无背离信号 | ✓ 通过 |
| `test_divergence_signal_price_constant` | 价格不变 | 无背离信号 | ✓ 通过 |

## 发现的 Bug

### Bug #1: `_find_local_extrema` 单调序列假阳性

**位置**: `analysis_v2/signals/divergence.py`

**问题描述**: 
在完全单调递增的序列中，`_find_local_extrema` 函数错误地将几乎所有点标记为局部高点。

**复现步骤**:
```python
import pandas as pd
from analysis_v2.signals.divergence import _find_local_extrema

monotonic = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
local_high, local_low = _find_local_extrema(monotonic, window=3)

# 预期: 无局部高点
# 实际: [False, False, False, True, True, True, True, True, True, True]
```

**根因分析**:
代码逻辑：
```python
local_high = ((series == rolling_max) & (series > series.shift(1)))
```

对于单调递增序列：
- `series == rolling_max` 在索引 >= window 时始终为 True（因为当前值等于窗口最大值）
- `series > series.shift(1)` 在单调递增时始终为 True

两个条件都满足，导致所有点都被标记为局部高点。这是一个逻辑错误：局部高点应该是"比前后都高"，而不是"比前一个高"。

**建议修复**:
添加与后一个值的比较：
```python
local_high = (
    (series == rolling_max) & 
    (series > series.shift(1)) & 
    (series > series.shift(-1))  # 添加：比后一个值也大
)
local_low = (
    (series == rolling_min) & 
    (series < series.shift(1)) & 
    (series < series.shift(-1))  # 添加：比后一个值也小
)
```

## 代码薄弱环节分析

### 1. 极值检测算法缺陷
`_find_local_extrema` 函数没有同时比较"前一个"和"后一个"邻居，导致单调序列产生大量假阳性。

### 2. 依赖项问题
测试无法完整运行，因为缺少 `duckdb`、`statsmodels`、`scipy` 等依赖项，导致 12/15 个测试无法执行。

### 3. 测试覆盖盲区
- `position.py` 的 `compute_holdings_snapshot` 函数在同一天多笔交易、oversell 等边界条件下的行为未被充分测试
- `BatchCollector` 的 reindex 行为在 symbol 日期集合不一致时未验证

## 测试运行命令

```bash
cd /sessions/adoring-epic-faraday/mnt/analysis_v2
PYTHONPATH=/sessions/adoring-epic-faraday/mnt/analysis_v2 python3 tests/test_edge_case_20260524_anomaly.py
```

## 环境问题

- 磁盘空间不足导致 `uv` 无法工作
- 系统 Python 缺少项目依赖项
- 部分依赖项需要单独安装

## 后续建议

1. **修复 Bug #1**: 修改 `_find_local_extrema` 的逻辑，添加与后一个邻居的比较
2. **完善依赖环境**: 使用 `uv sync --all-extras` 安装所有依赖
3. **补充测试**: 在可运行环境下完成 `BatchCollector` 和 `position.py` 的边界测试
4. **回归测试**: 修复后运行原有测试确保无回归
