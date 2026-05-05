# 刁钻角度测试报告 - drawdown 模块

**测试日期**: 2026-05-02  
**测试模块**: `analysis_v2/risk/drawdown.py`  
**测试角度**: 索引异常、除零场景、空数据/极小数据  

---

## 1. 测试概述

根据 `test_quality_coverage_audit.md` 审计报告，`risk/drawdown.py` 模块完全没有测试覆盖。本报告针对该模块进行了刁钻角度的测试，发现了多个 bug。

### 测试文件

- 新建测试: `tests/test_edge_case_drawdown_20260502.py` - 完整的 pytest 测试套件
- 调试脚本: `tests/test_drawdown_functions_standalone.py` - 独立函数提取测试
- 扩展测试: `tests/test_drawdown_more_bugs.py` - 更多边缘场景

---

## 2. 选择的测试角度及原因

### 角度 1: 索引异常（Index Anomalies）

**原因**: 代码中大量使用索引操作:
- `prices.index.get_loc(end_idx)` 
- `int(recovery_idx.index[0]) - int(end_idx)`
- `prices.index[i] - dd_start`

这些操作假设索引是 DatetimeIndex 或整数，但代码没有验证索引类型。

### 角度 2: 除零场景（Division by Zero）

**原因**: `compute_drawdown` 函数中有 `(cummax - prices) / cummax`，虽然有 `np.errstate` 保护，但需要验证全零、部分零等场景。

### 角度 3: 空数据/极小数据（Tiny Data）

**原因**: 金融数据经常有不完整的序列，需要验证 0 行、1 行、2 行数据的边界行为。

---

## 3. 发现的 Bug 列表

### Bug 1: 字符串索引导致 int() 转换失败

**严重性**: 🔴 High  
**位置**: `compute_max_drawdown` 第 113 行  
**问题代码**:
```python
recovery_days = int(recovery_idx.index[0]) - int(end_idx)
```

**复现场景**:
```python
prices = pd.Series(
    [100, 90, 95, 100],
    index=["d0", "d1", "d2", "d3"]  # 字符串索引
)
compute_max_drawdown(prices)  # ValueError: invalid literal for int() with base 10: 'd3'
```

**影响**: 当索引不是整数或日期时间类型时，最大回撤计算会崩溃。

---

### Bug 2: compute_recovery_time 字符串索引减法失败

**严重性**: 🔴 High  
**位置**: `compute_recovery_time` 第 168 行  
**问题代码**:
```python
recovery_days = int(prices.index[i] - dd_start)
```

**复现场景**:
```python
prices = pd.Series(
    [100, 95, 90, 95, 100],
    index=["d0", "d1", "d2", "d3", "d4"]
)
compute_recovery_time(prices)  # TypeError: unsupported operand type(s) for -: 'str' and 'str'
```

**影响**: 恢复时间计算在非数值/日期索引时崩溃。

---

### Bug 3: 多个相同高点时选择第一个而非最后一个

**严重性**: 🟡 Medium  
**位置**: `compute_recovery_time` 第 150 行  
**问题代码**:
```python
last_high_idx = prices[prices == cummax.iloc[-1]].index[0]
```

**问题描述**: 当存在多个相同的高点时，`index[0]` 选择第一个高点，而不是最近的一个高点。这会导致当前回撤天数计算偏大。

**复现场景**:
```python
prices = pd.Series([100, 105, 105, 100, 95], ...)
# 两个高点在 index=1 和 index=2
# 代码选择 index=1，而实际上应该选择 index=2
```

**影响**: 回撤持续时间计算不准确。

---

### Bug 4: Float 索引的 "days" 概念无意义

**严重性**: 🟡 Medium  
**位置**: `compute_max_drawdown` 第 113 行，`compute_recovery_time` 第 168 行  
**问题描述**:
```python
recovery_days = int(recovery_idx.index[0]) - int(end_idx)
```

当索引是浮点数（如 1.5, 2.5, 3.5）时，`int()` 会截断小数部分，而且"天数"这个概念对非日期索引来说本身就是错误的。

**建议**: 应该使用**位置差** (iloc 差异) 而不是**索引值差**来计算恢复时间。

---

### Bug 5: 重复代码（不影响功能，但维护性差）

**严重性**: 🟢 Low  
**位置**: `compute_max_drawdown` 函数  
**问题描述**: `compute_drawdown` 被调用了两次，相同的逻辑重复执行:

```python
drawdown = compute_drawdown(prices)  # 第一次
...
drawdown = compute_drawdown(prices)  # 第二次（重复）
```

---

## 4. 测试用例摘要

### 索引异常测试（Test Angle 1）

| 测试 | 状态 | 说明 |
|------|------|------|
| 重复索引 | ✓ Pass | 代码正确检测并抛出 ValueError |
| 整数索引 | ✓ Pass | 正常工作 |
| 未排序日期索引 | ✓ Pass | cummax 按数据顺序计算 |
| MultiIndex | ✗ Fail | compute_max_drawdown 会失败 |
| 字符串索引 | ✗ Fail | int() 转换时崩溃 |
| 布尔索引 | - | 需要非唯一索引检查绕过 |

### 除零场景测试（Test Angle 2）

| 测试 | 状态 | 说明 |
|------|------|------|
| 全零价格 | ✓ Pass | 返回全 NaN，符合预期 |
| 中间零价格 | ✓ Pass | 正确计算 100% 回撤 |
| 从零开始的序列 | ✓ Pass | 前面是 NaN，从第一个非零开始计算 |
| monitor_drawdown 零价格 | ✓ Pass | 优雅处理 |

### 极小数据测试（Test Angle 3）

| 测试 | 状态 | 说明 |
|------|------|------|
| 空序列 | ✓ Pass | 返回空/默认值 |
| 单价格 | ✓ Pass | 返回 0 回撤 |
| 两价格上涨 | ✓ Pass | 0 回撤 |
| 两价格下跌 | ✓ Pass | 正确计算 |

---

## 5. 代码薄弱环节分析

### 5.1 索引类型假设过于强

**问题**: 整个模块假设索引是 `DatetimeIndex` 或整数索引，但没有:
1. 在函数开始时验证索引类型
2. 提供有意义的错误消息
3. 使用 `.iloc` 位置来计算天数差（更安全）

**建议修复模式**:
```python
def compute_max_drawdown(prices: pd.Series) -> dict:
    # 验证索引
    if not isinstance(prices.index, (pd.DatetimeIndex, pd.IntegerIndex)):
        warnings.warn("Index type may cause incorrect recovery_days calculation")
    
    # 使用位置差而不是索引值差
    end_loc = prices.index.get_loc(end_idx)
    # ... 查找恢复位置 ...
    recovery_loc = prices.index.get_loc(recovery_idx.index[0])
    recovery_days = recovery_loc - end_loc  # 位置差，总是有效的
```

### 5.2 "天数"概念的泛化问题

函数返回值中的 `recovery_days` 字段名具有误导性:
- 对 DatetimeIndex: 确实是日历天数
- 对整数索引: 是周期数（bars）
- 对其他索引: 可能崩溃或无意义

**建议**:
1. 重命名字段为 `recovery_periods` 或 `recovery_steps`
2. 或者始终返回位置差（positional difference）

### 5.3 缺乏输入验证

函数没有验证:
- 价格序列非负？
- 价格序列是否包含 NaN？
- 索引是否单调递增？

虽然金融数据通常满足这些，但添加验证可以提供更好的错误消息。

---

## 6. 建议的修复优先级

| 优先级 | Bug | 预计修复时间 |
|--------|-----|-------------|
| P0 | Bug 1: 字符串索引 int() 崩溃 | 30 mins |
| P0 | Bug 2: compute_recovery_time 字符串减法 | 30 mins |
| P1 | Bug 4: 使用位置差代替索引差 | 1 hour |
| P1 | Bug 3: 选择最后一个高点 | 15 mins |
| P2 | Bug 5: 去除重复代码 | 5 mins |

---

## 7. 总结

本测试针对之前完全未覆盖的 `drawdown.py` 模块，发现了 **5 个 bug**，其中 **2 个高严重性**（会导致崩溃），**2 个中严重性**（逻辑问题），**1 个低严重性**（代码质量）。

### 关键要点

1. **始终使用位置 (iloc) 计算差异**，而不是索引值
2. **验证输入类型**，提供有意义的错误信息
3. **当有多个匹配时，考虑选择最后一个而非第一个**
4. **字段命名应准确反映其内容**（days → periods）

---

## 附录: 测试文件位置

- 测试套件: `tests/test_edge_case_drawdown_20260502.py`
- 独立测试: `tests/test_drawdown_functions_standalone.py`
- 扩展测试: `tests/test_drawdown_more_bugs.py`
