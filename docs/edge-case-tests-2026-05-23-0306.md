# 边缘测试用例报告 - 2026-05-23 03:06

## 执行摘要

本报告记录了对 `analysis_v2` 项目中关键模块进行的边缘测试，发现了 **2 个真实 Bug** 和 **1 个设计缺陷**。

---

## 测试角度选择

| # | 模块 | 文件 | 测试角度 |
|---|------|------|----------|
| 1 | backtesting | `position.py` | HHI 浓度计算边界情况 |
| 2 | signals | `divergence.py` | `_find_local_extrema` 异常数据处理 |
| 3 | factor_batch | `_panel_context.py` | 缓存并发访问（未实际测试，因依赖缺失） |

**选择原因**:
- `backtesting/position` 已有测试覆盖常规情况，缺少边界测试
- `divergence` 模块对索引异常的处理尚未被充分测试

---

## 测试用例摘要

### 测试角度 1: `backtesting/position.py` - HHI 浓度计算边界情况

| 测试用例 | 预期行为 | 实际结果 | 状态 |
|---------|----------|----------|------|
| 全 0 权重 | 返回 0 或 NaN | 返回 0.0 | **PASS** |
| 负权重 (空头) | 返回有效数值 | 返回 -1.0 | **PASS** |
| 权重和 != 1 (1.5) | 返回 <= 1.0 | 返回 1.5 | **✗ FAIL - BUG** |
| 100% 单仓位 | 返回 1.0 | 返回 1.0 | **PASS** |
| 极小权重 1e-10 | 返回有效数值 | 返回 2e-10 | **PASS** |
| 空持仓列表 | 返回空 Series | 返回长度为 1 的 Series | **✗ FAIL - BUG** |

### 测试角度 2: `signals/divergence.py` - `_find_local_extrema` 异常数据处理

| 测试用例 | 预期行为 | 实际结果 | 状态 |
|---------|----------|----------|------|
| 包含正无穷 `np.inf` | 返回有效布尔序列 | 返回全 False | **PASS** |
| 包含负无穷 `-np.inf` | 返回有效布尔序列 | 返回全 False | **PASS** |
| 数据全为 NaN | 返回全 False | 返回全 False | **PASS** |
| NaN 在序列边界 | 正确处理 | 正确处理 | **PASS** |
| window > 序列长度 | 返回全 False | 返回全 False | **PASS** |
| 序列全为相同值 | 返回全 False | 返回全 False | **PASS** |
| 极端小值 `1e-308` | 正确处理 | 正确处理 | **PASS** |
| 重复索引 | 正确处理 | 正确处理 | **PASS** |
| 非单调递增索引 | 正确处理 | 正确处理 | **PASS** |
| 整数索引 | 正确处理 | 正确处理 | **PASS** |

---

## 发现的 Bug 列表

### Bug 1: `compute_top_n_concentration` 在权重和超过 1.0 时返回错误结果

**文件**: `analysis_v2/backtesting/position.py`

**问题描述**:
当输入的持仓权重和不等于 1.0（如 1.5）时，`compute_top_n_concentration` 直接返回 `sum(h.weight for h in sorted_holdings[:n])`，导致结果可能超过 1.0。

**根本原因**:
函数没有验证或归一化权重。当权重和为 1.5 时，Top2 浓度返回 1.5，这是不合理的（最高只能是 1.0）。

**触发条件**:
- 任意权重和 != 1.0
- 常见于：计算错误、外部数据异常、未归一化的输入

**修复建议**:
```python
def compute_top_n_concentration(holdings_snapshots, n=5):
    dates = []
    conc = []
    for s in holdings_snapshots:
        sorted_holdings = sorted(s.holdings, key=lambda h: h.weight, reverse=True)
        # 归一化权重后再计算
        total_weight = sum(abs(h.weight) for h in s.holdings)
        if total_weight > 0:
            top_n_weight = sum(abs(h.weight) / total_weight for h in sorted_holdings[:n])
        else:
            top_n_weight = 0.0
        dates.append(s.date)
        conc.append(top_n_weight)
    return pd.Series(conc, index=pd.to_datetime(dates), name=f"top{n}_concentration")
```

---

### Bug 2: `compute_top_n_concentration` 对空持仓列表返回错误结果

**文件**: `analysis_v2/backtesting/position.py`

**问题描述**:
当 `holdings` 列表为空时，函数返回一个长度大于 0 的 Series（包含单个日期但没有 holdings 计数），而不是返回空 Series。

**根本原因**:
函数没有检查 `holdings` 是否为空，就执行了 `sorted(s.holdings, ...)` 和 `sum(...)`，当列表为空时，`sorted([])` 返回空列表，`sum([])` 返回 0，但仍会添加一个日期到结果中。

**触发条件**:
- `holdings_snapshots` 中的某个 snapshot 的 `holdings` 列表为空

**修复建议**:
```python
def compute_top_n_concentration(holdings_snapshots, n=5):
    dates = []
    conc = []
    for s in holdings_snapshots:
        if not s.holdings:  # 空持仓，跳过
            continue
        sorted_holdings = sorted(s.holdings, key=lambda h: h.weight, reverse=True)
        top_n_weight = sum(h.weight for h in sorted_holdings[:n])
        dates.append(s.date)
        conc.append(top_n_weight)
    if not dates:
        return pd.Series(dtype=float, name=f"top{n}_concentration")
    return pd.Series(conc, index=pd.to_datetime(dates), name=f"top{n}_concentration")
```

---

## 代码薄弱环节分析

### 1. 缺少输入验证

`compute_top_n_concentration` 函数没有验证输入数据的有效性：
- 没有检查权重和是否合理
- 没有检查 `holdings` 列表是否为空
- 没有检查 `n` 参数是否有效

### 2. 负权重处理不当

当权重为负数时（如空头持仓），函数仍然直接使用原始权重计算浓度，导致结果为负数。建议使用绝对值或对负权重进行特殊处理。

### 3. `_find_local_extrema` 边界条件处理良好

该函数对异常数据（无穷大、NaN）的处理是健壮的：
- `series.nunique() <= 1` 正确处理全相同值
- pandas rolling 操作自动忽略 NaN
- 对重复索引和非单调索引也能正确处理

---

## 测试覆盖度评估

| 模块 | 已有测试覆盖 | 边缘测试覆盖 | 建议补充 |
|------|--------------|--------------|----------|
| `backtesting/position.py` | 中 | 中 | 需要更多权重异常测试 |
| `signals/divergence.py` | 低 | 高 | 索引异常已覆盖 |
| `factor_batch/_panel_context.py` | 中 | 低 | 需要完整依赖环境 |

---

## 清理步骤

根据任务要求，不执行 git commit。测试文件和报告已保存到:

- 测试文件: `tests/test_edge_case_20260523_v3.py`
- 报告文件: `docs/edge-case-tests-2026-05-23-0306.md`

---

## 附录: 手动测试结果

### position.py 边界测试结果

```
测试 1: 全 0 权重
  结果: 0.0
  结果为 NaN 或 0: True
  ✓ PASS

测试 2: 负权重 (空头)
  结果: -1.0
  结果为有效数值: True
  ✓ PASS

测试 3: 权重和 != 1
  结果: 1.5
  结果 <= 1.0: False
  ✗ FAIL

测试 4: 100% 单仓位
  结果: 1.0
  结果约为 1.0: True
  ✓ PASS

测试 5: 极小权重 (1e-10)
  结果: 2e-10
  结果 >= 0: True
  ✓ PASS

测试 6: 空持仓列表
  结果为空: False
  ✗ FAIL
```

### divergence.py 边界测试结果

```
总计: 10/10 通过
  正无穷: ✓ PASS
  负无穷: ✓ PASS
  全 NaN: ✓ PASS
  NaN 边界: ✓ PASS
  window > 长度: ✓ PASS
  全相同: ✓ PASS
  极端小值: ✓ PASS
  重复索引: ✓ PASS
  非单调索引: ✓ PASS
  整数索引: ✓ PASS
```
