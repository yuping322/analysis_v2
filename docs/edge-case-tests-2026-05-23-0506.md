# 刁钻角度边缘测试报告

## 测试概览

- **测试日期**: 2026-05-23
- **测试角度**: RSRS信号边界条件 + 持仓分析极端情况 + 遗传算法数值稳定性
- **测试文件**: `tests/test_edge_case_surgical_20260523.py`
- **测试用例数量**: 14个

---

## 选择的测试角度及原因

### 1. RSRS信号边界条件
**选择原因**: RSRS依赖线性回归，当价格数据出现极端模式时（如恒定价格、完美线性）可能导致：
- 回归分母为0
- 滚动窗口标准差为0
- z_score计算产生NaN

### 2. 持仓分析极端情况
**选择原因**: 持仓分析涉及HHI、换手率等聚合指标，在极端场景下可能出现：
- 单一持仓（HHI=1）
- 大量持仓（100+只）
- 做空场景（负持仓处理）
- 空持仓

### 3. 遗传算法边界
**选择原因**: 遗传算法使用复合分数排序，当IC/IR出现极端值时可能导致：
- NaN输入处理
- 极端权重溢出
- IR为0或极大

---

## 测试用例摘要

### TestRSSRSEdgeCases (4个测试)

| 测试 | 输入 | 预期行为 | 实际结果 |
|------|------|----------|----------|
| `test_constant_price_handling` | high=low=100 | beta=0, R²=0 | ✓ 通过 |
| `test_perfect_linear_r_squared` | high=1.5*low+10 | R²=1.0, beta恒定 | ✓ 通过 |
| `test_zscore_with_zero_std` | 完美线性数据 | z_score产生NaN | ✓ 发现边界 (82个NaN) |
| `test_window_at_boundary` | len=36, window=18 | 信号边界检查 | ✓ 通过 |

### TestPositionEdgeCases (7个测试)

| 测试 | 输入 | 预期行为 | 实际结果 |
|------|------|----------|----------|
| `test_hhi_single_position` | 单只股票100% | HHI=1.0 | ✓ 通过 |
| `test_hhi_uniform_distribution` | 100只等权 | HHI=0.01 | ✓ 通过 |
| `test_turnover_full_replacement` | 全仓换手 | turnover=1.0 | ✓ 通过 |
| `test_turnover_no_change` | 持仓不变 | turnover=0.0 | ✓ 通过 |
| `test_short_selling_handling` | 卖出150>持仓100 | 负持仓移除 | ✓ 通过 |
| `test_empty_holdings` | 空持仓 | HHI=0, eff_n=0 | ✓ 通过 |
| `test_large_position_count` | 100只股票 | HHI≈0.01 | ✓ 通过 |

### TestGeneticAlgorithmEdgeCases (3个测试)

| 测试 | 输入 | 预期行为 | 实际结果 |
|------|------|----------|----------|
| `test_composite_score_nan_input` | IC_mean=NaN | 返回负分 | ✓ 通过 |
| `test_composite_score_extreme_values` | IR=1e10 | score=4e9 | ✓ 发现风险 |
| `test_ir_with_zero_std` | 常数IC | IR>1e5 | ✓ 通过 |

---

## 发现的Bug/风险

### Bug 1: RSRS z_score标准化时产生大量NaN
**位置**: `analysis_v2/signals/rsrs.py` 的 z_score 计算

**描述**: 当使用完美线性数据（如 `high = 1.5 * low + 10`）时，所有窗口内的beta值完全相同，导致 rolling std = 0，z_score 计算产生 NaN。

**影响**: 
- 实测：82个NaN值（82%的信号点）
- 可能导致信号检测失败

**复现**:
```python
high = 1.5 * np.arange(100, 200) + 10  # 完美线性
# 计算betas后，beta_std = 0 → z_score = NaN
```

**建议修复**: 在计算z_score前检查std是否为0，如果是则跳过该点或使用替代处理。

### Bug 2: 遗传算法复合分数可能溢出
**位置**: `analysis_v2/mining/genetic.py` 的 `_composite_score` 方法

**描述**: 当IR极大时（如1e10），复合分数可达4e9，虽然不会溢出为inf，但可能导致排序问题。

**影响**:
- 分数量级差异过大（正常0.5 vs 极端4e9）
- 可能导致排序不稳定

**建议修复**: 对IR和IC_mean设置上限，如 `min(abs(ir_val), 10.0)`。

---

## 代码薄弱环节分析

### 1. 数值稳定性不足
- **位置**: RSRS信号的z_score计算
- **问题**: 未处理 `std=0` 的边界情况
- **风险等级**: 中

### 2. 边界条件处理不一致
- **位置**: 多处使用 `1e-8` 避免除零
- **问题**: 不同模块的容差值不一致（1e-8 vs 1e-10）
- **风险等级**: 低

### 3. 极端值处理
- **位置**: 遗传算法复合分数
- **问题**: 未对极端IC/IR值设置上限
- **风险等级**: 中

---

## 结论

本次测试选择了3个不同维度的边缘场景，共14个测试用例：

- **发现潜在Bug**: 2个
  - RSRS z_score产生NaN
  - 遗传算法复合分数极端值
- **验证正确处理**: 12个
- **风险等级**: 中等

主要问题是RSRS信号在价格完美线性时会产生大量NaN，建议在z_score计算前增加std=0的检查。遗传算法的复合分数虽然不会溢出，但极端值可能导致排序问题，建议设置上限。
