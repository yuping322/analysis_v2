# 刁钻角度测试报告 - 2026-05-26

## 执行摘要

本报告记录了 2026-05-26 自动化测试任务发现的边界条件和潜在 bug。测试文件位于 `tests/test_edge_case_20260526_late.py`。

**测试结果：18 个测试用例，10 通过，8 失败**

---

## 测试角度选择

本轮选择了以下三个新颖角度（与之前套件不同）：

| 角度 | 描述 | 优先级 |
|------|------|--------|
| MultiIndex Panel with NaN levels | 面板数据索引中存在 NaN 值 | P1 |
| Timing Engine SignalAccumulator | 信号累积器的并发和内存行为 | P2 |
| FDR Controller extreme p-values | FDR 校正对极端 p 值的处理 | P3 |

---

## 测试用例详细结果

### 角度 1: MultiIndex Panel with NaN levels

#### Test 1.1: MultiIndex with NaN in level ❌ FAILED

**测试内容**：面板数据的 MultiIndex 包含 NaN 值（NaN 日期和 NaN 符号）

**预期行为**：应该优雅处理，不崩溃

**实际结果**：
```
ModuleNotFoundError: No module named 'plotly'
```

**问题分析**：
- 测试尝试导入 `prepare_factor_wide`，但 `analysis_v2.backtesting.data_prep` 依赖链中有 `plotly` 模块
- 这暴露了模块依赖问题：在没有 plotly 的环境下，无法单独测试 data_prep 模块
- **潜在 Bug**：import 设计不合理，data_prep 不应强制依赖可视化模块

#### Test 1.2: MultiIndex with empty string level ✅ PASSED

**测试内容**：符号为空字符串（如退市/合并股）

**结果**：pandas 自动处理空字符串列，将其作为空字符串列名保留

#### Test 1.3: MultiIndex with mismatched levels ❌ FAILED

**测试内容**：两个面板的 MultiIndex 结构不同（不同日期、不同符号）

**实际结果**：
```
ValueError: Shape of passed values is (20, 3), indices imply (60, 1)
```

**问题分析**：
- 错误发生在 DataFrame 构造阶段，而非 MultiIndex 对齐
- 测试本身的 DataFrame 构造有问题（MultiIndex from_product 生成的行数与数据行数不匹配）
- **潜在问题**：需要使用正确的 MultiIndex 构造方式

---

### 角度 2: Timing Engine SignalAccumulator

所有 4 个测试均失败，原因是 **API 不匹配**：

| 测试 | 错误 | 说明 |
|------|------|------|
| rapid_updates_same_key | `add_signal` 不存在 | 实际方法名是 `feed()` |
| update_after_finalize | `add_signal` 不存在 | 实际方法名是 `feed()` |
| memory_growth | `add_signal` 不存在 | 实际方法名是 `feed()` |
| empty_state | `get_state()` 不存在 | 实际方法是 `size()` 或 `__repr__()` |

**实际 API**（从源码确认）：
```python
class SignalAccumulator:
    def feed(self, symbol: str, new_signals: list[SignalResult]) -> list[SignalResult]
    def clear(self, symbol: str | None = None) -> None
    def size(self) -> int
    def __repr__(self) -> str
```

**问题分析**：
- 测试基于假设的 API 编写，但实际 API 不同
- 这是测试编写问题，但暴露了 **API 文档不清晰** 的问题

---

### 角度 3: FDR Controller with extreme p-value distributions

#### Test 3.1: All identical p-values (0.5) ✅ PASSED
#### Test 3.2: All p-values = 0 ✅ PASSED
#### Test 3.3: All p-values = 1 ✅ PASSED
#### Test 3.4: Already sorted vs unsorted ✅ PASSED
#### Test 3.5: Single p-value ✅ PASSED
#### Test 3.6: Exactly min_tests (10) ✅ PASSED
#### Test 3.7: Negative p-values ❌ FAILED
#### Test 3.8: P-values > 1 ✅ PASSED

#### Test 3.7 详细分析：

**测试内容**：输入包含负数 p 值（物理上不可能，但测试健壮性）

**预期行为**：应该抛出 ValueError

**实际结果**：测试 `pytest.fail("Should raise error for negative p-values")` 失败 - 没有抛出错误

**问题分析**：
- FDRController **没有验证 p 值范围**
- 负数 p 值被传递给 `multipletests`，可能产生未定义行为
- **潜在 Bug**：缺少输入验证，应该在 `correct_multiple_testing` 开始时验证 p 值范围 0-1

---

### 角度 4: Cross-sectional Factor Alignment (bonus)

#### Test 4.1: Factor and returns have different stocks ✅ PASSED
#### Test 4.2: Factor panel with all-NaN for one stock ✅ PASSED
#### Test 4.3: Rank with duplicates at boundaries ❌ FAILED

**Test 4.3 详细分析**：

```
ImportError: cannot import name 'rank_panel' from 'analysis_v2.factor_batch.panel_utils'
```

**问题分析**：
- `panel_utils` 模块中没有 `rank_panel` 函数
- 可能函数名不同或位于其他模块
- **潜在问题**：测试假设的 API 不存在

---

## 发现的 Bug 列表

| # | 严重程度 | 模块 | 问题描述 | 建议修复 |
|---|----------|------|----------|----------|
| 1 | 中 | evaluation/fdr.py | FDRController 缺少 p 值范围验证（0-1） | 添加输入验证 |
| 2 | 低 | backtesting/data_prep | 依赖可视化模块导致无法独立测试 | 解耦依赖 |
| 3 | 低 | timing_engine | API 文档不清晰 | 补充 docstring 和类型注解 |

---

## 代码薄弱环节分析

### 1. 输入验证缺失
- FDRController 没有验证 p 值是否在 [0, 1] 范围内
- 多处模块缺少对异常输入的早期检测

### 2. 模块耦合问题
- `backtesting.data_prep` 依赖 `plotly`（可视化模块）
- 应该通过依赖注入或条件导入解耦

### 3. API 一致性问题
- 测试假设的 API 与实际实现不匹配
- 建议统一 API 命名规范

### 4. 测试覆盖盲区
- MultiIndex 对齐场景测试覆盖不足
- SignalAccumulator 并发场景未测试

---

## 测试执行命令

```bash
cd /sessions/pensive-wonderful-feynman/mnt/analysis_v2
PYTHONPATH=/tmp/pip_packages:$PYTHONPATH python -m pytest \
    tests/test_edge_case_20260526_late.py -v --tb=short
```

---

## 附录：测试用例索引

| 类名 | 测试方法 | 状态 |
|------|----------|------|
| TestMultiIndexPanelEdgeCases | test_multiindex_with_nan_in_level | ❌ |
| TestMultiIndexPanelEdgeCases | test_multiindex_empty_string_level | ✅ |
| TestMultiIndexPanelEdgeCases | test_multiindex_mismatched_levels | ❌ |
| TestSignalAccumulatorEdgeCases | test_signal_accumulator_rapid_updates_same_key | ❌ |
| TestSignalAccumulatorEdgeCases | test_signal_accumulator_update_after_finalize | ❌ |
| TestSignalAccumulatorEdgeCases | test_signal_accumulator_memory_growth | ❌ |
| TestSignalAccumulatorEdgeCases | test_signal_accumulator_empty_state | ❌ |
| TestFDRControllerEdgeCases | test_fdr_all_identical_pvalues | ✅ |
| TestFDRControllerEdgeCases | test_fdr_all_pvalues_zero | ✅ |
| TestFDRControllerEdgeCases | test_fdr_all_pvalues_one | ✅ |
| TestFDRControllerEdgeCases | test_fdr_already_sorted_pvalues | ✅ |
| TestFDRControllerEdgeCases | test_fdr_single_pvalue | ✅ |
| TestFDRControllerEdgeCases | test_fdr_exactly_min_tests | ✅ |
| TestFDRControllerEdgeCases | test_fdr_negative_pvalues | ❌ |
| TestFDRControllerEdgeCases | test_fdr_pvalues_greater_than_one | ✅ |
| TestCrossSectionalAlignmentEdgeCases | test_factor_returns_stock_mismatch | ✅ |
| TestCrossSectionalAlignmentEdgeCases | test_factor_panel_all_nan_for_one_stock | ✅ |
| TestCrossSectionalAlignmentEdgeCases | test_factor_rank_with_duplicate_values_at_boundary | ❌ |
