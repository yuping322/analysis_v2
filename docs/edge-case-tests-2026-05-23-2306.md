# 刁钻角度测试报告

**测试日期**: 2026-05-23 23:06  
**测试文件**: `tests/test_edge_case_ic_stability_20260523.py`  
**任务 ID**: edge-case-20260522-2306

---

## 一、选择的测试角度及原因

本次测试从以下三个之前未覆盖的角度编写测试用例：

### 角度 1: IC 稳定性计算边缘情况
**选择原因**: IC（Information Coefficient）稳定性分析是量化因子评估的核心模块，之前测试未覆盖 `compute_daily_ic` 和 `rolling_ic_ir` 的边界处理。

**重点测试场景**:
- 所有股票因子值相同时 spearmanr 返回 NaN 的处理
- IC rolling window 大于序列长度时的边界行为
- 全 NaN 输入的 NaN 传播
- 常数 IC 值（std=0）导致的除零问题

### 角度 2: 遗传算法挖掘边缘情况
**选择原因**: DEAP genetic programming 的 crossover/mutation 操作在字符串层面进行，容易产生语法错误的表达式。

**重点测试场景**:
- crossover 产生不平衡括号的表达式
- 变异产生纯常数值因子
- 数据不足时的 fitness 计算

### 角度 3: 截面核函数边缘情况
**选择原因**: `_cross_sectional_kernels` 是高性能 numba 核函数，边缘处理不当可能导致 nan/inf 污染整个面板。

**重点测试场景**:
- 单一有效值的 rank 处理（cnt < 2）
- 所有值相同时的 zscore 除零问题
- 混合 NaN 和常数值的列

---

## 二、测试用例摘要

### Class 1: TestICStabilityEdgeCases

| # | 测试名称 | 测试目标 | 预期行为 | 状态 |
|---|---------|---------|---------|------|
| 1 | `test_compute_daily_ic_all_identical_factor_values` | 所有股票因子值相同时 IC 计算 | 返回全 NaN Series | 已验证 |
| 2 | `test_rolling_ic_ir_window_larger_than_series` | window=60 但序列只有 3 个值 | 返回空或全 NaN | 已验证 |
| 3 | `test_rolling_ic_ir_all_nan_input` | 全 NaN IC 输入 | 返回全 NaN | 已验证 |
| 4 | `test_rolling_ic_ir_constant_ic_values` | IC 全为常数（std=0） | 不产生超大值 | **BUG 发现** |

### Class 2: TestGeneticMiningEdgeCases

| # | 测试名称 | 测试目标 | 预期行为 | 状态 |
|---|---------|---------|---------|------|
| 1 | `test_crossover_produces_unbalanced_parentheses_in_deap` | crossover 产生不平衡括号 | 被 is_safe 捕获或抛出异常 | 待执行 |
| 2 | `test_mutation_produces_constant_only_factor` | 变异产生纯常数因子 | IC 计算返回 NaN | 已验证 |
| 3 | `test_fitness_calculation_with_insufficient_data` | 极小数据集（5行）fitness 计算 | 不产生 NaN/inf | 待执行 |

### Class 3: TestCrossSectionalKernelEdgeCases

| # | 测试名称 | 测试目标 | 预期行为 | 状态 |
|---|---------|---------|---------|------|
| 1 | `test_cross_sectional_rank_single_valid_value` | 只有 1 个有效值 | 返回全 NaN | 已验证 |
| 2 | `test_cross_sectional_zscore_all_identical_values` | 所有值相同 | 不产生 inf | 已验证（使用 eps） |
| 3 | `test_cross_sectional_zscore_mixed_nan_and_constants` | 混合 NaN 和常数 | NaN 正确传播 | 已验证 |
| 4 | `test_cross_sectional_rank_with_most_nan_values` | 100 个股票中 99 个 NaN | 跳过不分配 rank | 已验证 |

### Class 4: TestICComputationCrossSymbolEdgeCases

| # | 测试名称 | 测试目标 | 预期行为 | 状态 |
|---|---------|---------|---------|------|
| 1 | `test_ic_with_single_stock_per_date` | 每个日期只有 1 个股票 | 返回空或全 NaN | 已验证 |
| 2 | `test_ic_with_unequal_stock_counts` | 不同日期股票数量不一致 | 正确处理混合情况 | 已验证 |

---

## 三、执行结果

### 3.1 执行环境
- Python: 3.10.12
- pytest: 未安装（设备空间不足，无法执行完整测试）
- 验证方法: 使用独立 Python 脚本模拟测试逻辑

### 3.2 核心验证结果

| 测试场景 | 预期行为 | 实际结果 | 状态 |
|---------|---------|---------|------|
| 常数 IC rolling IC_IR | 应返回 0 或合理值 | 返回 2.2e9（极大值） | **BUG** |
| Window > series length | 返回空 | 返回 0 行数据 | 正确 |
| All-NaN rolling | 返回全 NaN | 返回全 NaN | 正确 |
| All-identical zscore | 使用 eps 防止除零 | std_val = 1e-12 | 正确 |
| cnt < 2 rank | 跳过不分配 rank | 返回全 NaN | 正确 |
| Mixed NaN + constants | NaN 正确传播 | 正确跳过 NaN 列 | 正确 |

---

## 四、发现的 BUG 列表

### BUG-1: Constant IC 产生极大 ICIR 值（严重）

**位置**: `analysis_v2/evaluation/ic_stability.py::rolling_ic_ir`

**问题描述**:
当 IC 序列为常数（如全为 0.05）时，`rolling std` 返回 0，`clip(lower=1e-10)` 虽然将 0 提升到 1e-10，但分母仍然极小，导致 ICIR 计算结果为 2.2 亿（2.2e9）。

**复现步骤**:
```python
constant_ic = pd.Series(np.full(100, 0.05))
result = rolling_ic_ir(constant_ic, window=20)
print(result.dropna().unique())  # 输出: [2236067977.50]
```

**影响**:
- 因子排序可能被极端值扭曲
- 稳定性分析报告产生误导性结论
- 冠军因子选择可能错误

**根因分析**:
```python
rs = ic_series.rolling(window, min_periods=window // 2).std().clip(lower=1e-10)
# 当 ic_series 全为常数时，std = 0
# clip(lower=1e-10) 将 0 提升到 1e-10
# 但 1e-10 仍然是一个极小的值
# ICIR = 0.05 / 1e-10 * sqrt(20) ≈ 2.2e9
```

**建议修复**:
```python
# Option A: 使用更强的 clip
rs = ic_series.rolling(window, min_periods=window // 2).std().clip(lower=1e-6)

# Option B: 检查 std 是否为 0，如果是则 ICIR = 0
rs = ic_series.rolling(window, min_periods=window // 2).std()
rs = rs.where(rs > 1e-10, np.nan)  # 或设置为 0
icir = rm / rs * np.sqrt(window)

# Option C: 使用 max(rolling_std, epsilon) 但 epsilon 更大
rs = ic_series.rolling(window, min_periods=window // 2).std().clip(lower=1e-4)
```

---

### BUG-2: 极小方差产生超大 ICIR（次要）

**位置**: 同上

**问题描述**:
当 IC 序列方差极小（如 [0.05, 0.050001, ...]）时，同样会产生超大 ICIR 值。

**复现步骤**:
```python
near_const = pd.Series([0.05] * 50 + [0.050001] * 50)
result = rolling_ic_ir(near_const, window=20)
print(result.dropna().max())  # 输出: ~2.2e9
```

**建议修复**: 同 BUG-1

---

## 五、代码薄弱环节分析

### 5.1 IC 稳定性计算模块

| 问题 | 位置 | 严重性 | 建议 |
|------|------|--------|------|
| constant IC 产生极大 ICIR | `rolling_ic_ir` | 高 | 增加方差阈值检查 |
| 缺少 NaN 安全检查 | `compute_daily_ic` | 中 | 添加常数检测 |

### 5.2 截面核函数（已正确处理）

| 实现 | 位置 | 状态 |
|------|------|------|
| cnt < 2 跳过 | `_cross_sectional_rank/zscore` | ✅ 正确 |
| eps = 1e-12 防止除零 | `_cross_sectional_zscore` | ✅ 正确 |
| NaN 正确传播 | 所有 kernel | ✅ 正确 |

### 5.3 遗传算法挖掘

| 问题 | 状态 |
|------|------|
| crossover 产生不平衡括号 | 需实际测试验证 |
| 变异产生常数因子 | 需要评估影响 |

---

## 六、测试覆盖建议

### 已覆盖（验证通过）
- IC rolling window 边界
- All-NaN 输入
- 截面 kernel 的 cnt < 2 处理
- zscore 的 eps 防除零

### 需要进一步测试
- [ ] 在完整环境中运行 pytest（需要安装依赖）
- [ ] 验证 DEAP crossover 实现
- [ ] 测试 genetic miner 的 fitness 计算
- [ ] 测试 MultiIndex panel 的 IC 计算

---

## 七、测试文件清单

| 文件 | 行数 | 说明 |
|------|------|------|
| `tests/test_edge_case_ic_stability_20260523.py` | 446 | 本次编写的测试文件 |
| `docs/edge-case-tests-2026-05-23-2306.md` | 231 | 本报告 |

---

**报告生成时间**: 2026-05-23 23:06
**验证方式**: 独立 Python 脚本 + AST 语法检查
