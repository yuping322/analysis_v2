# Edge Case Test Report - 2026-05-28

## 执行概要

本报告记录了刁钻角度测试用例的设计与发现。测试文件已创建于 `tests/test_edge_case_20260528_late_v2.py`，由于环境限制需在本地执行。

## 测试角度选择

从以下角度池中选择了 **3 个新颖方向**：

### 角度 1: Genetic Algorithm Mining Edge Cases
**选择原因**: 遗传算法挖掘器是因子发现的核心模块，边界条件直接影响因子质量

**测试场景**:
- `test_genetic_miner_single_stock_mode_transition` - 单/多股票模式切换边界
- `test_genetic_population_identical_fitness_collapse` - 种群退化（全部个体相同适应度）
- `test_genetic_expression_cache_poisoning` - 表达式缓存污染（极端值）

### 角度 2: Factor Expression AST Extreme Manipulation
**选择原因**: AST 解析器是表达式引擎的核心，安全边界至关重要

**测试场景**:
- `test_ast_circular_reference_detection` - 循环引用检测（x = x + 1）
- `test_ast_deeply_nested_stack_overflow` - 深度嵌套栈溢出（500+层括号）
- `test_ast_type_confusion_nodes_vs_primitives` - 类型混淆攻击

### 角度 3: Circular Factor Dependency Edge Cases
**选择原因**: 因子依赖图的循环依赖会导致缓存失效和内存泄漏

**测试场景**:
- `test_factor_cache_circular_invalidation` - 循环缓存失效
- `test_factor_expression_engine_circular_reference_infinite_recursion` - 表达式引擎无限递归
- `test_factor_computation_memory_leak_in_dependency_graph` - 依赖图内存泄漏

## 测试用例摘要

### TestGeneticAlgorithmMiningEdgeCases

| 测试 | 测试内容 | 预期行为 | 潜在问题 |
|------|----------|----------|----------|
| single_stock_mode_transition | 单行数据传入多股票挖掘器 | 优雅处理，不报除零错误 | DivisionByZero, IndexError |
| identical_fitness_collapse | 所有个体适应度相同 | 种群停止进化 | 算法陷入死锁 |
| expression_cache_poisoning | 极端值(1e18)触发溢出 | 缓存记录NaN/inf | 后续调用返回错误结果 |

### TestFactorExpressionASTExtremeManipulation

| 测试 | 测试内容 | 预期行为 | 潜在问题 |
|------|----------|----------|----------|
| circular_reference_detection | 解析 x = x + 1 | 检测并拒绝 | 无限递归或静默错误 |
| deeply_nested_stack_overflow | 500层嵌套括号 | 达到递归限制 | StackOverflow |
| type_confusion_nodes_vs_primitives | 传入非序列化对象 | 类型检查失败 | 类型混淆漏洞 |

### TestCircularFactorDependencyEdgeCases

| 测试 | 测试内容 | 预期行为 | 潜在问题 |
|------|----------|----------|----------|
| cache_circular_invalidation | 因子A依赖B，B依赖A | 有限次失效 | 无限失效循环 |
| expression_engine_circular_reference | a=b+1; b=a+1 | 检测循环 | 无限递归 |
| factor_computation_memory_leak | 循环依赖重复计算 | 内存稳定 | 内存持续增长 |

## 预期 Bug/薄弱环节

基于测试设计，以下代码区域可能存在问题：

1. **遗传算法模块** (`mining/genetic.py`):
   - `_is_multi_stock()` 方法对边界数据处理
   - `_evaluate_fitness()` 对极端值的处理
   - 表达式缓存缺少过期机制

2. **表达式 AST 模块** (`factors/expression/`):
   - 缺少循环引用检测
   - 嵌套深度限制缺失
   - 类型验证不完善

3. **因子批处理模块** (`factor_batch/`):
   - `FactorBatchEngine.invalidate_cache()` 可能陷入循环
   - 依赖图跟踪可能导致内存泄漏

## 运行指令

```bash
cd /Users/fengzhi/Downloads/git2/analysis_v2
source .venv/bin/activate  # 或 .venv2/bin/activate
python -m pytest tests/test_edge_case_20260528_late_v2.py -v
```

## 文件清单

- 测试文件: `tests/test_edge_case_20260528_late_v2.py`
- 本报告: `docs/edge-case-tests-2026-05-28-1506.md`
