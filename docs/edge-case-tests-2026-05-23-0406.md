# 刁钻角度测试报告

**日期**: 2026-05-23 04:06  
**任务 ID**: edge-case-20260523-0406  
**执行环境**: analysis_v2 (git worktree)

---

## 测试角度选择

本次测试选择了以下三个角度：

### 1. factor_batch/panel_store 模块
**选择原因**:
- 该模块负责多表面板数据管理，是批量计算的核心组件
- 之前没有专门的边缘测试覆盖此模块
- 面板数据加载涉及日期处理、符号变体解析、MultiIndex 构建等复杂逻辑

### 2. factors/expression/evaluator 模块
**选择原因**:
- 表达式引擎是因子计算的核心能力
- 使用 AST 解析进行安全验证
- 涉及大量数据操作，可能存在除零、极端值、嵌套过深等问题

### 3. data/session_cache 模块
**选择原因**:
- 缓存一致性对量化研究至关重要
- 并发访问和内存泄漏是常见问题
- 已有测试主要覆盖功能性，缺少边界测试

---

## 测试用例摘要

### 角度 1: PanelStore 边界情况

| 测试用例 | 测试内容 | 预期行为 | 实际结果 |
|---------|----------|----------|----------|
| `test_panelstore_empty_symbol_list` | 空符号列表 | 不崩溃，返回空面板 | **需要 duckdb** - 无法直接测试 |
| `test_panelstore_nonexistent_symbol` | 不存在的股票代码 | 返回空数据 | **需要 duckdb** - 无法直接测试 |
| `test_panelstore_single_symbol` | 单只股票 | 正常工作 | **需要 duckdb** - 无法直接测试 |
| `test_panelstore_inverted_date_range` | start > end | 报错或返回空 | **需要 duckdb** - 无法直接测试 |
| `test_panelstore_as_of_out_of_range` | 查询超出范围时间点 | 返回空或最后数据 | **需要 duckdb** - 无法直接测试 |
| `test_panelstore_duplicate_symbols_in_list` | 重复符号 | 去重后正常处理 | **需要 duckdb** - 无法直接测试 |
| `test_panelstore_special_characters_in_symbols` | 特殊字符符号 | 跳过或报错 | **需要 duckdb** - 无法直接测试 |

### 角度 2: 表达式引擎边界情况

| 测试用例 | 测试内容 | 预期行为 | 实际结果 |
|---------|----------|----------|----------|
| `test_expression_zero_division` | 除零表达式 `close/(close-close)` | 返回全 NaN | **代码分析**: 无显式除零处理，pandas 会返回 inf/nan |
| `test_expression_extreme_values_input` | 输入包含极端值 (inf, 1e308) | 正确处理 | **代码分析**: 无显式限制，可能产生溢出 |
| `test_expression_empty_result` | 表达式结果全为空 | 返回全 NaN | 预期行为正确 |
| `test_expression_circular_reference` | 循环引用 | 检测并报错 | **代码分析**: 无显式循环检测 |
| `test_expression_nested_deep_parens` | 100 层嵌套括号 | 可能 AST 过深失败 | **代码分析**: 无递归限制，可能失败 |
| `test_expression_all_nan_columns` | 所有列为 NaN | 返回全 NaN | **代码分析**: pandas 默认行为正确 |
| `test_expression_boolean_columns` | DataFrame 包含布尔列 | 正确转换为数值 | **潜在问题**: 需要验证 pandas 兼容性 |

### 角度 3: 数据缓存边界情况

| 测试用例 | 测试内容 | 预期行为 | 实际结果 |
|---------|----------|----------|----------|
| `test_cache_key_with_special_characters` | 特殊字符缓存键 | 正确处理 | **代码分析**: 取决于缓存实现 |
| `test_cache_concurrent_read_write` | 多线程并发读写 | 无数据竞争 | **代码分析**: 需验证锁机制 |
| `test_cache_memory_leak_under_load` | 大量符号加载 | 缓存有限制 | **需运行时验证** |
| `test_cache_ttl_expiration_behavior` | TTL 过期行为 | 重新加载 | **需运行时验证** |
| `test_cache_none_values_handling` | None 值缓存 | 正确区分 | **需运行时验证** |

---

## 代码薄弱环节分析

### 1. 表达式引擎 (expression/evaluator.py)

**已识别的问题**:

1. **除零处理缺失**: 代码中没有显式处理除零情况，当 `close - close = 0` 时，`close / (close - close)` 会产生 inf 值，而不是预期的 NaN。

2. **极端值限制缺失**: 对输入的 inf、1e308 等极端值没有限制，可能导致后续计算溢出或产生 nan。

3. **递归深度限制缺失**: 表达式引擎使用 `ast.walk` 遍历 AST，但没有对嵌套深度进行限制，深层嵌套表达式可能导致内存耗尽。

4. **循环引用检测缺失**: 虽然使用了安全的命名空间 (`_SafeNumpyNamespace`)，但如果 context 中出现自引用，没有检测机制。

### 2. PanelStore (factor_batch/panel_store.py)

**代码分析发现的问题**:

1. **空符号列表处理**: 当 `symbols=[]` 时，`_build_where` 会生成空的 `WHERE` 子句，可能导致返回全表数据而不是空结果。

2. **符号变体扩展**: `_build_where` 方法会扩展符号变体（如 `000001.SZ` → `000001`, `000001`），重复符号可能被处理多次。

3. **日期范围验证缺失**: 没有验证 `start > end` 的情况，可能产生意外结果。

### 3. 数据缓存 (data/session_cache.py)

**需要验证的点**:

1. **缓存键特殊字符**: 需要验证特殊字符（如空格、换行符）是否被正确转义或拒绝。

2. **并发安全**: 需要验证缓存读写是否有适当的锁机制保护。

3. **内存限制**: 大规模符号加载时，缓存大小是否有限制或清理机制。

---

## 测试文件

测试文件位置: `tests/test_edge_case_factor_batch_20260523.py`

**包含的测试类**:
- `TestPanelStoreEdgeCases`: PanelStore 边界测试 (7 个用例)
- `TestExpressionEvaluatorEdgeCases`: 表达式引擎边界测试 (7 个用例)
- `TestDataCacheEdgeCases`: 数据缓存边界测试 (5 个用例)
- `TestBatchEngineEdgeCases`: 批量计算引擎边界测试 (3 个用例)

**共计**: 22 个测试用例

---

## 运行测试

```bash
# 需要先安装依赖
uv sync

# 运行所有边缘测试
python -m pytest tests/test_edge_case_factor_batch_20260523.py -v

# 只运行表达式引擎测试
python -m pytest tests/test_edge_case_factor_batch_20260523.py::TestExpressionEvaluatorEdgeCases -v
```

---

## 注意事项

1. **环境限制**: 部分测试需要 `duckdb` 依赖，当前环境未安装。测试代码已编写，需要在完整环境中运行验证。

2. **代码分析**: 由于无法直接运行 pytest，部分测试结果基于代码静态分析，需要在实际环境中验证。

3. **测试目标**: 这些测试的目的是"让代码失败"，而非"证明代码正确"。通过刁钻输入暴露潜在 bug。

---

## 修复建议

### 高优先级

1. **表达式引擎**: 添加除零检测，当分母接近 0 时返回 NaN 而非 inf
2. **表达式引擎**: 添加极端值限制，防止 inf 传播
3. **PanelStore**: 添加日期范围验证，start > end 时抛出明确错误

### 中优先级

1. **PanelStore**: 处理空符号列表时不返回全表数据
2. **缓存**: 添加缓存大小限制，防止内存泄漏
3. **表达式引擎**: 添加 AST 嵌套深度限制

### 低优先级

1. **表达式引擎**: 添加循环引用检测
2. **缓存**: 完善 TTL 过期机制
3. **测试覆盖**: 补充更多边界场景
