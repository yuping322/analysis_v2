# API 契约与类型安全审计报告 - 2026-05-05-1343

## 审计方向与范围

本次审计重点关注以下三个方向：
1. **返回类型一致性**：验证 FactorBase.compute() 的返回类型注解与实际行为
2. **错误类型一致性**：验证公开 API 抛出的异常类型和错误信息格式
3. **缓存接口契约**：验证 CacheManager/CacheStore 的接口一致性

## 发现的问题

### 1. 返回类型注解不匹配（P0）

**位置**：`analysis_v2/factors/base.py: FactorBase.compute()`

**问题描述**：
- 当前返回类型注解为 `-> pd.Series`
- 实际大量因子实现返回 `pd.DataFrame`（多列因子）
- 这导致类型检查工具（如 mypy）会误报错误

**修复建议**：
- 将返回类型注解改为 `-> Union[pd.Series, pd.DataFrame]`

**相关测试**：
- `tests/contract/test_return_type_consistency.py::TestFactorReturnTypeConsistency::test_compute_return_type_annotation_allows_dataframe`

### 2. 错误处理静默吞没（P1）

**位置**：`analysis_v2/factors/api/core.py: FactorAPI.get_factor_kanban_values()`

**问题描述**：
- 当前实现静默吞没所有因子计算异常
- 没有日志记录，难以调试问题
- 出错的因子列返回全 NaN，但没有任何提示

**修复建议**：
- 至少记录 warning 级别日志
- 考虑添加可选的 `raise_errors` 参数

**相关测试**：
- `tests/contract/test_return_type_consistency.py::TestKanbanExceptionLogging::test_kanban_logs_errors_for_debugging`

### 3. 错误类型一致性（P2）

**问题描述**：
- 不同数据源对无效股票代码的错误类型不统一
- 部分抛出 `ValueError`，部分抛出 `KeyError` 或自定义异常
- 错误信息格式不一致，缺少统一规范

**修复建议**：
- 定义统一的异常类型（如 `InvalidSymbolError`、`InvalidDateError`）
- 统一错误信息格式，包含足够上下文（symbol、date 等）

**相关测试**：
- `tests/contract/test_error_type_consistency.py`（新增）

## 类型注解问题列表

| 模块 | 问题 | 优先级 |
|------|------|--------|
| `factors/base.py` | `compute()` 返回类型注解不匹配 | P0 |
| `data/abstract_data_source.py` | 部分方法缺少类型注解 | P2 |
| `core/cache.py` | 部分缓存接口缺少类型注解 | P2 |

## 修复优先级总结

- **P0（立即修复）**：返回类型注解不匹配
- **P1（尽快修复）**：错误处理静默吞没
- **P2（计划修复）**：错误类型一致性、类型注解完善

## 新增测试文件

- `tests/contract/test_error_type_consistency.py`：测试错误类型一致性
