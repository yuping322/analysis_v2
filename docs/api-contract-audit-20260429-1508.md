# API 契约与类型安全审计报告

**审计日期**: 2026-04-29 15:08  
**审计方向**: 数据源契约完整性、因子返回类型一致性、错误处理统一性  
**审计范围**: `analysis_v2/data/` 和 `analysis_v2/factors/` 层  

---

## 1. 审计方向与范围

本次审计随机选择了以下 3 个方向：

| 方向 | 说明 |
|------|------|
| **数据源契约** | AbstractDataSource 的 68 个抽象方法在各实现类中的完整性 |
| **返回类型一致性** | FactorBase.compute() 声明的返回类型 vs 实际行为 |
| **错误类型一致性** | 数据源适配器在处理不支持的方法时的异常类型统一性 |

---

## 2. 发现的契约违背

### P0 - JoinQuantCLIDataSource 未继承 AbstractDataSource

**文件**: `analysis_v2/data/joinquant_cli_adapter.py`

**问题描述**:
- `JoinQuantCLIDataSource` 是一个独立的数据源实现，但**没有继承** `AbstractDataSource`
- 它只实现了 11 个方法，缺少 57 个抽象方法
- 不在路由优先级中，但可能存在调用方直接使用

**影响**:
- 路由系统 (`AutoDataSource`) 无法识别此数据源
- 调用方无法通过统一接口使用，违反"所有数据源遵循同一抽象接口"的约定

**修复建议**:
```python
# 选项 A: 让 JoinQuantCLIDataSource 继承 AbstractDataSource 并实现全部 68 个方法
class JoinQuantCLIDataSource(AbstractDataSource):
    ...

# 选项 B: 如果 CLI 适配器只用于特定场景，将其标记为内部类并添加明确文档
```

---

### P1 - FactorBase.compute() 返回类型注解不准确

**文件**: `analysis_v2/factors/base.py:47`

**问题描述**:
当前注解为 `pd.Series`，但以下因子实际返回 `pd.DataFrame`：

| 因子类 | 文件 | 实际返回 |
|--------|------|----------|
| MACDFactor | batch_compute.py | DataFrame (dif, dea, hist) |
| KDJFactor | batch_compute.py | DataFrame (k, d, j) |
| BOLLFactor | batch_compute.py | DataFrame (boll_up, boll, boll_down, boll_width) |

**影响**:
- 类型检查工具 (mypy) 无法发现返回类型错误
- 调用方对返回类型产生疑惑，需要运行时检查

**修复建议**:
```python
from typing import Union
def compute(self, symbol, end_date=None, **kwargs) -> Union[pd.Series, pd.DataFrame]:
```

---

### P2 - 数据源适配器错误类型不统一

**发现**: 不同适配器对"不支持的方法"使用不同的错误类型

| 适配器 | 错误类型 | 示例 |
|--------|---------|------|
| baostock_adapter | NotImplementedError | get_index_valuation, get_industry_daily (共 22 处) |
| efinance_adapter | NotImplementedError | get_valuation, get_financial (共 64 处) |
| akshare_adapter | RuntimeError | akshare not available |
| efinance_adapter | RuntimeError | package not installed |

**影响**:
- 调用方难以统一处理"方法不支持"类型的错误
- 需要 try/except 多种异常类型

---

## 3. 类型注解问题列表

AbstractDataSource 的 68 个抽象方法均已包含完整的类型注解，无需修复。

在 adapters 中发现部分方法参数缺少类型注解：

| 文件 | 方法 | 缺失参数 |
|------|------|----------|
| baostock_adapter.py | get_stock_daily | adjust 参数无类型 |
| efinance_adapter.py | get_stock_minute | freq 参数无类型 |
| joinquant_adapter.py | get_financial | period 参数无类型 |

---

## 4. 测试用例

**文件**: `tests/contract/test_api_contract_audit_20260429.py`

| 测试类 | 测试方法 | 验证内容 |
|--------|----------|----------|
| TestJoinQuantCLIDataSourceContract | test_joinquant_cli_inherits_abstract_data_source | JoinQuantCLIDataSource 继承 AbstractDataSource |
| TestJoinQuantCLIDataSourceContract | test_joinquant_cli_implements_all_required_methods | 实现全部 68 个抽象方法 |
| TestFactorReturnTypeConsistency | test_factor_base_compute_return_type_annotation | compute() 返回类型注解正确 |
| TestErrorTypeConsistency | test_unsupported_methods_raise_notimplementederror | 不支持方法抛 NotImplementedError |
| TestAdapterReturnConsistency | test_all_adapters_return_dataframe_for_stock_daily | get_stock_daily 返回 DataFrame |
| TestTypeAnnotationCompleteness | test_abstract_data_source_has_complete_type_annotations | 抽象方法注解完整 |

---

## 5. 修复优先级总结

| 优先级 | 问题 | 影响 |
|--------|------|------|
| **P0** | JoinQuantCLIDataSource 未继承 AbstractDataSource | 数据源接口不统一 |
| **P1** | FactorBase.compute() 返回类型注解不准确 | 类型检查失效 |
| **P2** | 适配器错误类型不统一 | 错误处理复杂 |

---

## 6. 参考文档

- 历史审计报告: `docs/api_contract_consistency_audit.md`
- 抽象接口定义: `analysis_v2/data/abstract_data_source.py`
- 因子基类: `analysis_v2/factors/base.py`
- 测试契约目录: `tests/contract/`
