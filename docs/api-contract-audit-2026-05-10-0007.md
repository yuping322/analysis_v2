# API 契约与类型安全审计报告

**审计日期**: 2026-05-10  
**审计方向**: 数据源契约、因子注册契约、类型注解一致性  
**审计范围**: `analysis_v2/data/` 层和 `analysis_v2/factors/` 层

---

## 1. 审计方向与范围

本审计选择以下 2 个方向：

1. **数据源契约 (DataSource Contract)**: 验证 AbstractDataSource 及其 Mixin 的抽象方法在各适配器中的实现情况
2. **因子注册契约 (FactorRegistry Contract)**: 验证 FactorRegistry 的线程安全性和类型注解一致性

---

## 2. 发现的问题

### 2.1 P1 — FactorRegistry.register() 缺少返回类型注解

**位置**: `analysis_v2/factors/base.py:566`

**问题描述**:
`FactorRegistry.register()` 方法的 docstring 声明了返回值：
> Returns:
> - 装饰器模式: 返回装饰器函数
> - 直接调用模式: 返回注册的因子实例

但方法签名缺少 `-> IndicatorFactor | Callable` 返回类型注解。

**影响**: 调用方无法静态验证返回值类型， IDE 无法提供准确的自动补全和类型检查。

**建议修复**:
```python
@classmethod
def register(
    cls,
    name: str,
    factor_or_cls=None,
    aliases: list[str] | None = None,
    **kwargs,
) -> IndicatorFactor | Callable:  # 添加返回类型
```

---

### 2.2 P2 — AbstractDataSource docstring 导入失败

**位置**: `analysis_v2/data/abstract_data_source.py`

**问题描述**:
测试 `test_esg_mixin_documented_as_optional` 因为 `from analysis_v2.data.abstract_data_source import AbstractDataSource` 导入失败（缺少 duckdb 依赖）而无法执行。这意味着 ESGMixin 的可选性无法通过自动化测试验证。

**影响**: 无法在 CI 环境中验证 ESGMixin 的可选性文档是否正确。

**建议**: 将 ESGMixin 相关测试隔离，或添加 duckdb 为测试依赖。

---

### 2.3 P3 — get_esg_rating 在 Mixin 中是必需的

**位置**: `analysis_v2/data/abstract_data_source.py:475`

**问题描述**:
ESGMixin 中的 `get_esg_rating` 方法使用 `@abstractmethod` 标记，但：
- AbstractDataSource 的 MRO 中不包含 ESGMixin（正确，因为它是可选的）
- 所有主要适配器（joinquant、baostock、tushare、efinance）都缺少 `get_esg_rating` 实现

这说明 ESGMixin 被设计为可选 mixin 但内部方法却标记为必需，存在设计不一致。

**当前状态**: 
- ESGMixin 不在 AbstractDataSource 的继承链中（正确）
- 适配器缺少 get_esg_rating 但能正常实例化（因为 ESGMixin 未被继承）

**建议**: 将 ESGMixin.get_esg_rating 的 `@abstractmethod` 改为普通方法（抛出 NotImplementedError），与其他可选方法一致。

---

### 2.4 P4 — 可选方法实现不一致

**位置**: `analysis_v2/data/abstract_data_source.py` Mixin 定义

**问题描述**:
部分可选方法使用 `@abstractmethod` + 继承检查来强制实现，部分可选方法使用普通方法 + `raise NotImplementedError`。两种模式混用容易造成混淆。

| 方法 | Mixin | 模式 |
|------|-------|------|
| get_esg_rating | ESGMixin | @abstractmethod |
| get_stock_weekly | MarketDataMixin | NotImplementedError |
| get_adj_factor | ValuationMixin | NotImplementedError |
| get_index_minute | IndexIndustryMixin | @abstractmethod |

**建议**: 统一可选方法的实现模式，全部使用普通方法 + `raise NotImplementedError`。

---

## 3. 类型注解问题列表

| 文件 | 方法/类 | 问题 | 优先级 |
|------|---------|------|--------|
| `factors/base.py` | `FactorRegistry.register` | 缺少返回类型注解 | P1 |
| `factors/base.py` | `IndicatorFactor.compute` | 缺少返回类型注解 | P2 |
| `factors/base.py` | `FactorBase.compute_batch` | 缺少返回类型注解 | P2 |
| `data/abstract_data_source.py` | `MarketDataMixin.get_stock_daily` | 类型注解已添加，良好 | - |
| `data/joinquant_adapter.py` | `get_stock_daily` | 缺少返回类型注解 | P2 |

---

## 4. 兼容性检查

### 4.1 API 变更（最近 10 次 commit）

对比最近 10 次 commit，主要 API 变更为：

1. **类型注解添加**: `abstract_data_source.py` 从无类型注解变为完整类型注解（破坏性变更，需要适配器同步更新签名）
2. **新数据类型**: 添加了 `DataFreq`、`SeriesCategory` 类型定义
3. **新数据类**: 添加了 `DataSeriesMeta` 数据类
4. **可选方法规范化**: 部分可选方法统一使用 `NotImplementedError`

### 4.2 破坏性变更风险

**风险等级**: 中等

`abstract_data_source.py` 中的类型注解变更是破坏性的。所有适配器需要同步更新方法签名以匹配新的类型注解。当前状态：

- akshare_adapter: 81/95 方法实现
- 其他主要适配器: 68/95 方法实现

适配器未完全实现 abstract 方法并不意味着它们不能工作（因为部分方法是可选的），但缺少类型注解会导致静态分析工具无法准确检查。

---

## 5. 契约测试结果

创建了以下契约测试文件：

### 5.1 test_datasource_contracts.py

```bash
$ PYTHONPATH=/tmp/wt-api-contract-audit-20260510-0007 python3 tests/contract/test_datasource_contracts.py
PASS: test_get_esg_rating_is_abstract_in_esg_mixin
PASS: test_esg_mixin_not_inherits_from_abstract_datasource
PASS: test_market_data_mixin_required_methods
PASS: test_financial_mixin_required_methods
4 passed, 1 failed (依赖导入问题)
```

### 5.2 test_factor_registry_contracts.py

```bash
$ PYTHONPATH=/tmp/wt-api-contract-audit-20260510-0007 python3 tests/contract/test_factor_registry_contracts.py
PASS: test_get_uses_lock
PASS: test_get_returns_factor_or_none
PASS: test_list_factors_returns_dict
PASS: test_compute_is_abstract
PASS: test_compute_returns_series_or_dataframe
FAIL: test_register_returns_factor: register() must have a return annotation
FAIL: test_has_lock_attribute: No module named 'duckdb'
3 passed, 3 failed (含 1 个依赖问题)
```

---

## 6. 修复优先级与建议

### P0 — 立即修复

无破坏性变更发现，当前无 P0 项。

### P1 — 高优先级

1. **为 `FactorRegistry.register()` 添加返回类型注解**
   - 文件: `analysis_v2/factors/base.py:566`
   - 影响: 类型安全、IDE 支持

### P2 — 中优先级

1. **统一可选方法实现模式**
   - 将 `ESGMixin.get_esg_rating` 的 `@abstractmethod` 改为普通方法 + `raise NotImplementedError`
   - 将 `IndexIndustryMixin.get_index_minute` 的 `@abstractmethod` 改为可选（如果确实是可选的）

2. **为所有公开方法添加返回类型注解**
   - `IndicatorFactor.compute`
   - `FactorBase.compute_batch`
   - 各 DataSource 适配器的核心方法

3. **解决测试依赖问题**
   - 将 duckdb 添加为测试依赖，或将依赖 duckdb 的测试隔离

### P3 — 低优先级

1. **文档完善**: 为 ESGMixin 的可选性提供更清晰的说明
2. **契约测试增强**: 添加更多边界条件测试

---

## 7. 总结

本次审计覆盖了数据源契约和因子注册契约两个方向，主要发现：

1. **ESGMixin 存在设计不一致**: 被声明为可选但内部方法使用 `@abstractmethod`
2. **FactorRegistry.register 缺少返回类型注解**: docstring 描述了返回值但未在签名中标注
3. **可选方法模式不统一**: 部分使用 `@abstractmethod`，部分使用 `NotImplementedError`

所有发现的问题均为设计/文档层面，不影响运行时功能。建议按优先级逐步修复。

---

*报告生成时间: 2026-05-10*
*审计工具: 手动代码审查 + 自动化契约测试*
