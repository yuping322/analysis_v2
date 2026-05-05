# API 契约与类型安全审计报告

**审计日期**: 2026-04-29
**审计方向**: 数据源契约、因子注册契约、缓存接口契约、类型注解一致性
**审计范围**: analysis_v2/data/、analysis_v2/factors/、analysis_v2/core/cache/

---

## 1. 审计方向与范围

本次审计随机选择了以下 3 个方向：

1. **数据源契约** — AbstractDataSource 接口完整性
2. **因子注册契约** — FactorRegistry 线程安全与一致性
3. **缓存接口契约** — FactorCacheManager/FactorStore 接口一致性

---

## 2. 发现的问题

### 2.1 数据源契约 — `AbstractDataSource` 方法数量不匹配

| 数据源 | 抽象方法数量 |
|--------|-------------|
| `abstract_data_source.py` | 71 |
| `tushare_adapter.py` | 70 |
| `baostock_adapter.py` | 70 |
| `eastmoney_adapter.py` | 70 |
| `efinance_adapter.py` | 70 |
| `jk2bt_data_adapter.py` | 70 |
| `mock_adapter.py` | 70 |
| `tickflow_adapter.py` | 70 |
| `lixinger_adapter.py` | 72 |
| `akshare_adapter.py` | 85 (多出 15 个扩展方法) |

**问题**: 所有数据源适配器都缺少 `get_data_source` 方法的实现。`AbstractDataSource.get_data_source` 是类方法，但在适配器中找不到对应实现。

**影响**: 这可能是 `DataSourceContext.get_data_source` 的配套方法，但缺少统一的接口契约。

### 2.2 数据源契约 — `get_market_spot` 参数签名不一致

**文件**: `docs/api_contract_consistency_audit.md` (历史问题)

| 方法 | fetcher.py 签名 | AbstractDataSource 签名 |
|------|-----------------|------------------------|
| `get_market_spot` | `date: Optional[str] = None` | `date: str`（必填） |

`fetcher.py` 允许 `date=None`，但抽象接口要求必填。

### 2.3 因子注册契约 — FactorRegistry 线程安全分析

**类**: `FactorRegistry` (analysis_v2/factors/base.py:705)

**现状**:
- 使用 `threading.RLock()` 保护 `_factors` 和 `_aliases` 字典
- `register()`、`get()`、`list_factors()`、`list_categories()` 都使用 `with cls._lock`
- `register_expression()` 使用 `with cls._lock`
- `register_expression_func()` 不在锁保护范围内

**问题**: `register_expression_func` 直接调用 `ExpressionFactor.register_func`，没有加锁。如果 `ExpressionFactor.register_func` 内部访问共享状态，可能存在竞态条件。

**代码片段** (analysis_v2/factors/base.py:887):
```python
@classmethod
def register_expression_func(cls, name: str, func: Callable) -> None:
    ExpressionFactor.register_func(name, func)  # 无锁调用
```

### 2.4 缓存接口契约 — FactorCacheManager 方法签名

**类**: `FactorCacheManager` (analysis_v2/core/cache/manager.py)

| 方法 | 返回类型 | 参数 |
|------|---------|------|
| `put_temp()` | `Path` | `date: str, category: str, data: pd.DataFrame, pid: int \| None` |
| `merge()` | `Path` | `date: str, category: str, pids: list[int] \| None` |
| `put()` | `Path` | `date: str, category: str, data: pd.DataFrame, meta: dict \| None` |
| `get()` | `pd.DataFrame` | `date: str, category: str, symbols: list[str] \| None, factors: list[str] \| None` |
| `get_range()` | `pd.DataFrame` | `start: str, end: str, category: str, symbols: list[str] \| None` |
| `exists()` | `bool` | `date: str, category: str` |
| `is_complete()` | `bool` | `date: str, categories: list[str]` |

**观察**:
- `put()` 和 `put_temp()` 都返回 `Path`，但行为不同（一个直接写，一个写临时文件）
- `get()` 和 `get_range()` 返回类型一致，接口一致性好
- 所有方法都有类型注解

### 2.5 类型注解问题 — 返回类型声明不一致

**FactorResult** (analysis_v2/factors/api/result.py):
- `to_wide()` 返回 `pd.DataFrame` — 正确
- `to_long()` 返回 `pd.DataFrame` — 正确
- `to_panel()` 返回 `pd.DataFrame` — 正确

**FactorRegistry.get()** (analysis_v2/factors/base.py:890):
```python
def get(cls, name: str) -> Optional[FactorBase]:
```
返回 `Optional[FactorBase]` — 正确

**DataSourceContext.get_data_source()** (analysis_v2/data/abstract_data_source.py:1101):
```python
def get_data_source(cls) -> AbstractDataSource:
```
但实现中直接返回 `_data_source`，如果未初始化会抛 `RuntimeError`。类型注解声明返回 `AbstractDataSource`，实际可能抛异常，类型注解缺少 `Union[AbstractDataSource, NoReturn]` 或类似声明。

### 2.6 向后兼容性 — 近期 API 变更

**最近修改的接口文件**:
- `abstract_data_source.py`: 6bce0d5, c53e2b1, 631af9f, 1e6b4a2, 4838ffe

**观察**:
- 提交消息为 "dr"、"df"、"sdf" 等，无法判断变更内容
- 建议所有接口变更应使用清晰的提交消息

---

## 3. 契约测试结果

已创建测试文件: `tests/contract/test_api_contract_audit_20260429.py`

**测试覆盖**:
1. `TestFactorReturnTypeConsistency` — 验证因子返回类型一致性
2. `TestParameterValidation` — 验证公开 API 参数校验
3. `TestInterfaceSignatureConsistency` — 验证接口签名一致性
4. `TestBackwardCompatibility` — 验证向后兼容性

---

## 4. 修复优先级与建议

| 优先级 | 问题 | 建议 |
|--------|------|------|
| **P1** | `DataSourceContext.get_data_source` 类型注解不完整 | 添加 `NoReturn` 或在文档中说明可能抛 RuntimeError |
| **P2** | `register_expression_func` 无锁调用 | 添加 `with cls._lock` 包裹 |
| **P3** | 历史问题 `get_market_spot` 参数不一致 | 统一 Optional 处理方式 |
| **P4** | 提交消息不清晰 | 使用有意义的 commit message |

---

## 5. 类型注解问题列表

| 文件 | 问题 |
|------|------|
| `abstract_data_source.py` | `get_data_source` 返回类型应考虑 RuntimeError |
| `factors/base.py` | `register_expression_func` 缺少锁保护 |
| `factors/api/result.py` | 类型注解正确，无需修改 |

---

## 6. 总结

1. **数据源契约**: 所有适配器都实现了 70 个 `get_*` 方法，但 `get_data_source` 方法缺失或命名不一致
2. **因子注册契约**: 基本线程安全，但 `register_expression_func` 需要加锁
3. **缓存接口契约**: 类型注解完整，接口一致性良好
4. **向后兼容性**: 接口变更需要清晰的 commit message

---

*本报告由 Claude 自动生成，测试文件位于 `tests/contract/test_api_contract_audit_20260429.py`*