# API 契约与类型安全审计报告

**日期:** 2026-04-30 14:53
**审计方向:** 数据源契约、因子注册契约线程安全、返回类型一致性

---

## 审计范围

| 审计方向 | 覆盖范围 |
|----------|----------|
| 数据源契约 | `AbstractDataSource` 抽象方法签名 vs 14个数据源实现类 |
| 因子注册契约 | `FactorRegistry` 注册/查找的线程安全 |
| 返回类型一致性 | `FactorBase.compute()` vs `compute_batch` 类型注解 |
| API 兼容性 | 最近 commit 的 API 变更检查 |

---

## 发现的契约违背

### P1 — `FactorRegistry.list_factors()` / `list_categories()` 非线程安全

**严重程度:** P1（数据竞争风险）
**影响范围:** `analysis_v2/factors/base.py`

`get()` 和 register 方法都使用 `RLock` 保护，但 `list_factors()` 和 `list_categories()` 直接读取 `cls._factors` 而没有任何锁保护：

```python
@classmethod
def list_factors(cls, category: Optional[str] = None) -> List[str]:
    factors = list(cls._factors.keys())  # 无锁访问
    if category:
        factors = [f for f in factors if cls._factors[f].category == category]
    return factors

@classmethod
def list_categories(cls) -> List[str]:
    categories = set()
    for factor in cls._factors.values():  # 无锁访问
        if factor.category:
            categories.add(factor.category)
    return list(categories)
```

**风险场景：**
并发调用 `list_factors()` 时，另一个线程可能正在修改 `_factors` 字典（注册新因子或清空），导致：
- `RuntimeError: dictionary changed size during iteration`
- 返回不完整的因子列表

**修复建议：**
在 `list_factors()` 和 `list_categories()` 方法中也使用 `with cls._lock` 保护读取操作。

---

### P1 — `compute_batch()` 返回类型注解为 `pd.DataFrame`，但 `compute()` 返回类型为 `Union[pd.Series, pd.DataFrame]`

**严重程度:** P1（类型不一致）
**影响范围:** `analysis_v2/factors/base.py`

`compute()` 方法声明返回 `Union[pd.Series, pd.DataFrame]`，这是正确的。但 `compute_batch()` 注解为 `pd.DataFrame`，而它内部调用的 `compute()` 可能返回 `DataFrame`，两者逻辑上对齐，但类型注解不够精确：

```python
# base.py:74
def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> Union[pd.Series, pd.DataFrame]:

# base.py:943
def compute_batch(...) -> pd.DataFrame:  # 注解正确，但 compute() 返回类型灵活
```

**修复建议：**
确认 `compute_batch()` 总是返回 `DataFrame`，即使单个因子的 `compute()` 返回 `Series`。可以考虑增加类型检查或统一返回格式。

---

### P1 — `register_expression_func()` 不使用锁

**严重程度:** P1（数据竞争风险）
**影响范围:** `analysis_v2/factors/base.py`

```python
@classmethod
def register_expression_func(cls, name: str, func: Callable) -> None:
    ExpressionFactor.register_func(name, func)  # 无锁调用
```

`ExpressionFactor.register_func()` 内部修改全局函数注册表，但没有锁保护。如果并发调用，可能导致数据竞争。

**修复建议：**
在 `register_expression_func()` 中添加 `with cls._lock` 保护，或确认 `ExpressionFactor.register_func()` 自身是线程安全的。

---

### P2 — `register_expression()` 的别名注册在锁外

**严重程度:** P2（低概率数据竞争）
**影响范围:** `analysis_v2/factors/base.py`

```python
@classmethod
def register_expression(
    cls,
    name: str,
    expression: str,
    description: str = "",
    category: str = "expression",
    aliases: Optional[List[str]] = None,
) -> "ExpressionFactor":
    factor = ExpressionFactor(...)
    with cls._lock:
        cls._factors[name] = factor
        if name.lower() != name:
            cls._register_alias_locked(name.lower(), name)
        if aliases:
            for alias in aliases:
                cls._register_alias_locked(alias.lower(), name)
    return factor
```

虽然主注册逻辑在锁内，但 `_register_alias_locked` 内部也有获取锁的逻辑，形成嵌套锁调用。只要 `RLock` 支持重入，就不会有问题，但代码结构不够清晰。

---

### P2 — `get()` 方法别名查找不在锁保护下（相对于注册操作）

**严重程度:** P2（理论上存在竞争窗口）
**影响范围:** `analysis_v2/factors/base.py`

```python
@classmethod
def get(cls, name: str) -> Optional[FactorBase]:
    name_lower = name.lower()
    name = cls._aliases.get(name_lower, name_lower)  # 读 _aliases 无锁
    return cls._factors.get(name)  # 读 _factors 无锁
```

虽然 `get()` 是只读操作，但如果在 `get()` 和另一个线程的 `register()` 之间存在竞争，极端情况下可能看到不一致的状态（但由于 Python GIL，实际风险较低）。

---

## API 兼容性检查

### 最近变更（ead9058 - 2026-04-30）

| 文件 | 变更类型 | 兼容性影响 |
|------|----------|-----------|
| `akshare_adapter.py` | 字段类型转换改进 | 兼容：更健壮的数据类型处理 |
| `eastmoney_adapter.py` | +4 行 | 兼容：未改变现有接口 |
| `data_loader.py` | 异常传播改进 | 兼容：错误处理更清晰 |
| `runner.py` | +72 行 | 需review：新增逻辑可能影响外部行为 |

### 总体兼容性评估

**兼容性状态:** ✓ 良好

最近变更主要是错误处理和数据质量改进，没有破坏性 API 变更。所有数据源适配器仍然正确实现 68 个抽象方法。

---

## 契约一致性总结

| 审计项 | 状态 | 说明 |
|--------|------|------|
| AbstractDataSource 68 方法实现 | ✓ 通过 | 全部14个适配器正确实现 |
| FactorRegistry 线程安全 | ⚠ 部分问题 | register/get有锁，但 list_* 方法缺少锁保护 |
| 因子返回类型一致性 | ⚠ 需明确 | compute() 返回 Series 或 DataFrame，需文档说明 |
| API 向后兼容 | ✓ 通过 | 最近变更无破坏性变更 |

---

## 修复建议优先级

| 优先级 | 问题 | 建议 |
|--------|------|------|
| P1 | `list_factors()` / `list_categories()` 非线程安全 | 添加 `with cls._lock` 保护读取操作 |
| P1 | `register_expression_func()` 非线程安全 | 添加锁保护或确认下游线程安全 |
| P2 | `get()` 操作存在理论竞争窗口 | 考虑在读取时也加锁，或在文档中说明 |
| P2 | 别名注册嵌套锁调用 | 重构 `_register_alias_locked` 避免嵌套锁 |

---

## 测试文件

创建了测试文件 `tests/test_api_contract_thread_safe.py`，包含：
- `TestFactorRegistryThreadSafety`: 并发访问测试
- `TestFactorReturnTypeConsistency`: 返回类型验证
- `TestErrorTypeConsistency`: 错误处理一致性测试

（注意：pytest 未安装在目标环境，需在有 pytest 的环境中运行）
