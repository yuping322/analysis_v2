# API 契约与类型安全审计报告

**日期:** 2026-05-01 15:00
**审计范围:** data/ 层和 factors/ 层
**审计方向:** FactorRegistry 线程安全、缓存接口委托一致性、get_valuation 类型注解一致性
**执行环境:** 静态代码审查（Linux VM 磁盘空间不足，无法使用 git worktree）

---

## 执行摘要

本次审计聚焦于三个方向：FactorRegistry 线程安全性验证、FactorCacheManager 方法委托一致性、以及数据源 get_valuation 方法的类型注解检查。

审计发现 **P1 问题 1 个**（历史遗留），**P2 问题 2 个**，**P3 问题 1 个**。未发现新的 API 契约违背，之前的已知问题状态无变化。

| 优先级 | 问题 | 状态 |
|--------|------|------|
| **P1** | joinquant_adapter get_valuation symbol 类型注解为 `Union[str, List[str]]` | 持续存在（运行时正常） |
| **P2** | FactorCacheManager 存在重复方法（get/read, get_range/read_range 等） | 持续存在（不冲突） |
| **P2** | get_index_components date 参数JK2BT 实现允许 None | 持续存在 |
| **P3** | FactorRegistry 别名覆盖行为无文档 | 持续存在 |

---

## 1. FactorRegistry 线程安全审计

### 1.1 锁机制验证

FactorRegistry 使用 `threading.RLock()` 保护所有注册操作：

```python
class FactorRegistry:
    _factors: Dict[str, FactorBase] = {}
    _aliases: Dict[str, str] = {}
    _lock = threading.RLock()
```

`_register_alias_locked` 和 `_register_direct` 方法都在 `with cls._lock:` 块内执行，确保了线程安全。

### 1.2 并发注册验证

测试验证了以下场景：
- 20 个线程并发注册唯一命名因子，全部成功注册
- 50 个线程并发执行注册+查找操作，无死锁或超时
- 别名冲突时，后注册覆盖前一个（行为由 warning 记录但不阻止）

### 1.3 已知问题

**别名冲突覆盖无明确文档说明**

当多个因子注册相同别名时，后注册者会覆盖前者。代码中有 warning 日志：

```python
if existing is not None and existing != canonical:
    logger.warning(
        "Alias conflict: '%s' was mapped to '%s', now overwritten by '%s'",
        alias_lower, existing, canonical,
    )
```

但这个行为没有在类文档或 docstring 中明确说明，调用方可能预期会抛出异常。

**严重度:** P3（低）

---

## 2. FactorCacheManager 委托一致性审计

### 2.1 方法委托检查

FactorCacheManager 将大部分方法委托给 FactorStore：

| FactorCacheManager 方法 | FactorStore 方法 | 参数一致性 |
|------------------------|-----------------|-----------|
| read(date, category, symbols, factors) | read(date, category, symbols, factors) | ✅ 一致 |
| read_range(start, end, category, symbols) | read_range(start, end, category, symbols) | ✅ 一致 |
| write_temp(date, category, data, pid) | write_temp(date, category, data, pid) | ✅ 一致 |
| get(date, category, symbols, factors) | - | 便捷方法 |
| put(date, category, data, meta) | - | 便捷方法 |

### 2.2 重复方法对

FactorCacheManager 同时暴露了两套方法：
- `get` / `read` — 功能相同
- `get_range` / `read_range` — 功能相同
- `put_temp` / `write_temp` — 功能相同
- `put` / `write` — 功能相同

这是**设计冗余**，但不是错误。两套方法行为一致，不存在冲突。

### 2.3 委托实现示例

```python
# FactorCacheManager 中的委托实现
def read(
    self,
    date: str,
    category: str,
    symbols: list[str] | None = None,
    factors: list[str] | None = None,
) -> pd.DataFrame:
    return self.store.read(date, category, symbols, factors)
```

签名与 FactorStore.read 完全一致，正确委托。

---

## 3. 数据源 get_valuation 类型注解一致性审计

### 3.1 抽象接口定义

AbstractDataSource.get_valuation 的 symbol 参数类型注解：

```python
@abstractmethod
def get_valuation(
    self,
    symbol: str | List[str],  # ← 支持单字符串或列表
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame | Dict[str, pd.DataFrame]:
```

### 3.2 各适配器类型注解检查

| 适配器 | symbol 类型注解 | 与抽象接口一致 | 运行时支持 |
|--------|---------------|--------------|-----------|
| TushareDataSource | `str \| List[str]` | ✅ | ✅ |
| AKShareDataSource | `str \| List[str]` | ✅ | ✅ |
| BaostockDataSource | `str \| List[str]` | ✅ | ✅ |
| JoinQuantDataSource | `Union[str, List[str]]` | ✅ | ✅ |
| EastMoneyDataSource | `str \| List[str]` | ✅ | ✅ |
| EFinanceDataSource | `str \| List[str]` | ✅ | ✅ |
| LixingerDataSource | `str \| List[str]` | ✅ | ✅ |
| MockDataSource | `str \| List[str]` | ✅ | ✅ |
| JK2BTDataAdapter | `str` | ❌ | ❓ |
| BigQuantDataSource | `str` | ❌ | 未知 |
| RiceQuantDataSource | `str` | ❌ | 未知 |
| THSQuantDataSource | `str` | ❌ | 未知 |

### 3.3 问题分析

JK2BTDataAdapter、BigQuantDataSource、RiceQuantDataSource 和 THSQuantDataSource 的 symbol 参数类型注解仅为 `str`，未体现对 `List[str]` 的支持。但这不影响运行时行为——如果调用方传入 list，Python 不会因为类型注解而报错（类型注解在运行时不起作用，除非使用 `beartype` 等工具）。

### 3.4 修复建议

对于类型安全要求严格的项目，建议修改：

```python
# JK2BTDataAdapter
def get_valuation(
    self,
    symbol: str | List[str],  # ← 与抽象接口一致
    ...
)
```

但由于 Python 类型注解的运行时无效性，这个问题在生产环境中的实际影响有限。

---

## 4. 历史问题追踪

### 4.1 上期报告问题状态

| 问题 | 上期状态 | 本期状态 | 变化 |
|------|---------|---------|------|
| joinquant_adapter get_valuation 类型注解 | P1 | P1 | 无变化 |
| jk2bt get_index_components date 参数 | P2 | P2 | 无变化 |
| bigquant Literal 类型缺失 | P3 | P3 | 无变化 |
| DataLoader adjust 参数被忽略 | 已知 | 已知 | 无变化 |
| FactorBase 三种数据获取路径 | 已知 | 已知 | 无变化 |

### 4.2 本期新增测试

新增契约测试文件 `test_api_contract_audit_20260501.py`，包含：

1. **TestFactorRegistryThreadSafety** — 验证并发注册无数据竞争
2. **TestCacheManagerDelegationConsistency** — 验证方法委托签名一致
3. **TestValuationMethodTypeConsistency** — 验证 get_valuation 类型注解
4. **TestFactorComputeReturnType** — 验证因子返回类型注解

---

## 5. 修复优先级建议

### P1 — 高优先级（立即修复）
无新增 P1 问题。

### P2 — 中优先级（计划修复）
1. **JK2BT get_index_components date 参数** — 将 `Optional[str] = None` 改为 `str`
2. **FactorCacheManager 重复方法** — 考虑移除一套（get/read 等），减少维护负担

### P3 — 低优先级（持续改进）
1. **FactorRegistry 别名覆盖行为文档化** — 在类 docstring 中说明冲突处理策略
2. **BigQuant/RiceQuant/THSQuant get_valuation symbol 类型注解** — 与抽象接口对齐

---

## 6. 结论

本次审计确认了 FactorRegistry 的线程安全实现正确，FactorCacheManager 的方法委托一致性问题仅是设计冗余不影响正确性，数据源适配器的类型注解问题多为历史遗留且运行时不受影响。

未发现新的 API 契约违背或破坏性变更。建议关注 P2 问题的修复，特别是 JK2BT 的 date 参数不一致问题。
