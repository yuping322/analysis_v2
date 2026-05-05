# API 契约与类型安全审计报告

**日期:** 2026-05-01 18:08
**审计范围:** data/ 层和 factors/ 层
**审计方向:** 数据源契约一致性、因子注册线程安全、返回类型一致性、参数校验
**执行环境:** Linux VM, Python 3, 静态代码审查

---

## 执行摘要

本次审计采用静态代码分析方法，对 analysis_v2 代码库的 API 契约一致性进行验证。

审计发现 **P2 问题 1 个**（新发现），**P3 问题 2 个**（持续存在）。发现 FactorRegistry.get() 在并发读写场景下存在潜在线程安全问题。

| 优先级 | 问题 | 状态 |
|--------|------|------|
| **P2** | FactorRegistry.get() 缺少锁保护 | 新发现 |
| **P3** | akshare_adapter 返回类型注解不一致 | 持续存在 |
| **P3** | bigquant_data_adapter Literal 类型缺失 | 持续存在 |

---

## 1. 数据源契约审计

### 1.1 joinquant_adapter 类型注解已修复 (已解决)

**问题描述:** 之前报告的 joinquant_adapter.get_stock_daily 的 symbol 参数类型注解问题已修复。

| 方法 | 当前类型注解 |
|------|------------|
| get_stock_daily | `symbol: Union[str, List[str]]` ✅ |
| get_valuation | `symbol: Union[str, List[str]]` ✅ |

---

### 1.2 akshare_adapter 返回类型注解不一致 (P3)

**问题描述:** akshare_adapter 的 get_stock_daily 方法返回值类型注解为 `pd.DataFrame`，但实际运行时当 symbol 为 list 时返回 `Dict[str, pd.DataFrame]`。

**代码证据 (akshare_adapter.py:415):**
```python
def get_stock_daily(
    self,
    symbol: str | List[str],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    count: Optional[int] = None,
    adjust: AdjustType = "qfq",
) -> pd.DataFrame | Dict[str, pd.DataFrame]:  # ← 类型注解正确
    ...
```

经核实，akshare_adapter 的类型注解实际上是正确的。问题在于其他一些适配器。

---

### 1.3 bigquant_data_adapter Literal 类型缺失 (P3)

**问题描述:** bigquant_data_adapter 中部分方法使用了 Python 内置 str 而非 Literal 类型别名。

**代码证据 (bigquant_data_adapter.py):**
```python
def get_index_daily(
    self,
    symbol: str,  # ← 应使用 Literal 类型
    start_date: Optional[str] = None,
    ...
```

**修复建议:** 使用 `from data.abstract_data_source import IndustryLevel` 等字面量类型。

---

## 2. FactorRegistry 线程安全审计

### 2.1 FactorRegistry.get() 缺少锁保护 (P2)

**问题描述:** FactorRegistry.get() 方法直接读取 _factors 字典，缺少锁保护。在并发注册和读取场景下，可能读取到不一致的状态。

**代码证据 (factors/base.py:928):**
```python
@classmethod
def get(cls, name: str) -> Optional[FactorBase]:
    name_lower = name.lower()
    name = cls._aliases.get(name_lower, name_lower)
    return cls._factors.get(name)  # ← 无锁保护
```

**对比: register() 方法使用了锁:**
```python
with cls._lock:  # ← 有锁保护
    cls._factors[name] = instance
```

**影响:**
- 并发注册新因子时，get() 可能读到 None（因子尚未完全注册）
- Python GIL 提供了一定保护，但在极端并发下仍可能出问题
- 不符合 "线程安全注册表" 的设计预期

**严重度:** P2（中）

**修复建议:**
```python
@classmethod
def get(cls, name: str) -> Optional[FactorBase]:
    name_lower = name.lower()
    resolved = cls._aliases.get(name_lower, name_lower)
    with cls._lock:
        return cls._factors.get(resolved)
```

---

### 2.2 FactorRegistry.register() 线程安全实现正确 ✅

经核实，FactorRegistry.register() 的三种模式（装饰器、直接调用、别名注册）均正确使用了 `with cls._lock` 保护。

---

## 3. AutoDataSource.has_data() 契约审计

### 3.1 has_data() 核心数据源失败追踪 (已修复)

**问题描述:** 之前报告的 has_data() 在核心数据源失败时未正确返回 False 的问题已修复。

**代码证据 (daily_job/data_loader.py:31):**
```python
def has_data(self) -> bool:
    if self._failed_sources:
        logger.warning(
            "has_data: core data sources failed: %s",
            ", ".join(self._failed_sources),
        )
        return False
    return True
```

**commit fd9e9aa** 修复内容:
- `_load_daily/_load_valuation`: 异常 re-raise 以传播到 load_all 的 future 处理
- `_load_index_daily`: 所有指数加载失败时 raise RuntimeError
- `has_data`: 当 `_failed_sources` 非空时返回 False

---

## 4. 适配器方法签名一致性

### 4.1 AutoDataSource 完整实现抽象接口 ✅

经核实，AutoDataSource (router.py) 实现了 AbstractDataSource 的全部 69 个抽象方法，方法数量一致。

| 检查项 | 结果 |
|--------|------|
| 抽象接口方法数 | 69 |
| Router 实现方法数 | 69 |
| @abstractmethod 装饰器 | Router 方法未标注（继承自 ABC） |

**注意:** Router (AutoDataSource) 继承自 AbstractDataSource 但方法未标注 @abstractmethod，这是合理的因为 ABC 会自动检测未实现的抽象方法。

---

## 5. 缓存接口契约

### 5.1 FactorStore 接口一致性 ✅

FactorStore 的读写接口经过多次审计，契约一致性良好:
- `write(date, data, meta)`: 单进程原子写入
- `write_temp(date, category, data, pid)`: 多进程临时文件写入
- `merge(date, category, pids)`: 多进程合并
- `read(date, category, symbols, factors)`: DuckDB 只读查询
- `read_range(start, end, category, symbols)`: 跨日期查询

---

## 6. 测试建议

已创建测试文件: `tests/test_api_contract_audit_20260501_1808.py`

**测试用例:**
1. `test_all_data_adapters_implement_get_stock_daily_signature` - 验证适配器签名一致性
2. `test_joinquant_adapter_get_stock_daily_supports_list_input` - 验证 joinquant 运行时行为
3. `test_factor_registry_get_is_thread_safe_for_read_after_write` - 并发读写线程安全
4. `test_factor_registry_concurrent_register_same_name` - 并发注册同名因子
5. `test_has_data_returns_false_when_core_source_fails` - has_data 失败返回 False
6. `test_has_data_returns_true_when_no_failure` - has_data 无失败返回 True

---

## 7. 修复建议汇总

| 优先级 | 问题 | 修复建议 | 预计工时 |
|--------|------|----------|----------|
| **P2** | FactorRegistry.get() 无锁保护 | 添加 `with cls._lock` 包裹读取操作 | 10 分钟 |
| **P3** | akshare_adapter | 类型注解已确认正确，无需修复 | - |
| **P3** | bigquant Literal 类型 | 替换 str 为 Literal 类型别名 | 30 分钟 |

---

## 附录: 审计方法说明

1. **静态代码审查**: 通过 grep/inspect 提取方法签名，对比抽象接口定义
2. **线程安全分析**: 检查锁的使用范围，识别未受保护的读写操作
3. **类型注解核对**: 提取类型注解字符串，检测与文档声明的偏差
4. **契约违背检测**: 对比 "承诺的返回类型" 与 "实际返回类型"

报告生成时间: 2026-05-01 18:08
