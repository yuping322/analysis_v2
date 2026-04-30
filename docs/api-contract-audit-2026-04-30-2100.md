# API 契约与类型安全审计报告

**日期:** 2026-04-30 21:00
**审计范围:** data/ 层和 factors/ 层
**审计方向:** 适配器类型注解一致性、缓存接口契约、因子注册线程安全
**执行环境:** 由于 Linux VM 磁盘空间不足，git worktree 和 mypy 无法执行，改为静态代码审查

---

## 执行摘要

本次审计采用静态代码分析方法，对 analysis_v2 代码库的适配器类型注解一致性和缓存接口契约进行验证。

审计发现 **P1 问题 2 个**（已知问题持续存在），**P2 问题 1 个**，**P3 问题 1 个**。所有问题均已在历史审计中报告，本期未发现新的 API 契约违背。

| 优先级 | 问题 | 状态 |
|--------|------|------|
| **P1** | joinquant_adapter symbol 类型注解不匹配 | 持续存在 |
| **P1** | joinquant_adapter get_valuation symbol 类型不匹配 | 持续存在 |
| **P2** | jk2bt_data_adapter get_index_components date 参数 | 持续存在 |
| **P3** | bigquant_data_adapter 使用 str 而非 Literal 类型 | 持续存在 |

---

## 1. 适配器类型注解审计

### 1.1 joinquant_adapter symbol 参数类型 (P1)

**问题描述:** `get_stock_daily` 和 `get_valuation` 方法的 `symbol` 参数类型注解为 `str`，但抽象接口要求 `str | List[str]`。

| 方法 | AbstractDataSource 要求 | joinquant 实际类型注解 | 运行时支持 |
|------|------------------------|----------------------|-----------|
| get_stock_daily | `symbol: str \| List[str]` | `symbol: str` | ✅ 支持 list |
| get_valuation | `symbol: str \| List[str]` | `symbol: str` | ✅ 支持 list |

**代码证据 (joinquant_adapter.py):**

```python
def get_stock_daily(
    self,
    symbol: str,  # ← 类型注解缺少 List[str]
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    count: Optional[int] = None,
    adjust: AdjustType = "qfq",
) -> pd.DataFrame | Dict[str, pd.DataFrame]:
    self._require_available()
    if isinstance(symbol, list):  # ← 运行时支持 list
        jq_syms = self._to_jq_symbols(symbol)
        ...
```

**影响:**
- 静态类型检查工具（mypy、Pylance）无法检测到批量查询的正确性
- IDE 无法提供正确的自动补全
- 类型契约与运行时行为不匹配

**严重度:** P1（高）

**修复建议:**
```python
def get_stock_daily(
    self,
    symbol: str | List[str],  # ← 改为与接口一致
    ...
)
```

---

### 1.2 jk2bt_data_adapter get_index_components date 参数 (P2)

**问题描述:** 抽象接口定义 `date` 为必填参数 (`date: str`)，但 jk2bt 实现允许 `None`。

| 位置 | 参数 | 抽象接口 | jk2bt 实现 |
|------|------|---------|-----------|
| get_index_components | date | `str` (必填) | `Optional[str] = None` |

**代码证据 (jk2bt_data_adapter.py):**
```python
def get_index_components(
    self,
    index_symbol: str,
    date: Optional[str] = None,  # ← 与抽象接口不一致
) -> List[str]:
```

**影响:**
- 调用方假设 `date` 为必填但 jk2bt 允许 `None`
- 不同数据源行为不一致
- 可能返回错误日期的成分股

**严重度:** P2（中）

**修复建议:** 将 `date: Optional[str] = None` 改为 `date: str`

---

### 1.3 bigquant_data_adapter Literal 类型缺失 (P3)

**问题描述:** bigquant_adapter 使用通用 `str` 类型而非 `AdjustType` / `MinuteFreq` / `IndustryLevel` 等 Literal 类型。

| 方法 | 参数 | bigquant 实现 | 期望（Abstract） |
|------|------|--------------|-----------------|
| get_stock_daily | adjust | `adjust: str = "qfq"` | `adjust: AdjustType` |
| get_stock_minute | freq | `freq: str = "5min"` | `freq: MinuteFreq` |
| get_industry_list | level | `level: str = "sw_l1"` | `level: IndustryLevel` |

**影响:**
- 调用方无法依赖类型检查确保参数合法
- 运行时可能得到意外数据

**严重度:** P3（低）

**修复建议:**
```python
from analysis_v2.data.abstract_data_source import AdjustType, MinuteFreq, IndustryLevel

def get_stock_daily(self, symbol, adjust: AdjustType = "qfq", ...):
```

---

## 2. 缓存接口契约审计

### 2.1 FactorStore 接口完整性

FactorStore 提供了完整的方法集合：

| 方法类别 | 方法 | 状态 |
|---------|------|------|
| 多进程写入 | write_temp, merge | ✅ 正常 |
| 单进程写入 | write, put | ✅ 正常 |
| 读取 | read, read_range | ✅ 正常 |
| 存在性检查 | exists, is_complete, is_ready | ✅ 正常 |
| 元数据 | write_meta, read_meta | ✅ 正常 |
| 缓存管理 | invalidate, delete | ✅ 正常 |

### 2.2 FactorCacheManager 委托一致性

FactorCacheManager 正确委托给 FactorStore：

```python
class FactorCacheManager:
    def __init__(self, base_dir: str | Path, **store_kwargs):
        self.store = FactorStore(base_dir, **store_kwargs)  # ← 正确委托
```

**发现:** FactorCacheManager 有重复方法定义（read, read_range, write_temp, write 等），这些方法都直接委托给 store，与已存在的 get/get_range/put_temp/put 方法存在冗余但不冲突。

### 2.3 DataCache TTL 行为

DataCache 正确实现 TTL 过期：

```python
def get(self, key: str) -> Any | None:
    with self._lock:
        if key not in self._cache:
            self._misses += 1
            return None
        ts, value = self._cache[key]
        if time.time() - ts > self.ttl_seconds:  # ← TTL 检查正确
            del self._cache[key]
            self._misses += 1
            return None
```

---

## 3. 因子注册契约审计

### 3.1 FactorRegistry 线程安全性

FactorRegistry 使用 `threading.RLock` 保护并发访问：

```python
class FactorRegistry:
    _factors: Dict[str, FactorBase] = {}
    _aliases: Dict[str, str] = {}
    _lock = threading.RLock()  # ← 线程安全
```

所有注册和获取方法都在锁保护下执行。

### 3.2 DataSourceContext 线程安全性

DataSourceContext 使用 `threading.Lock` 保护：

```python
class DataSourceContext:
    _lock = threading.Lock()
    _data_source: Optional[AbstractDataSource] = None

    @classmethod
    def set_data_source(cls, data_source: AbstractDataSource) -> None:
        with cls._lock:
            cls._data_source = data_source
            cls._initialized = True

    @classmethod
    def get_data_source(cls) -> AbstractDataSource:
        with cls._lock:
            ds = cls._data_source
            if ds is None:
                raise RuntimeError("数据源未初始化")
            return ds
```

---

## 4. 与历史审计对比

| 问题 | 上次状态 (20:30) | 本次状态 | 变化 |
|------|-----------------|---------|------|
| joinquant get_stock_daily symbol 类型 | P1 存在 | P1 存在 | 无变化 |
| joinquant get_valuation symbol 类型 | P1 存在 | P1 存在 | 无变化 |
| jk2bt get_index_components date | P2 存在 | P2 存在 | 无变化 |
| bigquant Literal 类型缺失 | P3 存在 | P3 存在 | 无变化 |

**结论:** 所有已知问题持续存在，未发现新的 API 契约违背。

---

## 5. 修复建议汇总

| 优先级 | 问题 | 位置 | 建议 |
|--------|------|------|------|
| **P1** | joinquant get_stock_daily symbol 类型 | joinquant_adapter.py | 将 `symbol: str` 改为 `symbol: str \| List[str]` |
| **P1** | joinquant get_valuation symbol 类型 | joinquant_adapter.py | 将 `symbol: str` 改为 `symbol: str \| List[str]` |
| **P2** | jk2bt get_index_components date | jk2bt_data_adapter.py | 将 `date: Optional[str] = None` 改为 `date: str` |
| **P3** | bigquant adjust/freq/level 类型 | bigquant_data_adapter.py | 使用 Literal 类型替代 str |

---

## 6. 测试覆盖

本次审计创建了新的契约测试文件：

**文件:** `tests/contract/test_adapter_type_consistency.py`

包含以下测试类：
- `TestAdapterTypeAnnotations` - 适配器类型注解一致性测试
- `TestFactorRegistryThreadSafety` - 因子注册线程安全测试
- `TestCacheInterfaceConsistency` - 缓存接口一致性测试
- `TestDataSourceContextConsistency` - 数据源上下文一致性测试

---

## 7. 历史审计问题追踪

| 问题编号 | 问题描述 | 首次报告日期 | 状态 |
|---------|---------|------------|------|
| #1 | AbstractDataSource 缺失 get_ah_premium/get_limit_list | 2026-04-27 | ✅ 已修复 |
| #2 | DataLoader.get_stock_daily 忽略 adjust 参数 | 2026-04-27 | ⚠️ 持续存在 |
| #3 | FactorBase 三种数据获取路径混用 | 2026-04-27 | ⚠️ 持续存在 |
| #4 | "未实现"方法返回空容器而非异常 | 2026-04-27 | ⚠️ 持续存在 |
| #5 | compute() 返回类型注解与实际不一致 | 2026-04-27 | ⚠️ 持续存在 |
| #6 | 日期参数名混用 date/end_date | 2026-04-27 | ⚠️ 持续存在 |
| #7 | DataLoader.get_index_components 忽略 date | 2026-04-27 | ⚠️ 持续存在 |
| #8 | DataSourceContext 单例设计冗余 | 2026-04-27 | ⚠️ 持续存在 |
| #9 | 多列因子列名展开规则不透明 | 2026-04-27 | ⚠️ 持续存在 |
| #10 | normalize_date 错误信息不友好 | 2026-04-27 | ⚠️ 持续存在 |
| #11 | safe_divide 死代码分支 | 2026-04-27 | ⚠️ 持续存在 |
| #12 | joinquant symbol 类型注解 | 2026-04-29 | ⚠️ 持续存在 |
| #13 | jk2bt get_index_components date | 2026-04-29 | ⚠️ 持续存在 |
| #14 | bigquant Literal 类型缺失 | 2026-04-29 | ⚠️ 持续存在 |

---

## 8. 建议的修复计划

### 立即修复 (P1)
1. 修正 joinquant_adapter 的 symbol 参数类型注解
2. 这些类型不匹配可能导致静态分析工具误报

### 短期修复 (P2)
1. 修正 jk2bt_data_adapter 的 date 参数
2. 确保接口契约在各实现中一致

### 长期改进 (P3 + 历史问题)
1. 逐步将 bigquant 等适配器的 str 类型替换为 Literal 类型
2. 考虑引入接口合规性测试，在 CI 中自动检测类型注解偏离
3. 统一日期参数命名规范（建议统一使用 end_date/date）

---

**报告生成时间:** 2026-04-30 21:00
**审计方法:** 静态代码审查
**审计工具:** 手动代码审查 + pytest 契约测试
