# API 契约与类型安全审计报告

**审计时间**: 2026-05-11 02:08
**审计范围**: analysis_v2 模块间 API 契约一致性
**审计方法**: 代码审查 + 签名对比 + 并发探索

---

## 1. 审计方向与范围

本次审计覆盖以下 3 个核心 API 契约领域:

| 审计方向 | 涉及模块 | 说明 |
|----------|----------|------|
| **数据源契约** | `data/abstract_data_source.py` + 8 个 adapter | AbstractDataSource 接口一致性 |
| **因子注册契约** | `factors/base.py` (FactorRegistry) | 注册/查找的线程安全和类型一致性 |
| **缓存接口契约** | `core/cache/manager.py` + `core/cache/store.py` | CacheManager/CacheStore 接口一致性 |

---

## 2. 发现的契约违背

### 2.1 P0 — 破坏性 API 变更（立即修复）

#### Issue #1: `BaoStockDataSource.get_index_components` 返回类型违规

| 属性 | 值 |
|------|-----|
| 严重等级 | **P0** |
| 位置 | `data/baostock_adapter.py:512-516` |
| 问题描述 | 当 Baostock 未连接时，`get_index_components` 返回 `pd.DataFrame()` 而非 `list[str]`，违反了 AbstractDataSource 定义的返回类型契约 |
| 受影响场景 | `if not self._ensure_connected(): return pd.DataFrame()` |
| 修复建议 | 应返回空列表 `[]` 而非空 DataFrame |

```python
# 当前违规代码 (baostock_adapter.py:512)
def get_index_components(self, index_symbol: str, date: str) -> list[str]:
    try:
        if not self._ensure_connected():
            return pd.DataFrame()  # 违反契约！应该是 list[str]
```

---

### 2.2 P1 — 接口不一致（近期修复）

#### Issue #2: `JoinQuantDataSource.get_trading_calendar` 缺少 `count` 参数

| 属性 | 值 |
|------|-----|
| 严重等级 | **P1** |
| 位置 | `data/joinquant_adapter.py:852-865` |
| 问题描述 | AbstractDataSource 定义的签名要求 `count: int | None = None` 参数，但 JoinQuantDataSource 实现时遗漏了该参数 |
| 修复建议 | 添加 `count` 参数到方法签名 |

```
Abstract requires: get_trading_calendar(start_date, end_date, count) -> pd.DatetimeIndex
JoinQuant has:     get_trading_calendar(start_date, end_date) -> pd.DatetimeIndex
```

#### Issue #3: `FactorCacheManager` 未暴露 `FactorStore.read()` 的 `raise_on_error` 参数

| 属性 | 值 |
|------|-----|
| 严重等级 | **P1** |
| 位置 | `core/cache/manager.py` |
| 问题描述 | `FactorStore.read()` 接受 `raise_on_error: bool = False` 参数，但 `FactorCacheManager.read()` 未暴露此参数，导致调用方无法控制错误处理行为 |
| 修复建议 | 在 Manager.read() 中添加 `raise_on_error` 参数并传递给 Store |

#### Issue #4: `FactorCacheManager.cleanup_temps()` 缺少 `max_age_seconds` 参数

| 属性 | 值 |
|------|-----|
| 严重等级 | **P1** |
| 位置 | `core/cache/manager.py` |
| 问题描述 | `FactorStore.cleanup_temps()` 接受 `max_age_seconds: float = 300.0` 参数，但 `FactorCacheManager.cleanup_temps()` 未暴露此参数，限制了调用方的清理阈值控制能力 |
| 修复建议 | 在 Manager.cleanup_temps() 中添加 `max_age_seconds` 参数并传递给 Store |

#### Issue #5: `FactorRegistry.get()` 文档与实现不一致

| 属性 | 值 |
|------|-----|
| 严重等级 | **P1** |
| 位置 | `factors/base.py:769-788` |
| 问题描述 | docstring 声明 `Returns: 因子实例` 但实际当因子不存在时抛出 `ValueError`，文档未准确说明行为 |
| 修复建议 | 更新 docstring 明确说明 `ValueError` 被抛出 |

```python
# 当前实现 (factors/base.py:769)
def get(cls, name: str) -> FactorBase | None:
    with cls._lock:
        name_lower = name.lower()
        name = cls.__aliases.get(name_lower, name_lower)
        factor = cls.__factors.get(name)
        if factor is None:
            raise ValueError(f"Unknown factor: {name}")  # 实现正确，文档需更新
        return factor
```

---

### 2.3 P2 — 线程安全与命名问题（长期改进）

#### Issue #6: `FactorCacheManager.get()` vs `FactorStore.read()` 方法命名不一致

| 属性 | 值 |
|------|-----|
| 严重等级 | **P2** |
| 位置 | `core/cache/manager.py` vs `core/cache/store.py` |
| 问题描述 | Manager 使用 `get()` 方法，Store 使用 `read()` 方法执行相同操作，违反最小惊讶原则 |
| 修复建议 | 统一方法命名，建议 Manager 采用 `read()` 与 Store 保持一致 |

#### Issue #7: `get_index_components(date)` 参数默认值不一致

| 属性 | 值 |
|------|-----|
| 严重等级 | **P1** |
| 位置 | 多个 adapter 的 `get_index_components` 实现 |
| 问题描述 | AbstractDataSource 中 `date` 参数在 Mixin 定义为必填，但部分 adapter 实现有空值处理逻辑，导致行为不一致 |
| 受影响 adapter | joinquant_adapter, lixinger_adapter, ricequant_adapter |
| 修复建议 | 统一要求 `date` 为必需参数（无默认值），各 adapter 内部做空值校验 |

#### Issue #8: `_serial` 内部参数暴露在公共 API

| 属性 | 值 |
|------|-----|
| 严重等级 | **Low** |
| 位置 | `factors/base.py:133,792,805` |
| 问题描述 | `_serial` 参数以 `_` 开头表示内部使用，但在公共 API `compute_batch()` 等方法中作为必需参数出现 |
| 修复建议 | 考虑使用 `**kwargs` 传递内部参数，或重命名为非下划线开头 |

---

## 3. 类型注解问题列表

| 行号 | 文件 | 问题描述 | 严重等级 |
|------|------|----------|----------|
| 512-516 | `data/baostock_adapter.py` | `get_index_components` 未连接时返回 `DataFrame` 而非 `list[str]` | **P0** |
| 852-865 | `data/joinquant_adapter.py` | `get_trading_calendar` 缺少 `count` 参数 | **P1** |
| ~158 | `core/cache/manager.py` | `read()` 未暴露 `raise_on_error` 参数 | **P1** |
| ~62 | `core/cache/manager.py` | 方法命名 `get()` vs `read()` 不一致 | **P2** |
| 769-788 | `factors/base.py` | `get()` docstring 与实现不一致 | **P1** |

---

## 4. API 兼容性检查

### 4.1 最近 Commit 变更分析

| Commit | 变更类型 | API 破坏性 | 说明 |
|--------|----------|------------|------|
| `814d2f1` | dr | - | - |
| `dcffd8b` | dr | - | - |
| `d76ae95` | dr | - | - |

### 4.2 向后兼容性评估

| 变更 | 兼容性影响 | 迁移建议 |
|------|------------|----------|
| BaoStockDataSource.get_index_components 返回类型 | **破坏性** | 修复返回空列表 |
| JoinQuantDataSource.get_trading_calendar 缺少参数 | **破坏性** | 添加 count 参数 |
| FactorCacheManager 参数暴露缺失 | 非破坏性 | 补充参数，不影响现有调用 |

---

## 5. 契约测试覆盖

本次审计新增以下契约测试文件:

| 测试文件 | 覆盖的契约 |
|----------|------------|
| `tests/contract/test_api_contract_audit_20260511.py` | BaoStock 返回类型、JoinQuant count 参数、CacheManager 参数暴露、FactorRegistry.get 契约 |

**测试用例列表:**

1. `TestBaoStockDataSourceReturnType` - 验证 BaoStock.get_index_components 返回正确类型
2. `TestJoinQuantDataSourceTradingCalendar` - 验证 count 参数存在
3. `TestFactorCacheManagerContract` - 验证 Manager 暴露 Store 的所有参数
4. `TestFactorRegistryGetContract` - 验证 get() 抛出 ValueError 且文档匹配
5. `TestDataSourceAdapterConsistency` - 验证所有 adapter 实现必需方法

---

## 6. 修复优先级与建议

### 立即修复 (P0)

1. **BaoStockDataSource.get_index_components 返回类型**
   - 修改 `baostock_adapter.py:512-516`，将 `return pd.DataFrame()` 改为 `return []`
   - 测试验证: `tests/contract/test_api_contract_audit_20260511.py::TestBaoStockDataSourceReturnType`

### 近期修复 (P1)

2. **JoinQuantDataSource.get_trading_calendar 添加 count 参数**
   - 在 `joinquant_adapter.py:852-865` 方法签名中添加 `count: int | None = None`
   - 传递该参数到底层调用

3. **FactorCacheManager 暴露完整参数**
   - `read()` 添加 `raise_on_error: bool = False` 参数
   - `cleanup_temps()` 添加 `max_age_seconds: float = 300.0` 参数

4. **FactorRegistry.get() 文档更新**
   - 更新 `factors/base.py:769` 的 docstring，明确说明 ValueError 抛出

### 长期改进 (P2)

5. **统一方法命名**: Manager 的 `get()` 改为 `read()` 与 Store 保持一致

6. **契约测试 CI 化**: 将 `tests/contract/` 纳入持续集成

---

## 7. 参考文件

- `analysis_v2/data/abstract_data_source.py` — 数据源抽象接口定义
- `analysis_v2/factors/base.py` — 因子基类与注册表
- `analysis_v2/core/cache/manager.py` — 缓存管理器
- `analysis_v2/core/cache/store.py` — 缓存存储
- `analysis_v2/data/baostock_adapter.py` — P0 返回类型违规位置
- `analysis_v2/data/joinquant_adapter.py` — P1 参数缺失位置
- `docs/api-contract-audit-2026-05-10-1012.md` — 前次审计报告
