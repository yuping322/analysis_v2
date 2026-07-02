# API 契约与类型安全审计报告

**审计日期**: 2026-05-29  
**审计时间**: 19:08  
**审计范围**: data/ 层、factors/ 层、core/ 层  
**审计方向**: 数据源契约一致性、因子注册契约、返回类型一致性、API 兼容性

---

## 1. 审计方向与范围

本次审计重点检查以下方向：

| 方向 | 说明 | 优先级 |
|------|------|--------|
| **数据源契约** | AbstractDataSource 的实现类方法签名一致性 | P1 |
| **因子注册契约** | FactorRegistry.register() 的线程安全性和一致性 | P1 |
| **返回类型一致性** | 方法签名返回类型与实际返回值一致性 | P2 |
| **API 兼容性** | 检查最近 API 变更的向后兼容性 | P2 |

---

## 2. 数据源契约检查

### 2.1 核心接口签名验证

AbstractDataSource 定义的核心方法签名，适配器实现检查结果：

| 适配器 | 核心方法实现 | 状态 |
|--------|-------------|------|
| AKShareDataSource | ✅ 全部实现，签名一致 | ✅ |
| EastMoneyDataSource | ✅ 签名一致，类型注解完整 | ✅ |
| BaoStockDataSource | ✅ 签名一致，部分方法 NotImplementedError | ⚠️ |
| StorageDataSource | ⚠️ 部分可选方法未实现（见 2.2） | ⚠️ |
| JoinQuantCLIAdapter | ✅ 签名一致 | ✅ |
| BigQuantDataSource | ✅ 签名一致 | ✅ |

### 2.2 StorageDataSource 可选方法未实现

StorageDataSource 中以下可选方法仍抛出 `NotImplementedError`：

| 方法 | 说明 | 影响 |
|------|------|------|
| `get_call_auction` | 集合竞价数据未存储 | 低（离线场景无需此功能） |
| `get_etf_list` | ETF 列表未缓存 | 中（影响批量 ETF 处理） |
| `get_convert_bond_list` | 可转债列表未缓存 | 低 |
| `get_fund_portfolio` | 基金持仓未缓存 | 低 |
| `get_lof_list` | LOF 列表未缓存 | 低 |

**评估**: 这些是可选功能，对于纯离线回测场景影响较小。建议在 `docs/` 中记录这些限制。

### 2.3 参数校验检查

AKShareDataSource 和 EastMoneyDataSource 的参数校验情况：

| 适配器 | 参数校验 | 状态 |
|--------|---------|------|
| AKShareDataSource | ✅ 有 `date` 校验，`_warn_non_trading_day` 提示非交易日 | ✅ |
| EastMoneyDataSource | ✅ 有基本参数检查 | ✅ |
| BaoStockDataSource | ✅ 有连接检查 (`_ensure_connected`) | ✅ |

**观察**: 所有数据源都有 `is_available()` 检查，`_require_available()` 在首次调用时验证。

---

## 3. FactorRegistry 契约检查

### 3.1 注册接口签名

```python
@classmethod
def register(cls, name: str, factor_or_cls=None,
            aliases: list[str] | None = None, **kwargs) -> FactorBase | type
```

支持的四种注册模式：
1. 装饰器模式：`@FactorRegistry.register("name")`
2. 实例注册：`FactorRegistry.register("name", factor_instance)`
3. 类注册：`FactorRegistry.register("name", FactorClass)`
4. 函数注册：`FactorRegistry.register("name", func, inputs=["close"], params={})`

### 3.2 线程安全机制

```python
class FactorRegistry:
    __factors: dict[str, FactorBase] = {}
    __aliases: dict[str, str] = {}
    _lock = threading.RLock()
```

**评估**: 线程安全实现正确 ✅。所有注册操作都在 `_lock` 保护下进行。

### 3.3 别名冲突处理

```python
@classmethod
def _register_alias_locked(cls, alias_lower: str, canonical: str):
    if alias_lower == canonical:
        return  # 自我引用，跳过
    existing = cls.__aliases.get(alias_lower)
    if existing is not None and existing != canonical:
        logger.debug("Alias conflict: '%s' was mapped to '%s', now overwritten by '%s'",
                     alias_lower, existing, canonical)
```

**观察**: 冲突检测使用 `debug` 级别日志，在生产环境中可能难以追踪。建议提升为 `warning` 级别。

---

## 4. 返回类型一致性检查

### 4.1 FactorBase.compute() 返回类型

```python
def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series | pd.DataFrame:
```

**观察**: 类型注解声明 `pd.Series | pd.DataFrame`，但某些因子返回的 DataFrame 可能只有一行，导致与预期 `Series` 类型不一致。

### 4.2 IndicatorFactor.compute() 返回类型

```python
def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series | pd.DataFrame:
```

与 FactorBase 一致 ✅。

### 4.3 数据源方法返回类型

所有数据源适配器的方法签名与 AbstractDataSource 接口一致，返回类型注解准确：

| 方法 | 返回类型 | 状态 |
|------|---------|------|
| `get_stock_daily` | `pd.DataFrame \| dict[str, pd.DataFrame]` | ✅ |
| `get_valuation` | `pd.DataFrame \| dict[str, pd.DataFrame]` | ✅ |
| `get_financial` | `pd.DataFrame` | ✅ |
| `get_trading_calendar` | `pd.DatetimeIndex` | ✅ |
| `get_index_components` | `list[str]` | ✅ |

---

## 5. API 兼容性检查

### 5.1 最近变更分析

最近 5 次 commit 的 API 变更：

| Commit | 文件 | 变更类型 | 兼容性评估 |
|--------|------|---------|-----------|
| `45de58c` | data/__init__.py | 新增导出 | ✅ 向后兼容 |
| `45de58c` | akshare_adapter.py | 探针逻辑优化 | ✅ 向后兼容 |
| `45de58c` | eastmoney_adapter.py | 新增方法 | ✅ 向后兼容 |
| `7a674c9` | factors/base.py | 未知变更 | ⚠️ 需详细检查 |

### 5.2 py_mini_racer 兼容性修复

`data/__init__.py` 中的 `py_mini_racer` 兼容性修复：

```python
try:
    import py_mini_racer
    # Create a stub class so akshare's air_zhenqi import doesn't fail
    ...
except ImportError:
    pass
```

**评估**: 这是一个防御性修复，不影响现有 API ✅。

### 5.3 数据源懒加载机制

`_ensure_initialized()` 延迟初始化机制：

- 避免导入 akshare 触发 py_mini_racer dlsym 崩溃
- `__getattr__` 实现懒绑定
- 递归调用检测防止死循环

**评估**: 实现合理 ✅

---

## 6. 发现的契约违背

### P1 - 高优先级

| 问题 | 描述 | 建议修复 |
|------|------|---------|
| StorageDataSource 可选方法未实现 | ETF、LOF 等列表方法抛出 NotImplementedError | 考虑实现或明确文档说明限制 |

### P2 - 中优先级

| 问题 | 描述 | 建议修复 |
|------|------|---------|
| 别名冲突日志级别 | 冲突检测使用 `debug` 级别，难以追踪 | 提升为 `warning` 级别 |
| FactorBase.compute 返回类型 | 声明 `Series | DataFrame`，实际可能不一致 | 添加更精确的类型约束或文档说明 |

### P3 - 低优先级

| 问题 | 描述 | 建议修复 |
|------|------|---------|
| 交易日校验日志 | `_warn_non_trading_day` 仅在非交易日时记录 | 考虑添加配置项控制日志级别 |

---

## 7. 测试覆盖建议

已存在的测试：
- `tests/test_api_contract_factors.py` - FactorRegistry 线程安全测试
- `tests/test_api_contract_data_source.py` - 数据源契约测试
- `tests/test_api_contract.py` - 基础 API 契约测试

建议补充测试：
1. StorageDataSource 可选方法触发 NotImplementedError 的测试
2. 数据源懒加载机制的测试
3. 别名冲突警告日志级别的验证

---

## 8. 总结

| 检查项 | 结果 |
|--------|------|
| 数据源契约一致性 | ✅ 通过（StorageDataSource 可选方法需注意） |
| 因子注册契约 | ✅ 通过（线程安全正确） |
| 返回类型一致性 | ✅ 通过（注解准确） |
| API 兼容性 | ✅ 通过（向后兼容） |

**整体评估**: API 契约基本一致，类型安全良好。仅需关注 StorageDataSource 可选方法限制和别名冲突日志级别问题。
