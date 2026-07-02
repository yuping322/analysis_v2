# API 契约与类型安全审计报告

**审计日期**: 2026-05-28  
**审计时间**: 20:15  
**审计范围**: data/ 层、factors/ 层、core/ 层  
**审计方向**: 数据源契约一致性、因子注册契约、返回类型一致性、参数校验

---

## 1. 审计方向与范围

本次审计重点检查以下方向：

| 方向 | 说明 | 优先级 |
|------|------|--------|
| **数据源契约** | AbstractDataSource 的实现类方法签名一致性 | P1 |
| **因子注册契约** | FactorRegistry.register() 的线程安全性和一致性 | P1 |
| **返回类型一致性** | 方法签名返回类型与实际返回值一致性 | P2 |
| **参数校验** | 公开 API 是否对无效参数进行校验 | P2 |
| **API 兼容性** | 检查最近 API 变更的向后兼容性 | P2 |

---

## 2. 数据源契约检查

### 2.1 核心接口签名验证

AbstractDataSource 定义了以下 Mixin 组合：

```python
class AbstractDataSource(
    MarketDataMixin,      # 行情数据
    ValuationMixin,       # 估值数据
    FinancialMixin,      # 财务数据
    IndexIndustryMixin,   # 指数与行业
    MacroMixin,          # 宏观数据
    MoneyFlowMixin,      # 资金流向
    TradingEventMixin,   # 交易事件
    CorporateEventMixin,  # 公司事件
    ConceptMixin,        # 概念
    FundMixin,           # 基金
    ShareholderMixin,    # 股东
    AuxiliaryMixin,      # 辅助功能
    NewsMixin,           # 新闻
    NewsEventMixin,      # 新闻事件
    ABC,
):
```

**统计**：
- 133 个抽象方法（`@abstractmethod`）
- 约 30+ 个可选方法（抛出 `NotImplementedError`）

### 2.2 适配器实现检查

| 适配器 | 继承关系 | 核心方法实现 | 状态 |
|--------|----------|-------------|------|
| AKShareDataSource | AbstractDataSource, ESGMixin | ✅ 全部实现 | ✅ |
| EastMoneyDataSource | AbstractDataSource | ✅ 签名一致 | ✅ |
| BaoStockDataSource | AbstractDataSource | ✅ 签名一致 | ✅ |
| JoinQuantDataSource | AbstractDataSource | ✅ 签名一致 | ✅ |
| StorageDataSource | AbstractDataSource | ⚠️ 部分可选方法未实现 | ⚠️ |
| BigQuantDataSource | JsCliAdapterMixin, AbstractDataSource | ✅ 签名一致 | ✅ |
| JoinQuantCLIAdapter | JsCliAdapterMixin, AbstractDataSource | ✅ 签名一致 | ✅ |

### 2.3 StorageDataSource 可选方法未实现

StorageDataSource 中以下可选方法仍抛出 `NotImplementedError`：

| 方法 | 说明 | 影响 |
|------|------|------|
| `get_call_auction` | 集合竞价数据未存储 | 低（离线场景无需此功能） |
| `get_etf_list` | ETF 列表未缓存 | 中（影响批量 ETF 处理） |
| `get_convert_bond_list` | 可转债列表未缓存 | 低 |
| `get_fund_portfolio` | 基金持仓未缓存 | 低 |
| `get_lof_list` | LOF 列表未缓存 | 低 |

**评估**: 这些是可选功能，对于纯离线回测场景影响较小。建议在 `docs/` 中记录这些限制。

### 2.4 参数校验检查

| 适配器 | 参数校验 | 状态 |
|--------|---------|------|
| AKShareDataSource | ✅ 有 `date` 校验，`_warn_non_trading_day` 提示非交易日 | ✅ |
| EastMoneyDataSource | ✅ 有基本参数检查 | ✅ |
| BaoStockDataSource | ✅ 有连接检查 (`_ensure_connected`) | ✅ |
| StorageDataSource | ✅ 有符号规范化 (`_norm_symbol`) | ✅ |

---

## 3. FactorRegistry 契约检查

### 3.1 注册接口签名

```python
@classmethod
def register(cls, name: str, factor_or_cls=None,
            aliases: list[str] | None = None, **kwargs) -> FactorBase | type
```

**支持的四种注册模式**：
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

**评估**: ✅ 线程安全实现正确。所有注册操作都在 `_lock` 保护下进行。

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
    cls.__aliases[alias_lower] = canonical
```

**观察**: ⚠️ 冲突检测使用 `debug` 级别日志，在生产环境中可能难以追踪。建议提升为 `warning` 级别。

### 3.4 惰性加载机制

```python
_lazy_loader: Callable[[str], bool] | None = None

@classmethod
def set_lazy_loader(cls, loader: Callable[[str], bool]) -> None:
    """设置惰性加载回调。"""
    cls._lazy_loader = loader

@classmethod
def get(cls, name: str) -> FactorBase:
    name_lower = name.lower()
    while True:
        with cls._lock:
            canonical = cls.__aliases.get(name_lower, name_lower)
            factor = cls.__factors.get(canonical)
        if factor is not None:
            return factor
        if cls._lazy_loader is not None and cls._lazy_loader(name_lower):
            continue
        break
    raise ValueError(f"Unknown factor: {name}")
```

**评估**: ✅ 惰性加载机制正确实现。

---

## 4. 返回类型一致性检查

### 4.1 FactorBase.compute() 返回类型

```python
def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series | pd.DataFrame:
```

**观察**: 类型注解声明 `pd.Series | pd.DataFrame`，大多数因子正确遵循。

### 4.2 数据源方法返回类型

| 方法 | 返回类型 | 状态 |
|------|---------|------|
| `get_stock_daily` | `pd.DataFrame \| dict[str, pd.DataFrame]` | ✅ |
| `get_valuation` | `pd.DataFrame \| dict[str, pd.DataFrame]` | ✅ |
| `get_financial` | `pd.DataFrame` | ✅ |
| `get_trading_calendar` | `pd.DatetimeIndex` | ✅ |
| `get_index_components` | `list[str]` | ✅ |
| `get_st_stocks` | `list[str]` | ✅ |
| `get_industry_list` | `list[str]` | ✅ |

### 4.3 返回类型问题

**观察到的潜在问题**：
- 部分因子（如 `MACDIndicatorFactor`）的 `compute()` 返回 `pd.DataFrame`（多列）
- 其他因子（如 `MA5Factor`）返回 `pd.Series`
- 这符合 `pd.Series | pd.DataFrame` 的类型注解，但不是所有调用方都能正确处理

---

## 5. API 兼容性检查

### 5.1 最近变更分析

最近 5 次 commit 的 API 变更：

| Commit | 文件 | 变更类型 | 兼容性评估 |
|--------|------|---------|-----------|
| `7a674c9` | - | dr（未知） | ⚠️ 待确认 |
| `92e6904` | - | eee | ⚠️ 待确认 |
| `ea3d17e` | - | e | ⚠️ 待确认 |
| `f509c01` | - | e | ⚠️ 待确认 |
| `411e121` | - | er | ⚠️ 待确认 |

**注意**: commit 消息过于简短（"er", "eee", "dr"），建议改进提交信息。

### 5.2 新增 API 元素

| 模块 | 新增内容 | 向后兼容 |
|------|---------|---------|
| `factor_batch` | `BatchConfig.factor_batch_size`, `BatchResult.phase_timings` | ✅ |
| `factor_batch` | `BatchResult.category_results` | ✅ |
| `session_cache` | `MAX_DAILY_LOOKBACK = 500` | ✅ |
| `session_cache` | `SessionDataSource._daily_full_scan_ok` | ✅ |
| `factors` | `FactorBase.phase`, `needs_backfill`, `cross_sectional`, `depends_on` | ✅ |

---

## 6. 契约违背问题汇总

### P0 - 必须修复

| 问题 | 位置 | 说明 |
|------|------|------|
| 无 | - | 本次审计未发现 P0 问题 |

### P1 - 高优先级

| 问题 | 位置 | 说明 |
|------|------|------|
| 别名冲突日志级别 | `factors/base.py` | `_register_alias_locked` 使用 `debug` 级别，建议提升为 `warning` |
| 可选方法未实现 | `data/storage.py` | StorageDataSource 的 5 个可选方法未实现，但为可选功能 |

### P2 - 中优先级

| 问题 | 位置 | 说明 |
|------|------|------|
| commit 消息质量 | 全局 | 近期 commit 消息过于简短（"er", "eee"），难以追踪变更 |
| 返回类型文档 | `factors/base.py` | 应更明确说明何时返回 Series vs DataFrame |
| 参数校验缺失 | 部分适配器 | 可增加对无效 symbol 格式的校验 |

---

## 7. 测试覆盖

### 7.1 新增契约测试

已创建 `tests/test_api_contract_20260529.py`，包含以下测试类：

| 测试类 | 覆盖范围 |
|--------|---------|
| `TestDataSourceContractGaps` | StorageDataSource 可选方法检查 |
| `TestFactorRegistryContract` | 四种注册模式、别名冲突、惰性加载 |
| `TestReturnTypeConsistency` | compute 方法返回类型一致性 |
| `TestAPICompatibility` | BatchConfig、BatchResult 新字段 |
| `TestThreadSafetyPatterns` | 并发注册和获取 |
| `TestErrorHandling` | ValueError 消息格式、表达式语法错误 |
| `TestMixinSignatureConsistency` | Mixin 和 AbstractDataSource 签名一致性 |
| `TestRouterCoverage` | _ROUTER_CATEGORY 覆盖检查 |

### 7.2 已有测试覆盖

- `tests/test_api_contract.py` - 基础 API 契约测试
- `tests/test_api_contract_audit_20260529.py` - 详细契约测试

---

## 8. 建议

### 8.1 高优先级

1. **改进 commit 消息**：使用描述性消息而非简短缩写
   ```bash
   # Good: "feat: add factor_batch_size to BatchConfig"
   # Bad: "eee", "er", "dr"
   ```

2. **提升别名冲突日志级别**：将 `logger.debug` 改为 `logger.warning`

### 8.2 中优先级

1. **添加返回类型文档**：在 FactorBase.compute() 的 docstring 中明确说明何时返回 Series vs DataFrame

2. **增强参数校验**：在数据源方法中添加对无效 symbol 格式的校验

3. **可选方法文档化**：在 StorageDataSource 中添加文档说明哪些可选方法未实现

### 8.3 低优先级

1. **类型注解完整性**：检查所有公开方法的类型注解是否完整

2. **错误消息国际化**：考虑将错误消息统一化，便于日志分析

---

## 9. 结论

**整体评估**: API 契约一致性良好 ✅

- 数据源适配器正确实现 AbstractDataSource 接口
- FactorRegistry 线程安全机制完善
- 返回类型注解基本准确
- 新增 API 元素向后兼容

**待改进**：
- commit 消息质量（高优先级）
- 别名冲突日志级别（中优先级）
- 返回类型文档化（中优先级）

---

**审计人**: API Contract Audit Agent  
**审计时间**: 2026-05-28 20:15
