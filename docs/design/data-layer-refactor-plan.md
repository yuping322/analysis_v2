# data + data_download 重构方案
> **状态**: 活跃 | **类别**: 架构 | **更新**: 2026-07-02

> 文档状态: `2026-05-22` | 消除冗余，schema 驱动 handler，精简至必要逻辑

---

## 0. 现状审计

### 0.1 两个模块的职责

| 模块 | 文件数 | 行数 | 定位 |
|------|--------|------|------|
| `data/` | 24 | ~41,000 | 数据源抽象层：统一接口，多源路由，适配器 |
| `data_download/` | 6 | ~4,500 | 下载持久化层：调用 data/层获取数据，标准化后落盘 |

### 0.2 依赖关系

```
data_download/fetcher.py ──► DataSourceContext.get_data_source()
                                  │
                                  ▼
                          data/router.py (AutoDataSource)
                                  │
                                  ▼
                          data/*_adapter.py (AKShare, EastMoney, ...)
                                  │
                          data/storage.py (StorageDataSource, read-through cache)
                                  │
                          data/session_cache.py (SessionDataSource, in-memory)
```

### 0.3 核心冗余点

| # | 冗余项 | 位置 | 行数 | 严重度 |
|---|--------|------|------|--------|
| 1 | Handler 代理到 `_fetch_and_store` | `fetcher.py:1008-1931` | ~25 个 handler, ~200 行 | 高 |
| 2 | 日期循环 handler 模式重复 | `fetcher.py:1090-1264` | 5 个 handler, ~200 行 | 高 |
| 3 | `_API_METHODS` 与 router `__getattr__` 双写 | `data/__init__.py:262-333` | 70 行 | 中 |
| 4 | 列名映射分散在 Adapter + Normalizer | `normalizers.py` + 各 adapter | ~500 行 | 中 |
| 5 | `fetcher.py` 单文件过大 | `fetcher.py` | 2943 行 | 中 |

---

## 1. Phase 1: 消除 Handler 冗余

### 1.1 问题

`_auto_handler` (fetcher.py:1985) 已经能将 schema 的 `provider_method` 自动转换为 handler，但以下场景无法覆盖：

- `get_financial(s, "income", period="quarterly")` — 有额外位置参数
- `get_dividend(s)` — 不需要 start_date/end_date
- `get_block_deal(None, ...)` — symbols=None 场景

导致 **25 个 handler 手动写了几乎和 auto-handler 一样的代码**。

### 1.2 方案

给 `CacheTable` 增加字段，让 schema 驱动 handler：

```python
# core/schemas/base.py
@dataclass(frozen=True)
class CacheTable:
    # ... 现有字段 ...
    provider_method: str | None = None
    provider_method_args: tuple = ()       # 额外位置参数
    provider_method_kwargs: dict = field(default_factory=dict)  # 额外关键字参数
    symbols_mode: str = "per_symbol"       # "per_symbol" | "none" | "batch"
    handler_type: Literal["standard", "date_loop", "custom"] = "standard"
    handler_config: dict = field(default_factory=dict)
```

更新各表的 schema 定义（示例）：

```python
# quarterly.py
CacheTable(
    name="financial_income",
    provider_method="get_financial",
    provider_method_args=("income",),      # ← 新增
    provider_method_kwargs={"period": "quarterly"},
    ...
)
CacheTable(
    name="financial_balance",
    provider_method="get_financial",
    provider_method_args=("balance",),
    provider_method_kwargs={"period": "quarterly"},
    ...
)
```

```python
# meta.py
CacheTable(
    name="dividend",
    provider_method="get_dividend",
    provider_method_kwargs={"start_date": None, "end_date": None},  # 不传日期
    ...
)
```

增强 `_auto_handler`：

```python
def _auto_handler(self, table_name: str) -> TableHandler | None:
    schema_def = get_table_schema(table_name)
    method_name = schema_def.provider_method
    extra_args = schema_def.provider_method_args
    extra_kwargs = schema_def.provider_method_kwargs
    symbols_mode = schema_def.symbols_mode

    def handler(_, ctx: FetchContext) -> int:
        if self._should_skip(table_name, ctx):
            return 0
        kwargs = {**extra_kwargs}
        if "start_date" not in extra_kwargs and ctx.start_date_str:
            kwargs["start_date"] = ctx.start_date_str
        if "end_date" not in extra_kwargs and ctx.end_date_str:
            kwargs["end_date"] = ctx.end_date_str

        if symbols_mode == "none":
            raw = method(*extra_args, **kwargs)
            df = self._normalizer.normalize(table_name, raw)
            self._upsert_write(table_name, df)
            return len(df) if not df.empty else 0

        if symbols_mode == "batch":
            raw = method(ctx.symbols, *extra_args, **kwargs)
            # ... handle dict/df return ...

        return self._fetch_and_store(
            table_name,
            lambda s, sd, ed: method(s, *extra_args, **kwargs),
            ctx.symbols,
            start_date=ctx.start_date_str,
            end_date=ctx.end_date_str,
        )
    return handler
```

### 1.3 可删除的 handler 列表

以下 handler 可以直接删除（schema 配置后 auto_handler 自动覆盖）：

| 表名 | 行号 | 模式 |
|------|------|------|
| `money_flow` | 579 | `_fetch_and_store` 代理 |
| `finance_indicators` | 1008 | `_fetch_and_store` 代理 |
| `financial_income` | 1020 | `_fetch_and_store` 代理 |
| `financial_balance` | 1028 | `_fetch_and_store` 代理 |
| `financial_cashflow` | 1036 | `_fetch_and_store` 代理 |
| `dividend` | 1044 | `_fetch_and_store` 代理 |
| `shareholder` | 1054 | `_fetch_and_store` 代理 |
| `analyst_forecast` | 1066 | `_fetch_and_store` 代理 |
| `margin_trading` | 1078 | `_fetch_and_store` 代理 |
| `block_trade` | 1305 | `_fetch_and_store` 代理(symbols=None) |
| `equity_pledge` | 1516 | `_fetch_and_store` 代理 |
| `restricted_release` | 1526 | `_fetch_and_store` 代理 |
| `goodwill` | 1538 | `_fetch_and_store` 代理 |
| `repurchase` | 1548 | `_fetch_and_store` 代理(symbols=None) |
| `performance_forecast` | 1560 | `_fetch_and_store` 代理 |
| `performance_express` | 1572 | `_fetch_and_store` 代理 |
| `institutional_research` | 1584 | `_fetch_and_store` 代理(symbols=None) |
| `name_history` | 1684 | `_fetch_and_store` 代理 |
| `top_shareholders` | 1718 | `_fetch_and_store` 代理 |
| `institution_holdings` | 1728 | `_fetch_and_store` 代理 |
| `shareholder_changes` | 1800 | `_fetch_and_store` 代理 |
| `stock_news` | 1839 | `_fetch_and_store` 代理 |
| `analyst_report` | 1923 | `_fetch_and_store` 代理 |
| `stock_announcement` | 1931 | `_fetch_and_store` 代理 |
| `etf_list` | 1266 | 直接 fetch |
| `lof_list` | 1279 | 直接 fetch |
| `convert_bond_list` | 1292 | 直接 fetch |
| `ah_premium` | 1740 | 直接 fetch |
| `st_history` | 1690 | 直接 fetch |

**预计删除 ~350 行。**

### 1.4 保留的自定义 handler

以下 handler 包含复杂业务逻辑，继续保留自定义实现：

| 表名 | 行号 | 原因 |
|------|------|------|
| `stock_daily` | 410 | 3 种复权类型，adj 列注入 |
| `stock_valuation` | 500 | dict 展平 + single-day filter |
| `index_daily` | 527 | 循环 INDICES + count 参数 |
| `index_components` | 551 | list→DataFrame 转换 |
| `north_money` | 595 | 南向北向合并逻辑 |
| `north_holdings` | 645 | 兼容性检查与警告 |
| `industry` | 701 | industry→industry_l1 列重命名 |
| `stock_info` | 714 | dict→DataFrame 组装 |
| `trading_calendar` | 735 | DatetimeIndex→DataFrame 转换 |
| `bond_yield` | 747 | 缺失列补 NaN |
| `macro_indicator` | 772 | indicator 列注入 + value 列发现 |
| `concept_list` | 1600 | cascade: 先取概念列表，再取成员 |
| `concept_member` | 1639 | 依赖 concept_list 已加载 |
| `news_sentiment_daily` | 1969 | 独立 pipeline 调用 |

这些 handler 以后再逐个检查能否通过 `handler_config` 字段统一。

---

## 2. Phase 2: 统一日期循环 Handler

### 2.1 问题

以下 5 个 handler 共享同一模式：

```
1. 获取交易日历
2. 按日期范围过滤
3. 检查哪些日期已缓存（force 模式下跳过）
4. 逐日调用 data source 方法
5. normalize → upsert_write
```

- `limit_data` (1090) — ThreadPoolExecutor 并发
- `limit_up_pool` (1154) — 串行
- `limit_down_pool` (1191) — 串行
- `call_auction` (1228) — 日期+symbol 双层循环
- `dragon_tiger` (1354) — ThreadPoolExecutor 并发
- `block_deal_summary` (1315) — 串行

### 2.2 方案

抽取通用方法 `_fetch_per_date`：

```python
def _fetch_per_date(
    self,
    table_name: str,
    fetch_fn: Callable[[str], pd.DataFrame | None],  # date_str → DataFrame
    ctx: FetchContext,
    max_workers: int = 1,
) -> int:
    """通用日期循环 handler。
    
    Args:
        table_name: 目标表名
        fetch_fn: 给定 date_str，返回原始 DataFrame
        ctx: 下载上下文
        max_workers: >1 时 ThreadPoolExecutor 并发
    """
    calendar = self._ds.get_trading_calendar()
    if calendar is None or len(calendar) == 0:
        logger.warning("  %s: no trading calendar", table_name)
        return 0
    
    if ctx.is_single_day:
        dates = [pd.Timestamp(ctx.end_date_str)]
    else:
        start_ts = pd.Timestamp(ctx.start_date) if ctx.start_date else pd.Timestamp.min
        end_ts = pd.Timestamp(ctx.end_date_str)
        dates = [d for d in calendar if start_ts <= d <= end_ts]
    
    date_strs = []
    for dt in sorted(dates, reverse=True):
        ds = dt.strftime("%Y-%m-%d")
        if not ctx.force and self._manager.has_partition(table_name, ds):
            continue
        date_strs.append(ds)
    
    if not date_strs:
        logger.info("  %s: all %d dates already cached", table_name, len(dates))
        return 0
    
    if max_workers > 1 and len(date_strs) > 1:
        return self._fetch_per_date_concurrent(table_name, fetch_fn, date_strs)
    
    total = 0
    for ds in date_strs:
        try:
            raw = fetch_fn(ds)
            if raw is not None and not raw.empty:
                df = self._normalizer.normalize(table_name, raw, {"date": ds})
                self._upsert_write(table_name, df)
                total += len(df)
        except Exception as e:
            logger.debug("  %s %s: %s", table_name, ds, e)
    
    if total:
        logger.info("  %s: stored %d rows (%d dates)", table_name, total, len(date_strs))
    return total
```

`_get_handler` 中，`handler_type="date_loop"` 时自动使用此模式：

```python
def _get_handler(self, table_name: str) -> TableHandler | None:
    schema = get_table_schema(table_name)
    if schema.handler_type == "date_loop":
        method = getattr(self._ds, schema.provider_method)
        def handler(_, ctx):
            return self._fetch_per_date(
                table_name,
                lambda ds: method(ds),
                ctx,
                max_workers=schema.handler_config.get("max_workers", 1),
            )
        return handler
    # ... fallback to registered, then auto ...
```

### 2.3 可替换的 handler

| 表名 | 替换后 handler |
|------|---------------|
| `limit_up_pool` | `handler_type="date_loop"`, `provider_method="get_limit_up_pool"` |
| `limit_down_pool` | `handler_type="date_loop"`, `provider_method="get_limit_down_pool"` |
| `limit_data` | `handler_type="date_loop"`, `provider_method="get_limit_list"`, `max_workers=8` |
| `dragon_tiger` | `handler_type="date_loop"`, `provider_method="get_dragon_tiger_list"`, `max_workers=8` |
| `block_deal_summary` | `handler_type="date_loop"`, `provider_method="get_block_deal_summary"` |

`call_auction` 含双层循环（date + symbol），暂时保留自定义。

**预计删除 ~250 行。**

---

## 3. Phase 3: 消除 `_API_METHODS` 硬编码

### 3.1 问题

`data/__init__.py` 维护了一个 70 行的 `_API_METHODS` 列表：

```python
# data/__init__.py:262-333
_API_METHODS = [
    "get_stock_daily",
    "get_stock_minute",
    ...
]
```

而 `data/router.py` 的 `_ROUTER_CATEGORY` 已经完整定义了所有方法名及其元数据。新增数据源方法时需要同步两处。

### 3.2 方案

```python
# data/__init__.py — 改为动态发现
def __getattr__(name: str):
    if name in _ADAPTER_CLASSES:
        import importlib
        module = importlib.import_module(f".{_ADAPTER_CLASSES[name]}", __package__)
        return getattr(module, name)
    _ensure_initialized()
    ds = DataSourceContext.get_data_source()
    if ds is not None and hasattr(ds, name):
        return getattr(ds, name)        # ← 直接委托，无需白名单
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
```

`_API_METHODS` 列表可完全删除。`__all__` 中的方法名从 `_ROUTER_CATEGORY` 动态导出：

```python
# 延迟导入避免循环依赖
def _get_router_methods():
    from .router import _ROUTER_CATEGORY
    return list(_ROUTER_CATEGORY.keys())

__all__ = [
    "AbstractDataSource",
    "DataSourceContext",
    ...
] + _get_router_methods()
```

**预计删除 ~70 行。**

---

## 4. Phase 4: 统一列名映射

### 4.1 问题

列名映射分散在三个层面：

```
Adapter 层:  core/field_mapping (各 adapter 内部调用)
Normalizer 层: normalizers.py/_CHINESE_COL_MAP (400+ 条目)
Store 层:     core/store/normalize.py normalize_for_storage()
```

职责重叠：adapter 应该输出标准化列名，normalizer 不该再做 adapter 级别的转换。

### 4.2 方案

1. **adapter 负责输出英文列名**：adapter 在返回数据前统一调用 `core/field_mapping` 转换列名
2. **normalizer 只做存储级标准化**：
   - DatetimeIndex → date 列
   - 类型转换（date, float64, Int64, bool, string）
   - symbol 标准化 (`_to_storage_symbol`)
   - 主键去重
   - `normalize_for_storage()` 最终处理
3. **normalizer 的 `_CHINESE_COL_MAP` 移入 `core/field_mapping`**：合并为一个统一映射表

改动顺序：
1. 将 `_CHINESE_COL_MAP` 合并到 `core/field_mapping`
2. 确保所有 adapter 在返回前调用 `normalize_columns(df, table_name)`
3. 从 `DataNormalizer.normalize()` 中移除 `_CHINESE_COL_MAP`
4. `DataNormalizer` 重命名为 `StorageNormalizer`，只做格式转换

### 4.3 当前 normalize 流水线

```
normalize() 当前 12 步 (normalizers.py:80-200):
 1. DatetimeIndex → date 列
 2. 中文列名 → 英文                  ← 移至 core/field_mapping
 3. Adapter alias (ts_code→symbol等)  ← 移至 core/field_mapping
 4. 丢弃内部列 (__index_level_0__)
 5. 日期列自动重命名
 6. 表特定转换 (limit_data, etf_list 等)
 7. Context 注入 (补 symbol 等)
 8. 财务 report_type 映射
 9. Type casting
10. Symbol 标准化
11. 按 PK 去重
12. normalize_for_storage()

重构后 (5 步):
 1. DatetimeIndex → date 列
 2. 表特定转换 (limit_data, etf_list 等)
 3. Context 注入
 4. Type casting + Symbol 标准化 + PK 去重
 5. normalize_for_storage()
```

---

## 5. Phase 5: 拆分 `fetcher.py`

### 5.1 问题

`fetcher.py` 2943 行单文件包含：handler 注册、并发下载、增量更新、完整性校验、clean/migrate 维护逻辑。

### 5.2 新结构

```
data_download/
├── __init__.py               # 公开 DataFetcher
├── fetcher/
│   ├── __init__.py           # 导出 DataFetcher (import from engine)
│   ├── engine.py             # DataFetcher 类 + fetch()/auto_update()
│   ├── handlers.py           # 保留的自定义 handler (~14 个)
│   ├── concurrent.py         # _fetch_and_store, _fetch_and_store_concurrent, _fetch_per_date
│   └── maintenance.py        # verify_completeness, fill_gaps, clean, migrate
├── normalizers.py            # 精简后的 StorageNormalizer
├── plans.py                  # 不变
├── downloader.py             # 不变
├── config.py                 # 不变
├── cli.py                    # 不变
```

### 5.3 各行数估算

| 文件 | 行数 | 内容 |
|------|------|------|
| `engine.py` | ~500 | DataFetcher.__init__, fetch(), auto_update(), backfill(), _should_skip 等 |
| `handlers.py` | ~400 | ~14 个自定义 handler |
| `concurrent.py` | ~300 | _fetch_and_store, _fetch_and_store_concurrent, _fetch_per_date, _fetch_per_date_concurrent |
| `maintenance.py` | ~200 | fill_gaps, verify_completeness, clean, migrate |
| **合计** | **~1400** | vs 当前 2943 |

---

## 6. 实施计划

### 6.1 里程碑

| 里程碑 | 内容 | 预计影响 |
|--------|------|----------|
| M1 | CacheTable 增加字段 + schema 表定义更新 | schema 层，无行为变化 |
| M2 | 增强 _auto_handler，验证覆盖范围 | fetcher 行为不变 |
| M3 | 删除冗余 handler（保留旧代码注释以备回退） | 减少 ~350 行 |
| M4 | 抽取 _fetch_per_date，替换日期循环 handler | 减少 ~250 行 |
| M5 | 消除 _API_METHODS | 减少 ~70 行 |
| M6 | 合并列名映射到 core/field_mapping | 重构 normalizers.py |
| M7 | 拆分 fetcher.py | 文件结构重组 |
| M8 | 全量回归测试 | `pytest -v -m "not slow"` |

### 6.2 每个里程碑的验证

| 里程碑 | 验证方式 |
|--------|---------|
| M1 | schema 导入无错误，`list_tables()` 输出不变 |
| M2 | `--table money_flow --date 2026-04-28` 下载逻辑无变化 |
| M3 | M2 测试全部通过 + 新增表 `--dry-run` 无 crash |
| M4 | `limit_up_pool`, `limit_down_pool`, `limit_data`, `dragon_tiger` 单独测试 |
| M5 | `from analysis_v2.data import get_stock_daily` 正常工作 |
| M6 | 所有表下载 → 读回，列名类型一致 |
| M7 | import 路径不改，对外接口不变 |
| M8 | full test suite |

### 6.3 注意事项

1. **M2 与 M3 可以合并**：增强 auto_handler → 立即删除冗余 handler，不分开两个 PR
2. **M1-M3 可以一个 PR**：schema + auto_handler + 删除冗余 handler 是一次完整的正交改动
3. **M4 可独立**：日期循环重构不依赖 M1-M3
4. **M7 放在最后**：结构拆分只改 import 路径，需要等行为稳定后再做
5. **每步都要保持向后兼容**：对外 API (`DataFetcher.fetch()`, `DataNormalizer.normalize()`) 不变

---

## 7. 关键技术决策

### 7.1 为什么保留 ~14 个自定义 handler？

这些 handler 包含**不可简单参数化的业务逻辑**：

- `stock_daily`: 3 种复权类型，adj 列注入
- `north_money`: 南向北向合并
- `concept_list` → `concept_member`: cascade 依赖
- `macro_indicator`: indicator 列注入 + 自动发现 value 列
- `news_sentiment_daily`: 独立 pipeline

强行参数化会导致 `handler_config` 变成图灵完备的配置语言——不如保留代码。

### 7.2 handler_type 设计

通过 `handler_type` 枚举让 `_get_handler` 自动选择 handler 模式：

| handler_type | 行为 | 需要的配置 |
|-------------|------|-----------|
| `standard` | `_auto_handler` 当前行为 | `provider_method`, `provider_method_args`, `provider_method_kwargs`, `symbols_mode` |
| `date_loop` | `_fetch_per_date` | `provider_method` (per-date), `handler_config.max_workers` |
| `custom` | 查找 `_table_handlers` 字典 | 无 |

`custom` 类型的表如果没有注册 handler，log warning 并跳过（而非 crash）。

### 7.3 为什么 DataNormalizer 不改为纯函数？

当前 `DataNormalizer` 已经是 `@staticmethod` 纯函数。重构只是移出列名映射代码并精简流水线，不改变调用方式。

```python
# 调用方式不变
normalizer = DataNormalizer()
df = normalizer.normalize(table_name, raw_df, context={"symbol": "000001"})
```
