# Mixin + Schema 统一注册方案

日期：2026-07-30
状态：草稿

---

## 问题

目前添加一张数据表需要 **3-5 个注册点**，信息散落多处：

```
schema build:
  schemas/<category>.py → CacheTable(name, provider_method, schema, primary_key, ...)

routing:
  data/router.py → _ROUTER_CATEGORY[get_xxx] = (category, kwargs)
  data/router.py → _METHOD_PRIORITY[get_xxx] = [source1, source2]
  data/router.py → _RETRY_CONFIG[get_xxx] = {...}
  data/router.py → _METHOD_SOURCE_STRATEGY[get_xxx] = {...}
  data/router.py → _SOURCE_CALL_TIMEOUT_OVERRIDES[get_xxx] = seconds

plan:
  data_download/plans.py → DownloadStage.tables += ["xxx"]

api:
  data/__init__.py → _API_METHODS += ["get_xxx"]
```

同一张 `stock_daily` 表的信息分别在 `schemas/daily.py`（字段定义）、`abstract_data_source.py:MarketDataMixin`（方法签名）、`router.py`（路由 + 优先级、重试、超时）、`plans.py`（同步计划）中维护。加新表改 3-4 个文件，加字段影响 1-2 个文件。

**根因**：表定义（CacheTable）、方法签名（Mixin abstractmethod）、路由配置（router.py dicts）、同步计划（plans.py）之间只有字符串弱关联，没有结构化的绑定关系。

---

## 目标

1. **加新表改 1 处**：在对应 Mixin 里加一个 `TableDef` + 一个方法
2. **加字段改 1 行**：在 Mixin 的 `TableDef.schema` dict 加一行
3. **新数据源 1 个文件**：一个 adapter.py，继承需要的 Mixin 即可
4. **零重复注册**：所有 5 个注册点从 Mixin 定义自动推导

---

## 核心设计

### 1. TableDef — 表定义数据类

```python
# analysis_v2/schemas/base.py (新增)

@dataclass(frozen=True)
class TableDef:
    """嵌入在 Mixin 中的表定义，替代 CacheTable 的路由/计划部分。"""

    name: str                              # 表名，如 "stock_daily"
    schema: dict[str, str]                 # 字段名 → 类型字符串
    primary_key: list[str]                 # 主键列名
    partition_by: str | None = "date"      # 分区列
    plan: str | None = None                # "daily" / "bulk" / "event" / None

    # CacheTable 现有字段的映射
    ttl_hours: int = 0
    storage_layer: str = ""                # 默认从 plan 推导
    frequency: str = ""                    # 默认从 plan 推导

    # 因子 flatten 配置
    flatten_fields: list[str] | None = None
    flatten_max_lag: int = 0

    # 存储 + 合并策略
    merge_enabled: bool = False
    custom_storage: bool = False
    session_cache_enabled: bool = False

    # 以下替代 router.py 中散落的配置 dict
    result_type: type = pd.DataFrame       # → _result_type 默认值
    skip_cache: bool = False
    timeout: float | None = None           # → _SOURCE_CALL_TIMEOUT_OVERRIDES
    source_strategy: str = "default"       # → _METHOD_SOURCE_STRATEGY
    retry: dict | None = None              # → _RETRY_CONFIG
    provider_method: str = ""              # 显式指定方法名，默认自动推导
```

### 2. Mixin 自带 `__tables__`

每个 Mixin 新增类属性 `__tables__: list[TableDef]`：

```python
class MarketDataMixin(ABC):
    __tables__ = [
        TableDef(
            name="stock_daily",
            schema={
                "symbol": "string", "date": "date",
                "open": "float64", "high": "float64", "low": "float64",
                "close": "float64", "pre_close": "float64",
                "change": "float64", "change_pct": "float64",
                "amplitude": "float64", "volume": "float64",
                "amount": "float64", "turnover_rate": "float64",
                "adjust": "string", "_source": "string",
            },
            primary_key=["symbol", "date", "adjust"],
            plan="daily",
            flatten_fields=["close", "pre_close", "change", "change_pct",
                            "open", "high", "low", "volume", "amount"],
            flatten_max_lag=60,
            merge_enabled=True,
            custom_storage=True,
            session_cache_enabled=True,
            timeout=10.0,
        ),
        TableDef(
            name="stock_minute",
            schema={...},
            primary_key=["symbol", "date", "time"],
            plan="daily",
        ),
        TableDef(
            name="call_auction",
            schema={...},
            primary_key=["symbol", "date", "time"],
            plan="event",
        ),
    ]

    @abstractmethod
    def get_stock_daily(self, symbol, start_date=None, end_date=None, ...): ...

    def get_stock_minute(self, symbol, date, freq="5min"): ...  # optional
```

### 3. 方法名自动推导

`TableDef.name = "stock_daily"` → `provider_method = "get_stock_daily"`。

规则：`get_` 前缀 + 表名。有例外时 `TableDef(provider_method="get_xxx")` 显式覆盖。

### 4. AutoRegistry — 注册中心

```python
# analysis_v2/data/_registry.py (新增)

class AutoRegistry:
    """从 Mixin + Adapter 继承关系自动构建全部路由/计划映射。"""

    _instance: ClassVar[AutoRegistry | None] = None

    def __init__(self):
        # 与现有系统兼容的数据结构
        self.cache_tables: dict[str, CacheTable] = {}    # → TABLES
        self.router_category: dict[str, tuple] = {}      # → _ROUTER_CATEGORY
        self.method_priority: dict[str, list[str]] = {}  # → _METHOD_PRIORITY
        self.retry_config: dict[str, dict] = {}           # → _RETRY_CONFIG
        self.timeout_overrides: dict[str, float] = {}     # → _SOURCE_CALL_TIMEOUT_OVERRIDES
        self.api_methods: list[str] = []                  # → _API_METHODS
        self.plans: dict[str, list[str]] = {}             # → PLANS

    @classmethod
    def get(cls) -> AutoRegistry: ...

    def register_mixin(self, mixin_cls: type, tables: list[TableDef]):
        """Mixin 定义时调用：注册表定义 + 路由配置。"""

    def register_adapter(self, adapter_cls: type, source_name: str):
        """Adapter 定义时调用：推导源优先级、追加 API 方法。"""
        # 遍历 adapter 的 MRO，找出所有含 __tables__ 的 Mixin
        # 对每个 TableDef，将 source_name 追加到 method_priority[method]
```

### 5. RegistryMeta — Mixin 的元类

```python
class RegistryMeta(ABCMeta):
    """捕获 Mixin 定义，自动注册 TableDef。"""

    def __init__(cls, name, bases, namespace):
        super().__init__(name, bases, namespace)
        tables = namespace.get('__tables__')
        if tables is not None:
            AutoRegistry.get().register_mixin(cls, tables)
```

所有 Mixin 的 metaclass 从 `ABC` 改为 `RegistryMeta`：

```python
class MarketDataMixin(ABC, metaclass=RegistryMeta):
    ...
```

### 6. SourceMeta — Adapter 的元类

```python
class SourceMeta(RegistryMeta):
    """捕获 Adapter 定义，推导源优先级。"""

    def __init__(cls, name, bases, namespace):
        super().__init__(name, bases, namespace)
        source_name = namespace.get('_source_name', getattr(cls, '_source_name', ''))
        if source_name:
            AutoRegistry.get().register_adapter(cls, source_name)
```

Adapter 添加 `_source_name` 类属性：

```python
class TushareDataSource(AbstractDataSource, metaclass=SourceMeta):
    _source_name = "tushare"
    ...
```

```python
class AKShareDataSource(AbstractDataSource, ESGMixin, metaclass=SourceMeta):
    _source_name = "akshare"
    ...
```

兼容：现有适配器不改 metaclass，仅在新路径生效。`AbstractDataSource` 的旧 `ABC` 元类不动。

---

## 注册流程全图

```
模块导入顺序
══════════════

① schemas/base.py 定义
   → CacheTable (不变)
   → TableDef (新增)

② abstract_data_source.py 导入时
   → 定义 MarketDataMixin(metaclass=RegistryMeta)
      → __tables__ 触发 RegistryMeta.__init__
      → AutoRegistry.register_mixin(MarketDataMixin, [...])
         → cache_tables["stock_daily"] = CacheTable(...)
         → router_category["get_stock_daily"] = ("daily", {...})
         → retry_config["get_stock_daily"] = {...}
         → timeout_overrides["get_stock_daily"] = 10.0
         → api_methods 追加 "get_stock_daily"
         → plans["daily"] 追加 "stock_daily"
   → 定义 ValuationMixin(metaclass=RegistryMeta) → 同上...
   → 定义 AbstractDataSource(全部 Mixin...) ← AbstractDataSource 不用 RegistryMeta

③ tushare_adapter.py 导入时
   → class TushareDataSource(AbstractDataSource, metaclass=SourceMeta)
   → _source_name = "tushare" 触发 SourceMeta.__init__
   → AutoRegistry.register_adapter(TushareDataSource, "tushare")
      → 遍历 MRO：找到 MarketDataMixin、ValuationMixin 等的 __tables__
      → method_priority["get_stock_daily"] = ["tushare"]
      → method_priority["get_valuation"] = ["tushare"]
      → ...

④ akshare_adapter.py 导入时
   → method_priority["get_stock_daily"] = ["tushare", "akshare"]  (追加)

⑤ router.py 导入时
   → _auto_generate_router_methods() ← 改从 AutoRegistry 读取
```

---

## 三场景效果

### 场景 1：源存在，加新表

**现在：3-5 处**。schema + router × 4 + plan + api_methods

**新方案：1 处**，在对应 Mixin 加 TableDef + 方法：

```python
# abstract_data_source.py

class TradingEventMixin(ABC):
    __tables__ = [
        TableDef(
            name="block_trade",                           # ← 新增
            schema={"symbol": "string", "date": "date",
                    "volume": "float64", "amount": "float64",
                    "price": "float64", "buyer": "string",
                    "seller": "string", "broker": "string"},
            primary_key=["symbol", "date"],
            plan="event",
            timeout=30.0,
        ),
    ]

    def get_block_trade(self, date): ...                  # ← 新增
```

其余 5 个注册点自动同步。如该数据源不支持该表，`_auto_handler` 在运行时报 `NotImplementedError` 返回 0 行，不报错。

### 场景 2：新数据源

**现在：adapter + 4-5 处注册**。

**新方案：1 个文件**：

```python
# analysis_v2/data/my_source_adapter.py

class MySourceDataSource(AbstractDataSource, metaclass=SourceMeta):
    _source_name = "my_source"

    def get_stock_daily(self, symbol, start_date=None, end_date=None, ...):
        # 数据源自己的实现
        return ...

    def get_valuation(self, symbol, start_date=None, end_date=None, ...):
        return ...
```

继承 `AbstractDataSource` → SourceMeta 遍历 MRO → 发现 `MarketDataMixin`、`ValuationMixin` → `method_priority["get_stock_daily"]` 追加 `"my_source"`。自动上线。

### 场景 3：加字段

**现在：schema 改 1 行**。

**新方案：Mixin 的 TableDef.schema 改 1 行**（位置变了，量不变）。

```python
class MarketDataMixin(ABC):
    __tables__ = [
        TableDef(
            schema={
                "symbol": "string",
                "date": "date",
                "new_factor": "float64",  # ← 加这里
            },
        ),
    ]
```

旧数据读侧自动补 `pd.NA`。`preserve_extra=True` 保证新数据写盘时额外列保留。

---

## 迁移计划（4 阶段）

### Phase 1：基础设施（纯新增，零影响）

**改动的文件：**

| 文件 | 操作 | 内容 |
|---|---|---|
| `schemas/base.py` | 新增 | `TableDef` dataclass |
| `schemas/base.py` | 新增 | `table_def_to_cache_table(td: TableDef, method: str) → CacheTable` 工厂函数 |
| `data/_registry.py` | 新增 | `AutoRegistry` 类 |
| `data/_registry.py` | 新增 | `RegistryMeta` 元类 |
| `data/_registry.py` | 新增 | `SourceMeta` 元类 |

**不动**：`schemas/daily.py`、`router.py`、`plans.py`、`abstract_data_source.py`、现有 adapter。

**验证：** 新 Mixin（测试用）可以注册表，不影响现有 80+ 表。

### Phase 2：逐个 Mixin 加 `__tables__`

每个 Mixin 独立迁移，迁移顺序：

| 轮次 | Mixin | 表数 | 特征 |
|---|---|---|---|
| 1 | `MoneyFlowMixin` | 3 | 最简单，无 custom_storage，无 flatten |
| 2 | `ConceptMixin` | 5 | 独立，不跨 schema 文件 |
| 3 | `FundMixin` | 8 | 独立，表多但模式单一 |
| 4 | `MacroMixin` | 14 | 大但独立 |
| 5 | `TradingEventMixin` | 8 | 跨 `schemas/daily.py` 和 `schemas/event.py` |
| 6 | `FinancialMixin` | 6 | 有少量 custom_storage |
| 7 | `CorporateEventMixin` | 7 | 跨文件 |
| 8 | `ShareholderMixin` | 6 | |
| 9 | `IndexIndustryMixin` | 12 | |
| 10 | `AuxiliaryMixin` | 8 | 含 `_result_type` 特例 |
| 11 | `NewsEventMixin` | 14 | 大量 `_result_type` + `_skip_cache` 特例 |
| 12 | `ThemeMixin` | 3 | `resolve_*` 方法名不遵循 `get_` 公约 |
| 13 | `ESGMixin` | 1 | 可选 Mixin |
| 14 | `MarketDataMixin` | 4 | 含 `custom_storage=True` |
| 15 | `ValuationMixin` | 6 | 含 `custom_storage=True` |

**每个 Mixin 迁移步骤：**

1. 把对应 `schemas/<category>.py` 里的 `CacheTable` 定义搬运到 Mixin 的 `__tables__`
2. 把 `router.py` 里该 table 的 `_ROUTER_CATEGORY`、`_METHOD_PRIORITY`、`_RETRY_CONFIG`、`_SOURCE_CALL_TIMEOUT_OVERRIDES` 条目搬运到对应 `TableDef` 字段
3. 从 `plans.py` 的 `DownloadStage.tables` 列表中移除该表名（由 AutoRegistry 自动重建）
4. 验证：`TABLES.get()` 返回不变、`_auto_handler` 行为不变、`data sync dry-run` 输出不变

**验证命令**（每轮迁移后跑）：

```bash
uv run pytest tests/cli/test_field_cmds.py -v --no-cov  # 字段契约不变
uv run python3 -c "
from analysis_v2.schemas import list_tables
tables = list_tables()
assert 'stock_daily' in tables, '表注册丢失'
print(f'{len(tables)} 表已注册')
"
uv run python3 -c "
# 验证自动注册的配置与手动配置一致
from analysis_v2.data._registry import AutoRegistry
r = AutoRegistry.get()
assert 'get_stock_daily' in r.router_category
print('路由配置正常')
"
```

### Phase 3：旧注册点冻结

当所有 Mixin 都含 `__tables__` 后：

```python
# router.py — 改为从 AutoRegistry 构建

_ROUTER_CATEGORY = AutoRegistry.get().router_category
_METHOD_PRIORITY = AutoRegistry.get().method_priority
_RETRY_CONFIG = AutoRegistry.get().retry_config
_SOURCE_CALL_TIMEOUT_OVERRIDES = AutoRegistry.get().timeout_overrides
```

```python
# plans.py — 改为从 AutoRegistry 构建

PLANS = {
    name: DownloadPlan(
        name=name,
        description=_PLAN_DESCRIPTIONS.get(name, ""),
        stages=[DownloadStage(tables=tables)],
    )
    for name, tables in AutoRegistry.get().plans.items()
}
```

```python
# data/__init__.py — 改为从 AutoRegistry 构建

_API_METHODS = AutoRegistry.get().api_methods
```

### Phase 4：清理

删除不再手动维护的散装 dict：

- `router.py` 中 `_ROUTER_CATEGORY`、`_METHOD_PRIORITY`、`_METHOD_SOURCE_STRATEGY`、`_RETRY_CONFIG`、`_SOURCE_CALL_TIMEOUT_OVERRIDES` 的手写条目
- `plans.py` 中 `DAILY_PLAN`、`BULK_PLAN`、`EVENT_PLAN` 等的手写 `DownloadStage.tables` 列表
- `data/__init__.py` 中的 `_API_METHODS` 列表
- `schemas/<category>.py` 中已迁移的 `CacheTable` 定义（保留 `TABLES.register()` 改为从 AutoRegistry 写入）

删除后，`schemas/` 目录从 8 个文件 → `base.py` 只保留 `CacheTable` + `TableDef` 定义。

---

## 边界情况

### 1. Mixin 方法名不符合 `get_` 公约

`ThemeMixin.resolve_symbol_themes()` 不是 `get_` 开头：

```python
class ThemeMixin(ABC):
    __tables__ = [
        TableDef(
            name="theme_stock",
            provider_method="resolve_symbol_themes",  # 显式指定
            ...
        ),
    ]
```

`provider_method=""` 时用 `f"get_{name}"` 自动推导，否则用显式值。

### 2. 多方法映射到同一张表

`get_limit_up_pool` 和 `get_limit_down_pool` 都写入 `limit_data` 表：

```python
_ROUTER_CATEGORY 中的 _METHOD_ALIAS_TABLE 处理。
```

方案：`TableDef` 加 `aliases: list[str] = []`，注册时同时映射到同一张表：

```python
TableDef(
    name="limit_data",
    schema={...},
    primary_key=["symbol", "date"],
    plan="event",
    provider_method="get_limit_up_pool",  # 主方法
    aliases=["get_limit_down_pool"],      # 别名方法 → 同一张表
)
```

### 3. 不带 `get_` 前缀的静态方法

`get_stock_info` 返回 dict，`get_trading_calendar` 返回 DatetimeIndex：

```python
TableDef(
    name="stock_info",
    result_type=dict,                      # 替代 router 的 _result_type
    ...
)
```

### 4. 无 `plan` 的表

有些表只被代码引用、不被 `data sync` 同步（如 `concept_member` 由 `concept_list` 同步附带处理）：

```python
TableDef(
    name="concept_member",
    plan=None,  # 不加入任何同步计划
    storage_layer="meta",
)
```

### 5. 新旧系统共存

Phase 2 过渡期间，一张表可能同时出现在旧 `schemas/daily.py` 和新 Mixin `__tables__` 中。解决方案：**AutoRegistry 优先采用 Mixin `__tables__`**，如果检测到旧注册点也包含同一张表，输出 `WARNING` 日志但不报错（允许重复注册，以 Mixin 版本为准）。

---

## 风险与缓解

| 风险 | 影响 | 缓解 |
|---|---|---|
| 导入顺序：Mixin 定义时 `AutoRegistry` 未初始化 | 注册失败 | `AutoRegistry` 用 `__init__` 懒初始化，首次调用自动创建 |
| metaclass 冲突：`ABC` 和 `RegistryMeta` 共存 | 类定义报错 | `RegistryMeta(ABCMeta)` 继承自 `ABCMeta`，保持兼容 |
| Phase 2 迁移期间，新旧注册 `TABLES` 中同一张表出现两次 | 写入/读取行为不确定 | AutoRegistry 注册时检查 `TABLES`，已存在则跳过（优先旧注册） |
| `SourceMeta.__init__` 扫描 MRO 时 import 未完成的 Adapter | 循环 import | SourceMeta 只注册 `(source_name, adapter_cls)` 到队列，延迟构建 `method_priority` 到首次访问 |
| 现有测试期望 `router._ROUTER_CATEGORY` 是手写 dict | 测试失败 | Phase 2 期间 `_ROUTER_CATEGORY` 仍手动维护，测试不变。Phase 3 才改为自动构建 |
| `_METHOD_ALIAS_TABLE` 在 router.py 中单独定义 | 多方法→同表映射丢失 | 合入 `TableDef.aliases` |

---

## 验收标准

```bash
# A. 加新表 — 只改 Mixin 一处
# 在 MarketDataMixin.__tables__ 加一条 TableDef + 加一个方法

# B. 加字段 — 在对应 TableDef.schema 加一行
# 旧数据读出来自动补 pd.NA，旧代码不报错

# C. 新数据源 — 一个 adapter.py
# _source_name + 实现方法，自动上线

# D. 不退化
uv run pytest tests/ -x --no-cov -q  # 全量测试通过

# E. 注册一致性
uv run python3 -c "
from analysis_v2.schemas import get_table_schema
from analysis_v2.data.router import _ROUTER_CATEGORY
# 所有有 schema 的表对应 router 条目存在
for name in ['stock_daily', 'stock_valuation', 'fund_nav']:
    schema = get_table_schema(name)
    assert schema and schema.provider_method in _ROUTER_CATEGORY
"
```

---

## 附录：相关文件完整列表

### 新增

| 文件 | 内容 |
|---|---|
| `analysis_v2/schemas/base.py` | `TableDef` 数据类，`table_def_to_cache_table()` 工厂函数 |
| `analysis_v2/data/_registry.py` | `AutoRegistry`，`RegistryMeta`，`SourceMeta` |

### 修改（Phase 2）

| 文件 | 操作 |
|---|---|
| `analysis_v2/data/abstract_data_source.py` | 每个 Mixin 加 `__tables__` 类属性 |
| `analysis_v2/schemas/daily.py` | 逐步删除已迁移的 `CacheTable` 定义 |
| `analysis_v2/schemas/event.py` | 同上 |
| `analysis_v2/schemas/meta.py` | 同上 |
| `analysis_v2/schemas/quarterly.py` | 同上 |
| `analysis_v2/data/router.py` | 逐个删除已迁移的 dict 条目 |
| `analysis_v2/data_download/plans.py` | 逐个删除已迁移的 table 条目 |
| `analysis_v2/data/__init__.py` | 逐个删除已迁移的 `_API_METHODS` 条目 |

### 修改（Phase 3）

| 文件 | 操作 |
|---|---|
| `analysis_v2/data/router.py` | dict 定义改为从 `AutoRegistry` 读取 |
| `analysis_v2/data_download/plans.py` | `PLANS` 改为从 `AutoRegistry` 构建 |
| `analysis_v2/data/__init__.py` | `_API_METHODS` 改为从 `AutoRegistry` 构建 |
| `analysis_v2/data/tushare_adapter.py` | 加 `metaclass=SourceMeta` + `_source_name` |
| `analysis_v2/data/akshare_adapter.py` | 同上 |
| 所有其他 adapter | 同上 |

### 删除（Phase 4）

| 文件 | 删除内容 |
|---|---|
| `analysis_v2/schemas/daily.py` | 整个文件（所有 CacheTable 已移到 Mixin） |
| `analysis_v2/schemas/event.py` | 整个文件 |
| `analysis_v2/schemas/meta.py` | 整个文件 |
| `analysis_v2/schemas/quarterly.py` | 整个文件 |
| `analysis_v2/schemas/monthly.py` | 整个文件 |
| `analysis_v2/schemas/snapshot.py` | 整个文件 |
| `analysis_v2/schemas/theme.py` | 整个文件 |
| `analysis_v2/schemas/news_event.py` | 整个文件 |
| `analysis_v2/schemas/__init__.py` | `get_table_schema`, `get_provider_method` 等保留，其余删除 |
