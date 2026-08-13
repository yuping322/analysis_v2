# Mixin + Schema 统一注册方案

日期：2026-07-30
状态：**已作废**（2026-08-13）—— 本方案的前提整体消失，保留作历史记录

> **2026-08-13 作废说明**
>
> 本方案要统一的是"Mixin 与 schema 两套注册元数据重复维护"。这个前提已经
> 不存在了：
>
> - 17 个 Mixin 所在的 `data/abstract_data_source.py`（2822 行）已删除，
>   取数统一走新栈 `data/sources/`（`FETCHERS` 字典分发，不靠继承登记能力）
> - 承载 Mixin 注册的 `data/_registry.py`（`RegistryMeta`/`AutoRegistry`/
>   `SourceSpec`）已删除——实测导入全部模块后注册表恒为空，无任何注册来源
> - 文中多次提到的 `merge_configs.py`（`trust_order`/`available_sources`/
>   `preferred_source` 重复声明，计划"后续从 binding 派生"）连同
>   `field_merge.py` 一并删除：它们只服务于 `router.py::AutoDataSource`，
>   而后者在 P6-B1 已退役，此后全仓库零消费者
>
> 现在唯一的注册元数据来源是 `schemas/contracts/*.py` 的
> `TableDef`/`OperationDef`——也就是本方案想达到的终点，只是路径不同：
> 不是"把 Mixin 合并进 schema"，而是 Mixin 那一侧整体退役。
> 后续要读的是 ADR-0006 与 `docs/reference/data_sync_runbook.md`。

## 评审结论

本方案解决的是**注册元数据重复维护**，不是把上游 API 实现、字段转换和
特殊下载流程也合并到一个文件。

修订后的准确承诺是：

1. **公共表契约一处维护**：schema、主键、存储、路由默认值和同步计划只在
   对应 Mixin 的 `TableDef` 中声明。
2. **数据源能力一处维护**：一个数据源支持哪些表、优先级和源特定字段映射，
   只在该数据源 adapter 的 `SourceSpec` 中声明。
3. **新数据源通常只新增一个 adapter 文件**：前提是 adapter 自动发现、懒加载
   和工厂实例化均已落地，且 adapter 模块导入时不加载重型可选依赖。
4. **新增字段只有在上游已经返回 canonical 字段时才只改一行**；否则还需要在
   对应 adapter 中补字段映射、单位转换或派生逻辑。

5. **仍有若干注册点不在上述三个契约里**：见「问题」末尾的清单。它们要么必须
   一并并入契约（否则承诺不成立），要么必须在文档里明确排除。

因此，“加表改一处”应理解为“**表的公共注册信息改一处**”。要让一个或多个
真实数据源提供这张表，仍需分别实现对应 adapter 方法；非标准下载流程还可能
需要专用 fetch handler。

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

除此之外，原始方案还遗漏了四类注册/实现边界：

- `AutoDataSource._init_sources()` 和 `data.__init__._ensure_initialized()` 仍按
  数据源名称手写 import/构造分支；只有 `SourceMeta` 并不能让新模块自动被导入。
- `AbstractDataSource` 已继承全部必选 Mixin，不能通过扫描 MRO 判断某个 adapter
  真正支持哪些表，否则会把继承后仅抛 `NotImplementedError` 的方法当成能力。
- `DownloadPlan` 不只是 `table -> plan`，还包含 stage 顺序、symbols universe、
  起始日期、workers、force 等行为，不能用单个 `plan: str` 无损表达。
- schema 只描述 canonical 输出；源字段重命名、单位转换、表特定 normalizer、
  字段级 merge 配置和特殊 fetch handler 仍属于 adapter/执行层实现。

### 代码核对：本方案尚未覆盖的注册点

以下条目按当前代码逐个确认存在，但方案正文（含核心设计、迁移计划、附录）
没有提到。不处理它们，则“新增数据源一个文件 / 新增字段一行”不成立。

| 注册点 | 位置 | 影响场景 | 处理建议 |
|---|---|---|---|
| `_DEFAULT_PRIORITY` | `data/router.py:215`，同时是 `self._priority` 和 `_init_sources()` 源集合的来源之一 | 新数据源 | 由 `SourceBinding` 的 category 聚合推导；不能保留手写 |
| `_ADAPTER_CLASSES` + `__all__` | `data/__init__.py:142`、`data/__init__.py:380` | 新数据源 | 从 snapshot 的 `source_factories` 生成，二者都要删手写条目 |
| 顶层 `try: from .xxx_adapter import ...` | `data/__init__.py:111-139`（joinquant / bigquant / lixinger / mootdx） | 新数据源 | 与 discovery 重复；改造后一并删除 |
| 源 token / env | `core/config.py:623` `TUSHARE_TOKEN`、`:710` `LIXINGER_TOKEN` 及 `__all__`，外加 `.env.example` | 新数据源 | 明确排除：需要凭证的源必然要改 config，属实现而非注册 |
| `<source>-field-mapping.md` | `data/*-field-mapping.md`，由 `evaluation/statistics/data_quality/adapter_audit.py:83` 检查漂移 | 新数据源、新字段 | 明确排除并写进验收：新源要新增该文档，新字段要同步该文档，否则审计报漂移 |
| `merge_configs.py` 的 `trust_order` / `available_sources` / `preferred_source` | `data/merge_configs.py:23` 起 | 新数据源、新字段 | 方案已提“后续应从 binding 派生”，但没排进任何 Phase；应落到 Phase 3 |
| `_FLATTEN_NAME_MAP` | `schemas/__init__.py:83`（表名 → FLATTEN_CONFIG key） | 新表、新字段进因子面板 | 给 `TableDef` 加 `flatten_key: str = ""`（默认取表名）吸收掉 |
| `CORE_TABLES` | `data_download/config.py:43`，`fetcher.py:2951` 用它判断失败是否致命 | 新表 | 给 `TableDef` 加布尔位或明确保留在 config |
| universe 定义 | `data_download/downloader.py:173-174`（`etf_only` / `fund_only` → `_get_*_codes()`） | 新表用新 universe | 方案只说“universe 必须已注册”，需补：注册表在 downloader，新 universe 必然改该文件 |
| `CHINESE_TO_ENGLISH` / `FIELD_ALIASES` | `core/store/normalize.py:52`、`:87`（全局字段映射，非按源） | 新字段 | 明确排除：中文列源（akshare 系）新增字段改这里，不是 `SourceBinding.field_map` |

其中 `_DEFAULT_PRIORITY`、`_ADAPTER_CLASSES`、`__all__`、`_FLATTEN_NAME_MAP`
必须并入契约；token/env、field-mapping 文档、`CHINESE_TO_ENGLISH`、universe
定义属于实现面，应写进验收清单的“可能追加的实现位置”，不要留在读者的想象里。

另有一处行为差异需在设计里说明：`router.py::_init_sources()` 目前在
`AutoDataSource.__init__` 里**全量实例化**所有源，而 `is_available()`
(`router.py:649`) 直接遍历 `self._sources`。改成 factory 懒实例化后，
`is_available()` 与 `_init_errors` 的语义会变（未触发的源不在字典里），
必须一并给出替代实现，不能只替换构造分支。

---

## 目标

1. **表公共契约改 1 处**：在对应 Mixin 中增加 `TableDef` + 方法契约。
2. **源能力改 1 处**：在对应 adapter 中增加方法实现 + `SourceBinding`。
3. **简单字段改 1 行**：上游已经返回同名、同单位字段时，只修改
   `TableDef.schema`；非标准字段同时修改对应 adapter。
4. **新数据源 1 个文件（有前提）**：一个可被自动发现的 adapter 模块，显式声明
   `SourceSpec`，不再修改 router 和 `data/__init__.py` 的手写分支。
5. **零重复注册**：schema、路由默认值、API 暴露和同步计划由 `TableDef` 推导；
   非落表方法由 `OperationDef` 声明；数据源优先级和支持能力由
   `SourceBinding` 推导。
6. **不靠继承猜能力**：只有 adapter 显式声明的 binding 才会进入路由候选源。

---

## 核心设计

### 1. TableDef — 公共表契约

```python
# analysis_v2/schemas/base.py (新增)

@dataclass(frozen=True)
class TableDef:
    """嵌入在 Mixin 中的公共表契约。"""

    name: str                              # 表名，如 "stock_daily"
    schema: dict[str, str]                 # 字段名 → 类型字符串
    primary_key: list[str]                 # 主键列名
    partition_by: str | None = "date"      # 分区列
    sync: tuple[SyncSpec, ...] = ()        # 可属于 0 个或多个同步计划
    route_category: str = ""               # daily_ohlcv / valuation / ...

    # CacheTable 现有字段的映射
    ttl_hours: int = 0
    storage_layer: str = ""                # 默认从 plan 推导
    frequency: str = ""                    # 默认从 plan 推导

    # 因子 flatten 配置
    flatten_fields: list[str] | None = None
    flatten_max_lag: int = 0
    flatten_key: str = ""                  # → 吸收 schemas/__init__._FLATTEN_NAME_MAP，默认取 name

    # 存储 + 合并策略
    merge_enabled: bool = False
    custom_storage: bool = False
    session_cache_enabled: bool = False

    # 以下替代 router.py 中与表/方法相关的默认配置
    result_type: type = pd.DataFrame       # → _result_type 默认值
    skip_cache: bool = False
    timeout: float | None = None           # → _SOURCE_CALL_TIMEOUT_OVERRIDES
    retry: dict | None = None              # → _RETRY_CONFIG
    provider_method: str = ""              # 显式指定方法名，默认自动推导
    aliases: tuple[str, ...] = ()           # 多方法映射到同一张表
```

`TableDef` 必须覆盖现有 `CacheTable` 的全部行为字段，包括 `priority`、
`concurrent_fetch`、`fetch_workers`、`fetch_batch_size`、`storage_entity_col`、
`session_cache_extra_where`、`universe`、`flatten_enabled` 和
`session_cache_flat_file`。实现时可将这些字段拆成 `StorageSpec`，但不能在迁移时
静默使用新默认值。应增加字段集合/序列化等价测试，保证迁移前后的
`CacheTable` 完全一致。

同步配置使用结构化对象，而不是单个 `plan` 字符串：

```python
@dataclass(frozen=True)
class SyncSpec:
    plan: str                              # daily / bulk / event / ...
    stage: int                             # 保留执行顺序；相同 stage 可合并
    symbols: str | None = "all"
    start: str | RelativeDate | None = None
    workers: int = 2
    force: bool = False
```

`ALL_PLAN` 仍由 `daily + bulk` 组合生成，不要求每张表重复声明 `all`。

### 2. OperationDef — 不落表的方法契约

`_API_METHODS` 和 `_ROUTER_CATEGORY` 中包含不对应持久化表的方法，例如
`is_available`、实时查询或能力发现方法。这些方法不能从 `TableDef` 推导，使用
Mixin 级 `OperationDef` 明确声明：

```python
@dataclass(frozen=True)
class OperationDef:
    method: str
    route_category: str | None = None       # None 表示仅 API 暴露，不走 AutoDataSource
    result_type: type = pd.DataFrame
    skip_cache: bool = True
    timeout: float | None = None
    retry: RetrySpec | None = None


class RealTimeMixin(ABC):
    __operations__ = (
        OperationDef(method="get_realtime_news", route_category="news"),
        OperationDef(method="get_realtime_hot", route_category="auxiliary"),
    )
```

落表方法仍只定义在 `TableDef`，不要同时创建同名 `OperationDef`。registry build
必须检查二者没有重名冲突。这样“API 自动暴露”才覆盖完整，而不是只覆盖有 schema
的表。

### 3. SourceSpec — 数据源能力契约

表契约与数据源能力必须分开。`TableDef` 不记录哪些源支持该表；每个 adapter
通过 `SourceSpec` 显式声明自身能力：

```python
@dataclass(frozen=True)
class SourceBinding:
    contract: str                          # TableDef.name 或 OperationDef.method
    method: str = ""                      # 默认从目标 contract 推导
    priority: int = 100                   # 数值越小越优先，禁止依赖 import 顺序
    role: Literal["primary", "backup"] = "primary"
    field_map: Mapping[str, str] | None = None
    timeout: float | None = None           # 可选的源级覆盖
    retry: RetrySpec | None = None         # 可选的源级覆盖


@dataclass(frozen=True)
class SourceSpec:
    name: str
    adapter_type: type[AbstractDataSource]
    bindings: tuple[SourceBinding, ...]
    disabled_env: str | None = None
```

`field_map` 只承载该源的原始字段名到 canonical 字段名的映射；复杂单位转换和
派生逻辑仍放在 adapter 方法中。字段级 merge 的 `available_sources` 和
`preferred_source` 后续应从 binding 派生，不能继续在 `merge_configs.py` 重复
维护同一份能力清单。`field_map` 只允许用于指向 `TableDef` 的 binding；非落表
`OperationDef` 不做 schema 对齐。

### 4. Mixin 自带 `__tables__`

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
            route_category="daily_ohlcv",
            sync=(SyncSpec(plan="daily", stage=10, symbols="all",
                           start="2020-01-01", workers=4),),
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
            route_category="daily_ohlcv",
            sync=(),  # 不进入默认同步计划
        ),
        TableDef(
            name="call_auction",
            schema={...},
            primary_key=["symbol", "date", "time"],
            route_category="trading_events",
            sync=(SyncSpec(plan="event", stage=30, symbols="all",
                           start="2026-04-01", workers=1),),
        ),
    ]

    @abstractmethod
    def get_stock_daily(self, symbol, start_date=None, end_date=None, ...): ...

    def get_stock_minute(self, symbol, date, freq="5min"): ...  # optional
```

### 5. 方法名自动推导

`TableDef.name = "stock_daily"` → `provider_method = "get_stock_daily"`。

规则：`get_` 前缀 + 表名。有例外时 `TableDef(provider_method="get_xxx")` 显式覆盖。

### 6. AutoRegistry — 注册中心

```python
# analysis_v2/data/_registry.py (新增)

class AutoRegistry:
    """从 TableDef + SourceSpec 构建路由、计划和兼容映射。"""

    _instance: ClassVar[AutoRegistry | None] = None

    def __init__(self):
        # 与现有系统兼容的数据结构
        self.cache_tables: dict[str, CacheTable] = {}    # → TABLES
        self.router_category: dict[str, tuple] = {}      # → _ROUTER_CATEGORY
        self.method_priority: dict[str, list[str]] = {}  # → _METHOD_PRIORITY
        self.retry_config: dict[str, dict] = {}           # → _RETRY_CONFIG
        self.timeout_overrides: dict[str, float] = {}     # → _SOURCE_CALL_TIMEOUT_OVERRIDES
        self.api_methods: list[str] = []                  # → _API_METHODS
        self.sync_specs: dict[str, list[tuple[str, SyncSpec]]] = {}
        self.source_specs: dict[str, SourceSpec] = {}
        self.source_factories: dict[str, Callable[[], AbstractDataSource]] = {}

    @classmethod
    def get(cls) -> AutoRegistry: ...

    def register_mixin(
        self,
        mixin_cls: type,
        tables: Sequence[TableDef],
        operations: Sequence[OperationDef],
    ):
        """Mixin 定义时调用：注册表和非落表 operation。"""

    def register_source(self, spec: SourceSpec, factory: Callable):
        """注册显式能力和懒加载工厂；不扫描 MRO 推断能力。"""

    def build(self) -> RegistrySnapshot:
        """校验全部引用后，一次性生成不可变快照。"""
```

构建时必须执行以下校验：

- `SourceBinding.contract` 必须引用已存在的 `TableDef.name` 或
  `OperationDef.method`。
- binding 指定的方法必须出现在 `SourceSpec.adapter_type.__dict__`，或由
  `SourceSpec` 显式声明委托目标；不能只继承一个会抛 `NotImplementedError` 的
  默认方法。
- 同一数据源、同一 contract 不能重复绑定；优先级相同时按 source name 稳定排序
  并告警。
- 所有 `TableDef` 主键、分区列和 flatten 字段必须存在于 schema。
- `SyncSpec` 引用的 plan 和 universe 必须已注册。
- `TableDef` 与 `OperationDef` 的 method 不能重名。

运行时读取 `RegistrySnapshot`，不要暴露可被导入顺序继续修改的裸 dict。

### 7. RegistryMeta — Mixin 的元类

```python
class RegistryMeta(ABCMeta):
    """捕获 Mixin 定义，自动注册 TableDef。"""

    def __init__(cls, name, bases, namespace):
        super().__init__(name, bases, namespace)
        tables = namespace.get('__tables__')
        operations = namespace.get('__operations__')
        if tables is not None or operations is not None:
            AutoRegistry.get().register_mixin(cls, tables or (), operations or ())
```

所有 Mixin 的 metaclass 从 `ABC` 改为 `RegistryMeta`：

```python
class MarketDataMixin(ABC, metaclass=RegistryMeta):
    ...
```

`RegistryMeta` 只负责收集 `TableDef` 和 `OperationDef`。它不参与数据源能力判断。

### 8. Adapter 自动发现与懒加载

`SourceMeta` 无法发现尚未 import 的 Python 模块，因此不作为新数据源接入机制。
统一使用命名约定发现 adapter 模块，并读取模块级 `SOURCE_SPEC` 和 `create_source`：

```python
def discover_adapters(package: str = "analysis_v2.data") -> None:
    """发现 *_adapter.py，注册 SOURCE_SPEC 和懒加载工厂。"""
    for module_name in iter_adapter_modules(package):
        module = importlib.import_module(module_name)
        AutoRegistry.get().register_source(
            module.SOURCE_SPEC,
            module.create_source,
        )
```

Adapter 模块约定：

```python
class MySourceDataSource(AbstractDataSource):
    ...

SOURCE_SPEC = SourceSpec(
    name="my_source",
    adapter_type=MySourceDataSource,
    bindings=(
        SourceBinding(contract="stock_daily", priority=20),
        SourceBinding(contract="stock_valuation", priority=30, role="backup"),
    ),
)

def create_source() -> AbstractDataSource:
    # 重型可选依赖在这里或 adapter __init__ 中按需加载
    return MySourceDataSource()
```

为保证扫描安全，所有 `*_adapter.py` 的模块顶层必须可轻量导入：不得在模块顶层
初始化网络客户端、读取 token 或加载会导致平台崩溃的重型可选依赖。做不到的旧
adapter 在迁移期继续使用兼容 catalog，等完成懒加载改造后再纳入自动发现。

`AutoDataSource._init_sources()` 统一通过 `source_factories[name]()` 实例化，
`data.__init__._ensure_initialized()` 也从同一 registry 按名称取 factory。这样才能
删除两处数据源名称分支，并兑现“新数据源只新增一个 adapter 文件”。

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
         → router_category["get_stock_daily"] = ("daily_ohlcv", {...})
         → retry_config["get_stock_daily"] = {...}
         → timeout_overrides["get_stock_daily"] = 10.0
         → api_methods 追加 "get_stock_daily"
         → sync_specs["daily"] 追加 ("stock_daily", SyncSpec(...))
      → __operations__ 触发非落表 API/route 注册
   → 定义 ValuationMixin(metaclass=RegistryMeta) → 同上...
   → 定义 AbstractDataSource(全部 Mixin...) ← AbstractDataSource 不用 RegistryMeta

③ adapter discovery
   → 按命名约定发现 *_adapter.py
   → 读取 SOURCE_SPEC + create_source（不实例化数据源）
   → register_source(spec, factory)
      → 只处理显式 SourceBinding，不扫描 MRO
      → 按 priority + role 构建稳定的 source 顺序

④ AutoRegistry.build()
   → 校验 table / method / source / sync 引用
   → 生成不可变 RegistrySnapshot

⑤ router.py / plans.py / data.__init__.py
   → 全部从同一个 RegistrySnapshot 生成兼容视图
   → 首次实际调用某个 source 时才执行 factory
```

---

## 四场景效果

### 场景 1：新增公共表

**现在：3-5 处**。schema + router × 4 + plan + api_methods

**新方案：公共契约 1 处**，在对应 Mixin 加 `TableDef` + 方法契约：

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
            route_category="trading_events",
            sync=(SyncSpec(plan="event", stage=40, symbols=None,
                           start="2026-01-01", workers=1),),
            timeout=30.0,
        ),
    ]

    def get_block_trade(self, date): ...                  # ← 新增
```

这会自动产生 schema、API 暴露、默认路由、重试/超时和同步计划，但不会凭空产生
上游数据。每个实际支持该表的数据源还需要在自己的 adapter 中：

```python
class TushareDataSource(AbstractDataSource):
    def get_block_trade(self, date):
        ...  # 真实 API 调用、字段映射和单位转换

SOURCE_SPEC = SourceSpec(
    name="tushare",
    adapter_type=TushareDataSource,
    bindings=(
        # 既有 bindings ...
        SourceBinding(contract="block_trade", priority=10),
    ),
)
```

标准的“调用一个 provider 方法 → normalize → upsert”流程继续由 `_auto_handler`
生成。需要按交易日批量拉全市场、派生多张表或特殊增量逻辑时，仍须增加专用
fetch handler；该 handler 属于执行逻辑，不属于重复注册。

### 场景 2：新数据源

**现在：adapter + 4-5 处注册**。

**新方案：完成自动发现改造后，只新增 1 个轻量可导入的 adapter 文件**：

```python
# analysis_v2/data/my_source_adapter.py

class MySourceDataSource(AbstractDataSource):

    def get_stock_daily(self, symbol, start_date=None, end_date=None, ...):
        # 数据源自己的实现
        return ...

    def get_valuation(self, symbol, start_date=None, end_date=None, ...):
        return ...

SOURCE_SPEC = SourceSpec(
    name="my_source",
    adapter_type=MySourceDataSource,
    bindings=(
        SourceBinding(contract="stock_daily", priority=40),
        SourceBinding(contract="stock_valuation", priority=50, role="backup"),
    ),
)

def create_source() -> AbstractDataSource:
    return MySourceDataSource()
```

discovery 导入模块、读取 `SOURCE_SPEC` 并注册 factory。路由只采纳显式 bindings，
不会因为 `AbstractDataSource` 继承了某个 Mixin 就误判支持。优先级按 binding 的
数值构建，不受 import 顺序影响。

如果模块顶层必须导入不稳定的重型依赖，则暂时不能满足“一文件自动发现”；应先
把依赖加载移动到 `create_source()`/类初始化内部，或保留在迁移期兼容 catalog。

“1 个文件”只在以下条件同时成立时为真：新源不需要新的凭证/env（否则改
`core/config.py` + `.env.example`）、不参与字段级 merge（否则改
`merge_configs.py`，直到该文件的能力清单改为从 binding 派生）、并接受
`<source>-field-mapping.md` 契约文档缺失会被 `adapter_audit` 报为漂移。
现实中接一个有 token 的新源，稳定态是 **1 个 adapter 文件 + 1 个 mapping 文档
+ config 里的 token 常量**。

### 场景 3：加字段

**现在：schema 改 1 行**。

**简单字段：Mixin 的 `TableDef.schema` 改 1 行**。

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

“只改一行”仅适用于 adapter 已经返回同名、同单位、可转换为目标 dtype 的字段。
其他情况按来源修改对应 adapter：

| 字段情况 | 还需修改 |
|---|---|
| 上游列名不同 | 对应 `SourceBinding.field_map` 或 adapter rename |
| 单位/比例不同 | adapter 的单位转换逻辑 |
| 需要跨列计算 | adapter 或正式派生列管道（`data_download/compute_derived_columns.py`） |
| 只由部分源提供且启用字段合并 | binding 派生的字段来源/信任顺序（迁移完成前仍是 `merge_configs.py`） |
| 表特定语义转换 | table normalizer 或专用 fetch handler |
| 上游列名是中文（akshare 系） | `core/store/normalize.py::CHINESE_TO_ENGLISH`（全局映射，不在 binding 里） |
| 字段需要进因子面板 | 同一 `TableDef` 的 `flatten_fields`（不额外开文件） |
| 任何非 canonical 字段 | 对应 `data/<source>-field-mapping.md`，否则 `adapter_audit` 报契约漂移 |

schema 新增只声明“应该存在什么”，不能证明“上游确实提供了值”。字段上线验收必须
同时检查 adapter 输出覆盖率、非空率、dtype 和单位抽样。

### 场景 4：现有表接入另一个数据源

这是最接近“只改一个文件”的场景：只在目标 adapter 中实现方法并增加一个
`SourceBinding`。公共 `TableDef` 不变，router、plan 和 API 列表均不修改。

---

## 迁移计划（5 阶段）

### Phase 1：契约模型与基线快照（纯新增，零影响）

**改动的文件：**

| 文件 | 操作 | 内容 |
|---|---|---|
| `schemas/base.py` | 新增 | `TableDef`、`OperationDef`、`SyncSpec`、可选 `StorageSpec` |
| `schemas/base.py` | 新增 | `table_def_to_cache_table(td: TableDef, method: str) → CacheTable` 工厂函数 |
| `data/_registry.py` | 新增 | `SourceBinding`、`SourceSpec`、`AutoRegistry`、`RegistrySnapshot` |
| `data/_registry.py` | 新增 | `RegistryMeta` 元类 |
| `tests/data/` | 新增 | 旧注册表、路由、计划和 API 列表的基线快照测试 |

**不动**：`schemas/daily.py`、`router.py`、`plans.py`、`abstract_data_source.py`、现有 adapter。

**验证：** 新 Mixin（测试用）可以注册表；`TableDef -> CacheTable` 后所有字段与旧
对象完全一致，不只是表名和 schema 一致。

### Phase 2：逐个 Mixin 迁移 TableDef / OperationDef + SyncSpec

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

1. 把对应 `schemas/<category>.py` 里的 `CacheTable` 定义搬到 Mixin `__tables__`。
2. 没有持久化表的 API/route 方法搬到 Mixin `__operations__`。
3. 把 `_ROUTER_CATEGORY`、默认 retry/timeout 和 alias 搬到 `TableDef` 或
   `OperationDef`。
4. 把原 `DownloadStage` 的 stage、symbols、start_date、workers、force 无损转换成
   `SyncSpec`，不要只记录 plan 名称。
5. 此阶段不迁移 `_METHOD_PRIORITY` / `_METHOD_SOURCE_STRATEGY`；它们属于
   `SourceBinding`，留到 Phase 3。
6. 新旧定义并存时比较完整对象；不一致直接失败，禁止静默选择一边。
7. 验证：`TABLES.get()`、完整 `_API_METHODS`、`_auto_handler` 和每个
   `data sync --dry-run` 输出均不变。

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
r = AutoRegistry.get().build()
assert 'get_stock_daily' in r.router_category
print('路由配置正常')
"
```

### Phase 3：逐个 adapter 迁移 SourceSpec

每个 adapter 独立迁移：

1. 为真正实现的方法增加 `SourceBinding`，不根据 MRO 批量声明。
2. 将 `_METHOD_PRIORITY` 和 `_METHOD_SOURCE_STRATEGY` 转换为显式
   `priority + role`，保存原有尝试顺序。
3. 将字段级 merge 中重复的 source 可用性迁移为 binding 元数据：
   `merge_configs.py` 的 `TableMergeConfig.trust_order` 与
   `FieldSourceConfig.available_sources` / `preferred_source` 改为从 binding
   派生，只保留 `cross_validate_threshold`、`merge_storage` 等真正的合并策略。
4. 增加 `create_source()`，将重型依赖和运行时初始化移出模块顶层；同时把
   `data/__init__.py` 顶层的 `try: from .xxx_adapter import ...` 分支删掉，
   避免 discovery 与顶层 import 两条路径并存。
5. 对每个 binding 验证方法存在，并用 smoke test 确认不只是继承的
   `NotImplementedError`。
6. 新增/更新 `data/<source>-field-mapping.md`，并跑
   `evaluation/statistics/data_quality/adapter_audit.py` 确认无漂移。

迁移期间先使用显式兼容 catalog 导入已迁移 adapter；只有所有目标 adapter 都能
安全导入后，才启用 `*_adapter.py` 自动发现。

### Phase 4：消费者切换与旧注册点冻结

当所有 Mixin 和生产 adapter 都迁移完成后，一次性构建 snapshot：

```python
# router.py — 从不可变快照构建兼容视图

_SNAPSHOT = AutoRegistry.get().build()
_ROUTER_CATEGORY = _SNAPSHOT.router_category
_METHOD_PRIORITY = _SNAPSHOT.method_priority
_METHOD_SOURCE_STRATEGY = _SNAPSHOT.method_source_strategy
_RETRY_CONFIG = _SNAPSHOT.retry_config
_SOURCE_CALL_TIMEOUT_OVERRIDES = _SNAPSHOT.timeout_overrides
_METHOD_ALIAS_TABLE = _SNAPSHOT.method_alias_table
_DEFAULT_PRIORITY = _SNAPSHOT.category_priority   # 按 binding 的 category 聚合
```

`_init_sources()` 改为按需 `source_factories[name]()` 后，`is_available()` 和
`_init_errors` 不能再依赖“构造期已实例化全部源”，需改为遍历
`snapshot.source_specs` 并按需实例化（或显式声明只检查已实例化的源）。

```python
# plans.py — 按 SyncSpec 的 plan + stage 重建原有多阶段计划

PLANS = build_download_plans(_SNAPSHOT.sync_specs, _PLAN_DESCRIPTIONS)
```

```python
# data/__init__.py — API 与 source factory 均来自同一快照

_API_METHODS = _SNAPSHOT.api_methods
_SOURCE_FACTORIES = _SNAPSHOT.source_factories
```

切换前后比较完整快照，并逐个 plan 比较 `to_staged_format(today)`，不能只比较
table 列表。

### Phase 5：清理

删除不再手动维护的散装 dict：

- `router.py` 中 `_ROUTER_CATEGORY`、`_METHOD_PRIORITY`、`_METHOD_SOURCE_STRATEGY`、`_RETRY_CONFIG`、`_SOURCE_CALL_TIMEOUT_OVERRIDES`、`_METHOD_ALIAS_TABLE`、`_DEFAULT_PRIORITY` 的手写条目
- `plans.py` 中 `DAILY_PLAN`、`BULK_PLAN`、`EVENT_PLAN` 等的手写 `DownloadStage.tables` 列表
- `data/__init__.py` 中的 `_API_METHODS` 列表、`_ADAPTER_CLASSES` 映射、`__all__`
  里手写的适配器名，以及顶层 `try: from .xxx_adapter import ...` 分支
- `schemas/__init__.py` 中的 `_FLATTEN_NAME_MAP`（由 `TableDef.flatten_key` 取代）
- `router.py::_init_sources()` 和 `data.__init__._ensure_initialized()` 中按数据源名称
  写死的 import/构造分支
- `schemas/<category>.py` 中已迁移的 `CacheTable` 定义（保留 `TABLES.register()` 改为从 AutoRegistry 写入）

删除后不再有重复 `CacheTable` 实例；`TableDef` / `OperationDef` 可以留在各领域
contract 文件中，`schemas/base.py` 只保留通用契约类型和 registry 基础设施。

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
使用 `TableDef.aliases` 注册到同一张表：

```python
TableDef(
    name="limit_data",
    schema={...},
    primary_key=["symbol", "date"],
    sync=(SyncSpec(plan="event", stage=10, ...),),
    provider_method="get_limit_up_pool",  # 主方法
    aliases=("get_limit_down_pool",),     # 别名方法 → 同一张表
)
```

每个数据源仍需分别绑定其真实支持的方法，不能因为表存在 alias 就自动宣称该源
支持所有 alias。

### 3. 非 DataFrame 返回值

`get_stock_info` 返回 dict，`get_trading_calendar` 返回 DatetimeIndex：

```python
TableDef(
    name="stock_info",
    result_type=dict,                      # 替代 router 的 _result_type
    ...
)
```

### 4. 不进入同步计划的表

有些表只被代码引用、不被 `data sync` 同步（如 `concept_member` 由 `concept_list` 同步附带处理）：

```python
TableDef(
    name="concept_member",
    sync=(),  # 不加入任何同步计划
    storage_layer="meta",
)
```

### 5. 特殊 fetch handler

`custom_storage=True` 不能完整表示下载行为。以下类型保留显式 handler：

- 一个 API 调用生成多张表；
- 按日期批量获取全市场，失败后再逐 symbol 回退；
- 需要读取已有分区决定增量范围；
- 拉取后还要计算派生列或联动写入其他表。

`AutoRegistry` 只校验该表存在可用的 auto handler 或 custom handler，不试图把复杂
执行逻辑塞进 `TableDef`。

### 6. 新旧系统共存

Phase 2 期间同一张表会同时存在旧 `CacheTable` 和新 `TableDef`。过渡层应将两者
序列化后做完整比较：完全一致时继续使用旧对象；任何字段不一致都直接让测试或
registry build 失败。不要通过“优先旧定义”或“优先新定义”掩盖迁移错误。

### 7. Mixin 物理文件布局

“一处维护”表示一个权威定义，不要求把所有表塞进已经很大的
`abstract_data_source.py`。如果迁移后文件明显失控，可将每个 Mixin 及其
`TableDef` 放到 `data/contracts/<domain>.py`，再由 `abstract_data_source.py` 组合。
同一张表仍只能有一个 `TableDef`。

---

## 风险与缓解

| 风险 | 影响 | 缓解 |
|---|---|---|
| 导入顺序：Mixin 定义时 `AutoRegistry` 未初始化 | 注册失败 | `AutoRegistry` 用 `__init__` 懒初始化，首次调用自动创建 |
| metaclass 冲突：`ABC` 和 `RegistryMeta` 共存 | 类定义报错 | `RegistryMeta(ABCMeta)` 继承自 `ABCMeta`，保持兼容 |
| Phase 2 新旧表定义不一致 | 读写行为悄悄变化 | 完整对象等价检查，不一致直接失败 |
| 扫描 adapter 时加载重型可选依赖 | 启动慢或平台崩溃 | 模块顶层轻量化；factory 内懒加载；未改造源留在兼容 catalog |
| 仅按 MRO 推断能力 | 路由调用未实现的方法 | 禁止 MRO 推断，只接受显式 `SourceBinding` |
| priority 依赖 import 顺序 | 不同进程选择不同主源 | 显式整数 priority + role，稳定排序并检测冲突 |
| `plan: str` 丢失 stage 行为 | 同步范围、并发或顺序退化 | 使用 `SyncSpec`，比较完整 `to_staged_format()` 输出 |
| 新增 schema 字段但 adapter 不产值 | 字段存在但全为空 | adapter 输出契约测试 + 非空率和单位抽样 |
| 自动发现遗漏新模块 | “一文件接入”失效 | discovery 测试创建临时 adapter，证明无需改旧 catalog/router/init |
| registry 是可变全局单例 | 测试污染、导入顺序问题 | build 后生成不可变 snapshot；测试提供显式 reset/isolated registry |
| 现有测试期望 `router._ROUTER_CATEGORY` 是手写 dict | 测试失败 | 迁移期提供只读兼容视图，Phase 4 再切换消费者 |
| `_METHOD_ALIAS_TABLE` 在 router.py 中单独定义 | 多方法→同表映射丢失 | 合入 `TableDef.aliases` |

---

## 验收标准

### A. 公共表契约一处维护

- 测试中增加一个仅走标准流程的 `TableDef` 后，`TABLES`、router、API 方法和指定
  plan 自动出现对应条目，不修改四个消费者文件。
- 没有任何 `SourceBinding` 时，该表不会获得候选源，registry build 给出明确诊断，
  而不是运行到 `NotImplementedError` 后静默返回空数据。

### B. 新数据源一文件接入

- 测试动态放入一个轻量 `*_adapter.py`，仅声明 `SOURCE_SPEC`、实现类和
  `create_source()`。
- discovery 后该源出现在 registry，并可被 `AutoDataSource` 懒实例化。
- 测试证明无需修改 `router.py`、`data/__init__.py` 或中心 adapter catalog。

### C. 字段上线分层验收

- 简单字段：只改 `TableDef.schema`，旧分区读侧补 `pd.NA`，新 adapter 输出保留值。
- 非标准字段：存在对应 field map/转换测试，验证 canonical 列名、dtype、单位和
  非空率；不能只断言 schema 中出现列名。

### D. 迁移等价

```bash
uv run pytest tests/data tests/core tests/data_download -x --no-cov -q
```

必须额外通过以下快照比较：

- 全部 `CacheTable` 字段逐项相等；
- `_ROUTER_CATEGORY`、source priority/role、retry、timeout、alias 完全相等；
- `_API_METHODS` 集合相等；
- 固定 `today` 后，每个 plan 的 `to_staged_format(today)` 完全相等；
- 所有 binding 引用真实实现的方法，所有同步表存在 auto/custom handler；
- 全量测试通过。

### E. 维护面验收

最终应通过机械测试证明以下承诺，而不是只在文档中约定：

| 操作 | 必改位置 | 可能追加的实现位置 |
|---|---|---|
| 新增公共表 | 对应 Mixin 的 `TableDef` + 方法契约 | 各支持源 adapter；特殊 fetch handler；新 universe 时 `downloader.py`；核心表判定时 `data_download/config.py::CORE_TABLES` |
| 现有表接入新源 | 该源 adapter 的方法 + `SourceBinding` | 该源的 `*-field-mapping.md` 补该方法 |
| 新增数据源 | 一个可发现的 adapter 文件 | 该源 `*-field-mapping.md`；需要凭证时 `core/config.py` + `.env.example` |
| 新增简单字段 | `TableDef.schema` 一行 | 无 |
| 新增非标准字段 | `TableDef.schema` | 对应 adapter 映射/转换/派生逻辑；中文列源改 `CHINESE_TO_ENGLISH`；该源 `*-field-mapping.md` |

“必改位置”一列是本方案要用机械测试锁住的承诺；“可能追加”一列是显式排除项，
不得在实现过程中悄悄扩大到必改列。

---

## 附录：相关文件完整列表

### 新增

| 文件 | 内容 |
|---|---|
| `analysis_v2/schemas/base.py` | `TableDef`、`OperationDef`、`SyncSpec`、可选 `StorageSpec`、转换工厂 |
| `analysis_v2/data/_registry.py` | `SourceBinding`、`SourceSpec`、`AutoRegistry`、`RegistrySnapshot`、`RegistryMeta` |
| `analysis_v2/data/adapter_discovery.py` | adapter 发现、轻量导入和 factory 注册 |
| `tests/data/test_auto_registry.py` | 注册、冲突、能力声明和不可变快照测试 |
| `tests/data/test_adapter_discovery.py` | 一文件 adapter 发现与懒实例化测试 |
| `tests/data_download/test_plan_registry_parity.py` | 迁移前后完整同步计划等价测试 |

### 修改（Phase 2）

| 文件 | 操作 |
|---|---|
| `analysis_v2/data/abstract_data_source.py` | 每个 Mixin 加 `__tables__` / `__operations__` 类属性 |
| `analysis_v2/schemas/daily.py` | 逐步删除已迁移的 `CacheTable` 定义 |
| `analysis_v2/schemas/event.py` | 同上 |
| `analysis_v2/schemas/meta.py` | 同上 |
| `analysis_v2/schemas/quarterly.py` | 同上 |
| `analysis_v2/data_download/plans.py` | 保持旧计划，同时建立 `SyncSpec` 等价快照 |

### 修改（Phase 3）

| 文件 | 操作 |
|---|---|
| `analysis_v2/data/tushare_adapter.py` | 增加 `SOURCE_SPEC` + `create_source()`，迁移真实支持能力 |
| `analysis_v2/data/akshare_adapter.py` | 同上 |
| 所有其他生产 adapter | 同上；未完成轻量导入改造的保留在兼容 catalog |
| `analysis_v2/data/merge_configs.py` | 移除可从 binding 推导的重复 source 能力清单 |

### 修改（Phase 4）

| 文件 | 操作 |
|---|---|
| `analysis_v2/data/router.py` | dict 和 source 初始化改为读取 `RegistrySnapshot`；`is_available()`/`_init_errors` 适配懒实例化 |
| `analysis_v2/data_download/plans.py` | `PLANS` 按 `SyncSpec` 的 plan/stage 构建 |
| `analysis_v2/data/__init__.py` | `_API_METHODS`、`_ADAPTER_CLASSES`、`__all__`、默认源实例化改为读取 snapshot/factory |
| `analysis_v2/schemas/__init__.py` | `build_flatten_config()` 改用 `TableDef.flatten_key`，删除 `_FLATTEN_NAME_MAP` |

### 删除（Phase 5）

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

是否删除各 `schemas/<category>.py` 取决于最终 Mixin 物理布局；强制要求是定义唯一，
不是目录必须收缩成一个超大文件。
