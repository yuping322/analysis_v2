# Data Download 与 Unified DataView 稳定内核技术设计

> 状态：**已被取代**，保留作评审记录
> 取代者：`data_download_and_build_20260803.md`（收敛为两个包，砍掉 View/FieldState/catalog/kernel 分层）
> 本文的第 12 节和第 18 节仍有参考价值（AKShare fallback、复权口径、能力未证实等实际坑）
> 日期：2026-08-02  
> 首批范围：Tushare、AKShare  
> 原则：先测试、再开发、独立双跑、验收后切换

---

## 1. 目标与核心决策

建设两个长期稳定、职责完全分开的能力：

1. 独立下载链：Source → Raw 文件 → Canonical 文件；
2. 统一读取 API：Canonical 文件 → UnifiedDataView → 因子/信号/业务。

| 需求 | 决策 |
|---|---|
| 下载独立 | 下载只生成 Raw/Canonical 文件，不调用任何业务模块 |
| 目录隔离 | 新实现全部放入 `analysis_v2/data_platform/`；双跑期不向现有 `data/`、`data_download/` 塞同名模块 |
| 能力统一 | 远程能力由 `ProviderBinding` 声明；`UnifiedDataView` 将所有类型组合成一个读取整体 |
| 读写语义 | `DataView` 只读缓存；具体 `DownloadSource` 独立下载；没有隐式联网读取 |
| 字段统一 | 新栈内每个 `(source, table)` 的字段映射只定义在一个 `ProviderBinding` |
| 变与不变 | Stable Kernel 与 Extensions 分目录、分注册协议 |
| 开发顺序 | 先提交协议测试，再实现，再双跑，最后显式切换 |
| 首批验证 | 只做 Tushare、AKShare，不同时迁移其它 Source |
| 例行能力 | 先冻结 daily/weekly/monthly/backfill/repair/rematerialize/verify API |
| 依赖边界 | 项目内只依赖 `analysis_v2.core` 和 data 子系统自身 |
| 下载粒度 | v1 只下载整表范围，不向 Source 传字段列表 |
| 当前重点 | 先稳定 download 框架和 Data API，业务重构全部后置 |

框架稳定后，不因新增源、表、字段、字段映射修正或新计划而修改 Stable Kernel。

### 1.1 当前仓库基线与隔离结论

当前仓库已经存在以下实现，不能把新概念直接覆盖进去：

```text
analysis_v2/data/abstract_data_source.py  旧 Mixin / AbstractDataSource
analysis_v2/data/_registry.py             旧 SourceBinding / AutoRegistry
analysis_v2/data/contracts/               旧 TableDef 契约
analysis_v2/data/router.py                AutoDataSource（含隐式路由/联网）
analysis_v2/data/storage.py               StorageDataSource
analysis_v2/data_download/plans.py        旧同步计划
analysis_v2/data_download/normalizers.py  旧 normalize
analysis_v2/data_download/fetcher.py      旧 DataFetcher
analysis_v2/data_download/downloader.py   旧 DataDownloader
```

因此新栈采用独立包 `analysis_v2.data_platform`。双跑期只允许旧栈单向调用新栈兼容门面；
新栈禁止 import `analysis_v2.data`、`analysis_v2.data_download`、`analysis_v2.schemas`。切换后
再由 `analysis_v2.data` / CLI 薄包装重导出稳定 API，不移动或覆盖旧文件完成首批试点。

旧 `TableDef`、旧 `SourceBinding` 和 adapter 仅作为迁移输入，不是新栈运行时依赖。双栈期的
受控重复必须有 contract/binding parity 测试和明确删除日期；新功能不得同时改两套定义。

## 2. 三个清晰接口

### 2.1 UnifiedDataView：只读 Canonical

```text
允许：读取、过滤、列投影、panel 转换、snapshot、coverage
禁止：访问网络、调用 Source、下载文件、修改缓存、自动补缺
```

```python
from analysis_v2.data_platform import TableQuery, UnifiedDataView

view = UnifiedDataView.open()
result = view.read(
    TableQuery(
        table="stock_daily",
        symbols=("000001.SZ",),
        start="2026-01-01",
        end="2026-07-31",
        columns=("close", "volume"),
    )
)
```

缓存不足时返回 `partial/missing` 和 Coverage，不自动联网。

### 2.2 DownloadSource：一个外部数据源的稳定抽象

`DownloadSource` 不是旧 `AbstractDataSource` 的子类，也不是另一个读写混合客户端门面。
它是 Tushare、AKShare 等远程源共同实现的 remote-only 抽象。

```python
class DownloadSource(ABC):
    name: str

    @final
    def download(self, request: DownloadRequest) -> DownloadReceipt:
        """统一执行校验、调用、状态转换、Raw 写入和 manifest。"""

    def capabilities(self) -> tuple[ProviderBinding, ...]: ...
```

`download()` 是稳定模板方法。它根据 `ProviderBinding` 找到该源的 fetch 方法，再统一处理
Raw Artifact。`TushareDownloadSource` / `AKShareDownloadSource` 只实现供应商调用，不继承或
包装旧 adapter，避免把旧 adapter 内的缓存读取、派生计算和 fallback 一并带入新内核。

```text
允许：调用本 Source、分页、限频、重试、生成 Raw Artifact/manifest
禁止：读取或写入 Canonical、计算缓存缺口、跨源合并、调用业务模块
```

```python
from analysis_v2.data_platform import DownloadRequest
from analysis_v2.data_platform.extensions.sources import get_source

source = get_source("tushare", raw_root=temp_raw_root)
receipt = source.download(
    DownloadRequest(
        table="stock_daily",
        symbols="all",
        start="2026-08-01",
        end="2026-08-01",
    )
)
```

DownloadSource 不直接向业务返回来源不明的 DataFrame。成功、部分成功、空结果和失败都形成
artifact manifest；有数据时形成 Raw 文件。

### 2.3 DataIngestion：显式下载并生成 Canonical

```text
RoutinePlan
-> 检查 Canonical Coverage
-> 形成整表范围任务
-> DownloadSource.download
-> Raw Artifact
-> ProviderBinding.normalize
-> MergeEngine
-> Canonical commit
```

下游需要新数据时显式执行：

```python
ingestion.daily(...)
view.read(...)
```

禁止提供 `read_or_download()`、`cache_first`、`auto_fetch=True` 等混合接口。

### 2.4 禁止混合读取策略

稳定接口不提供 `cache_only/cache_first/live_only/refresh` 这类可能混合读写的策略：

```text
读取                    = UnifiedDataView
独立下载 Raw            = 具体 DownloadSource
下载并进入正式缓存      = DataIngestion
```

调用方从对象和方法名即可判断是否联网、是否写文件。

## 3. 总体架构

```mermaid
flowchart TB
    Consumer["factors / signals / api / evaluation"] --> View["UnifiedDataView"]
    View --> Canonical["Canonical Cache"]

    CLI["CLI / Scheduler"] --> Coordinator["DataIngestion Coordinator"]
    Coordinator --> Planner["RoutinePlan + DownloadPlanner"]
    Planner --> Registry["DataPlatformRegistry"]
    Registry --> TS["TushareDownloadSource"]
    Registry --> AK["AKShareDownloadSource"]
    TS --> Raw["Raw Artifact Store"]
    AK --> Raw
    Raw --> Materializer["Normalize + Merge"]
    Materializer --> Canonical

    Contract["TableContract"] --> Planner
    Contract --> Materializer
    Binding["ProviderBinding"] --> Registry
    Binding --> Materializer
```

## 4. 项目依赖边界

### 4.1 唯一允许的项目内依赖

```text
analysis_v2.data_platform.kernel     -> analysis_v2.core
analysis_v2.data_platform.view       -> kernel + analysis_v2.core
analysis_v2.data_platform.ingestion  -> kernel + analysis_v2.core
analysis_v2.data_platform.extensions -> kernel + ingestion + analysis_v2.core
analysis_v2.data_platform.bootstrap  -> kernel + view + ingestion + extensions

双跑期：旧 data/data_download -> data_platform.compat（仅允许这个方向）
切换后：其它模块              -> analysis_v2.data 的稳定重导出
CLI/Scheduler                 -> DataIngestion 薄包装
```

第三方 SDK 可以在 Source 插件内部延迟导入。

### 4.2 禁止依赖

整个 `data_platform` 禁止 import：

```text
factors, signals, timing_engine, backtesting, evaluation, factor_batch,
ml, scoring, visualization, api, cli_commands
```

`core` 不能反向 import `data_platform`。新栈也禁止 import 旧 `data`、旧 `data_download` 和
旧 `schemas`，防止双跑看似隔离、运行时却共享注册表或触发 adapter discovery。

### 4.3 先建立机械看守

```python
def test_data_platform_import_boundary(): ...
def test_kernel_has_no_ingestion_or_view_imports(): ...
def test_view_has_no_network_sdk_imports(): ...
def test_new_stack_does_not_import_legacy_data_packages(): ...
def test_core_does_not_import_data_platform(): ...
```

这些测试必须先于框架实现提交。

## 5. UnifiedDataView：统一读取，远程能力不再复制旧 Mixin

### 5.1 不在新栈重建第二套 Mixin 继承树

现有 `abstract_data_source.py` 已有完整 Mixin 继承树，新栈若再定义 `MarketDataMixin`、
`FinancialMixin` 等同名概念，会产生两套能力事实来源。新栈改用 `ProviderBinding` 注册实际
支持的表；按领域分文件只是代码组织，不参与运行时继承。

| 领域文件 | 负责的数据类型 | 示例表 |
|---|---|---|
| `market.py` | 量价、行情、复权、分钟数据 | `stock_daily`, `index_daily`, `stock_minute` |
| `fundamental.py` | 基本面、财报、估值、分红 | `financial_income`, `stock_valuation`, `dividend` |
| `reference.py` | 标的、交易日历、行业和成分 | `stock_info`, `trading_calendar`, `industry` |
| `macro.py` | 宏观、利率、汇率和商品 | `macro_indicator`, `bond_yield` |
| `news.py` | 新闻原文和新闻元数据 | `news_flash`, `policy_news` |
| `event.py` | 交易事件和公司事件 | `dragon_tiger`, `block_trade`, `limit_up_pool` |
| `fund.py` | 基金列表、净值和持仓 | `fund_list`, `fund_nav`, `fund_portfolio` |

具体 Source 只实现自身真实支持的 fetch 方法，并显式注册：

```python
class TushareDownloadSource(DownloadSource):
    def fetch_stock_daily(self, request: DownloadRequest) -> SourcePayload: ...

    def fetch_stock_valuation(self, request: DownloadRequest) -> SourcePayload: ...
```

Binding 是最终可调用清单；没有 binding 即 `unsupported`，不靠默认抛异常的方法推断能力：

```python
TUSHARE_STOCK_DAILY = ProviderBinding(
    source="tushare",
    table="stock_daily",
    fetch_method="fetch_stock_daily",
    ...,
)
```

如需静态类型检查，可在 `extensions/protocols/` 定义小型 `Protocol`，但 Protocol 不是注册
入口、不得含默认实现，也不得成为另一个表清单。

### 5.2 UnifiedDataView 将所有类型组合为一个读取整体

下游不选择 Source，也不分别持有七个 Mixin 实例。UnifiedDataView 通过组合暴露完整能力：

```python
view.read(TableQuery(...))
view.market.stock_daily(...)
view.financial.income(...)
view.macro.series(...)
view.events.dragon_tiger(...)
```

这些 namespace 全部委托同一个 `read()`，不各自拥有 Router、Source 或独立缓存。

### 5.3 冻结的读取协议

```python
@dataclass(frozen=True)
class TableQuery:
    table: str
    symbols: tuple[str, ...] | Literal["all"] | None = None
    start: str | None = None
    end: str | None = None
    columns: tuple[str, ...] | None = None
    predicates: tuple[Predicate, ...] = ()


class UnifiedDataView:
    def read(self, query: TableQuery) -> ReadResult: ...
    def coverage(self, query: TableQuery) -> CoverageReport: ...
    def snapshot(
        self,
        *,
        snapshot_id: str | None = None,
        committed_at_or_before: datetime | None = None,
    ) -> DataSnapshot: ...
```

`columns` 只是 Canonical 文件的读取投影，不是远程下载字段。`start` / `end` 均为闭区间。
`Predicate` 只能是注册字段上的 `Eq/In/Between/IsNull` 等受控表达式，禁止把任意 SQL 或
未经校验的 `Mapping` 拼入 DuckDB 查询。

`ReadResult` 必须冻结为：`data`、`status`（`complete/partial/missing`）、`coverage`、
`snapshot_id`、`schema_version`。缺失数据不是空 DataFrame 的同义词；空结果也可能是完整且
权威的空集。

`committed_at_or_before` 表示“读取哪个 Canonical 提交快照”，不是财务数据的业务发布日期。
防未来函数由 TableContract 的 `event_time_field` / `available_time_field` 和查询时的
`knowledge_time` 约束负责。旧 Canonical 没有提交历史或 `available_time` 时，只能标记
`UNKNOWN_LEGACY`，不得声称支持历史 PIT 回放。

### 5.4 因子使用 DataSnapshot/PanelView

```python
snapshot = view.snapshot(
    committed_at_or_before=datetime.fromtimestamp(run_context.started_at)
)
close = snapshot.panel("stock_daily", field="close", adjust="qfq")
pb = snapshot.panel("stock_valuation", field="pb_ratio")
```

PanelView 统一 symbol、date index、排序、主键去重、adjust 和缺口报告。因子不再各自 pivot。

`stock_daily` 的稳定物理口径冻结为未复权 OHLCV；复权因子存于 `adj_factor`。`qfq/hfq` 是
PanelView 的确定性只读变换，并记录锚点日期和 adjustment version，不把 Tushare/AKShare
各自的复权结果混写到同一 Canonical 主键。双跑验收同时比较 raw OHLC、adj_factor 和最终
PanelView 输出，不能只比较一个 `adjust` 字符串。

### 5.5 旧因子兼容

现有 `self.data_source.get_stock_daily()` 暂不批量修改。`LegacyViewFacade` 只包装 DataView：

```text
旧 get_stock_daily -> TableQuery("stock_daily") -> UnifiedDataView.read
```

因子上下文中的 facade 永不联网。新因子声明 DataRequirement，直接读取 DataSnapshot。

## 6. Stable Kernel 与 Extensions

### 6.1 发布后不因扩展而修改的 Kernel

```text
data_platform/kernel/query.py       TableQuery / Predicate / ReadResult / CoverageReport
data_platform/kernel/contracts.py   TableContract / ProviderBinding SPI
data_platform/kernel/registry.py    扩展发现与校验
data_platform/view/reader.py        UnifiedDataView / DataSnapshot / PanelView
data_platform/ingestion/source.py   DownloadSource / DownloadRequest / DownloadReceipt
data_platform/ingestion/artifacts.py Raw Artifact / ArtifactManifest schema
data_platform/ingestion/planner.py  Plan -> DownloadTask
data_platform/ingestion/materializer.py Normalize -> Merge -> Commit
data_platform/ingestion/coordinator.py 任务状态机与报告协议
```

可以修 bug 和优化内部实现，但新增源、表、字段时不能增加中央 if/elif 或 handler。

### 6.2 经常变化的 Extensions

```text
data_platform/extensions/tables/<domain>.py       新表、新字段、schema version
data_platform/extensions/sources/<source>.py      Source 请求、鉴权、错误修复
data_platform/extensions/bindings/<source>.py     字段映射、单位转换、能力声明
data_platform/extensions/merge_policies/<table>.py 来源优先级和冲突容差
data_platform/extensions/routines/*.py             例行目标配置
```

一个 Source 的代码量较小时，source 与 bindings 可以同文件；字段映射只能出现一次。

### 6.3 声明式注册

```python
@register_source("tushare")
class TushareDownloadSource(DownloadSource): ...

@register_table("stock_daily")
STOCK_DAILY = TableContract(...)
```

`bootstrap` 只从显式模块清单加载扩展并把不可变 `RegistrySnapshot` 注入 View/Ingestion，不通过
遍历整个包触发 import side effect。Kernel Registry 只负责收集和校验未知表/字段、缺失主键、
重复注册、错误方法绑定和 schema version，不反向 import extensions，也不维护中央 Source/表
列表。

## 7. 字段在 Source 的一处按规范统一

### 7.1 唯一 ProviderBinding

```python
TUSHARE_STOCK_DAILY = ProviderBinding(
    source="tushare",
    table="stock_daily",
    endpoint="daily",
    request_shape="whole_market_by_date",
    field_map={
        "ts_code": "symbol",
        "trade_date": "date",
        "vol": "volume",
        "pct_chg": "change_pct",
    },
    converters={
        "date": tushare_date_to_iso,
        "volume": lots_to_shares,
    },
)
```

禁止在 DataFetcher、Writer、因子 loader、业务脚本或第二张全局别名表再维护同一映射。通用
normalize engine 只执行 binding 声明，不判断 Source 名称。

### 7.2 所有权

```text
TableContract.schema  拥有 Canonical 字段规范
ProviderBinding       拥有 source-native -> Canonical 映射
Source endpoint       拥有供应商请求方式
```

`source` 是可审计的 endpoint 身份，不只是 SDK 品牌；另有 `provider_family` 用于聚合显示。
例如经 AKShare 调用不同上游时使用不同 source id，而不是把腾讯/新浪/东方财富都标成同一个
`akshare` 后在方法内部 fallback。这样 `(source, table)` 仍只有一个 binding 和一套字段口径。

新增字段：Contract 加字段和版本；能提供的 binding 加映射；其它 Source 不改；随后按受影响
scope rematerialize。字段删除或语义改变必须提升 major schema version，不能用原列名静默改义。
新增 nullable 字段可做 minor version；dtype 收窄、单位/含义变化、主键或分区规则变化均为
major version。Reader 必须声明可读版本范围；major 迁移写新分区版本并发布新 snapshot，不在
原文件上就地改 schema。

现有 `analysis_v2/data/contracts/`、`analysis_v2/schemas/daily.py` 等仍有重复 schema，现有 adapter
也有内联 `field_map`。首批迁移要先生成一张 ownership inventory，并用测试锁定：新栈两张
试点表只认 `data_platform/extensions/tables` 和 `bindings`；旧定义不得被新栈运行时读取。

### 7.3 空值状态

```text
ABSENT          尚未被 Source 覆盖
VALID_NULL      Source 确认业务上为空
VALUE           有有效值
INVALID         有值但质量失败
UNKNOWN_LEGACY  旧缓存无法判断
```

不能只用 pandas NaN 判断是否需要补数。

### 7.4 FieldState 与字段级来源的物理表示

Canonical 表内保留业务值；状态和来源写同一分区版本下的 sidecar，至少包含：主键、字段、
`FieldState`、source、request_id、binding version、quality rule。只存非 `VALUE` 状态和发生
跨源合并/覆盖的字段，普通单源有效值由分区默认 provenance 推导，避免每个 cell 都展开成长表。

```text
canonical/<table>/<partition-version>/data.parquet
canonical/<table>/<partition-version>/field_state.parquet
canonical/<table>/<partition-version>/provenance.json
```

如果 Source 返回了该字段但值为空，是 `VALID_NULL`；响应 schema 没有该字段，是 `ABSENT`；
校验失败的原值不进入业务列，状态记 `INVALID` 并在 artifact 中保留原值。MergeEngine 和
Coverage 必须一起读取 sidecar。试点验收需测量 sidecar 的体积和读取开销；若超过 Canonical
主体的 20%，在不丢失五态语义的前提下改用压缩 bitmap，不得退回 NaN 猜测。

## 8. Raw 与 Canonical 文件

### 8.1 Raw Artifact

```text
data_cache/data_platform/raw/<source>/<table>/request_id=<request_id>/
├── part-00000.parquet|json
└── artifact_manifest.json
```

artifact manifest 固定记录：版本、run/request id、source/table、规范化请求、时间、状态、行数、
checksum、raw schema fingerprint、binding version、SDK/endpoint version、分页游标、错误类别和
`supersedes_request_id`。凭证、token、完整请求 header 和可能含密钥的异常文本必须脱敏。

Raw append-only。错误原始数据不原地覆盖；重新下载形成 revision 并声明替代关系。

Raw 的“原始”定义为供应商返回的无业务变换逻辑 payload：保留原字段名、原值、页边界和响应
元数据。若 SDK 只返回 DataFrame 而拿不到 wire bytes，artifact manifest 必须记录 serializer、
Arrow schema 和“logical raw”标记，不能声称保存了逐字节 HTTP 原文。

`request_id` 是一次规范化远程请求的身份，`run_id` 是一次 CLI/编排任务身份；一个 run 可含
多个 request。相同 request 的重试产生新的 attempt，不能覆写第一次失败证据。

### 8.2 Canonical

双跑期使用隔离目录，不覆盖现有 `data_cache/market_data`：

```text
data_cache/data_platform/
├── raw/
├── canonical/
├── catalog/       # commit records + current pointer
└── checkpoints/   # backfill/resume 状态
```

正式切换前另做一次 storage cutover 决策：要么让 DataView 永久读取该 canonical root，要么将
验证后的分区迁入现有 `MARKET_DATA_DIR`。不允许在试点阶段同时写两处正式 Canonical。
所有路径通过 `core/config.py` 常量注入；实现前需按仓库红线显式批准新增/修改路径常量。
其它模块只能通过 DataView 读取，禁止读 Raw。

```text
read Raw -> verify checksum -> apply binding -> validate contract
-> lock partition -> read existing under lock -> merge
-> temp write -> validate -> atomic replace partition
-> append commit record -> atomic update catalog current pointer
```

单文件 replace 只保证一个分区原子，不保证多分区快照一致。DataSnapshot 必须先固定 catalog 的
`snapshot_id`，再只读该提交列出的分区版本；Coordinator 只有在所有目标分区完成后才发布
current pointer。失败 run 的已写临时版本不进入可见快照，由后续 GC 安全回收。

所有正式 Canonical 新数据必须能追溯到 Raw request；旧数据标为 `legacy_canonical`。

### 8.3 修正方式

| 错误类型 | 操作 |
|---|---|
| Source 原始数据后来修订 | `refresh_raw` 生成新 Raw revision，再 materialize |
| 请求范围错误 | 修 Source 后重新下载，保留旧 Raw 证据 |
| 字段映射/单位错误 | 不联网，修 binding 后 `rematerialize` 旧 Raw |
| 合并策略错误 | 不联网，修 policy 后重建 Canonical |
| Canonical 文件损坏 | 从 Raw + artifact manifest 重建 |

### 8.4 保留、归档与容量

Raw append-only 不等于无限无预算增长。每个 plan 必须先估算请求数、Raw/Canonical 增量、磁盘
余量和预计耗时，超过预算时 dry-run 失败或要求显式提高预算。catalog 维护从 snapshot 到 Raw
request 的可达关系。

v1 不自动删除 `data_cache/` 中任何文件。后续 GC 只能列出候选：未被已发布 snapshot、审计
保留期、checkpoint 或 supersedes 链引用的临时/失败版本；真正删除或归档是独立运维动作，
必须 dry-run、生成三件套并由用户显式批准。Raw 的供应商许可若要求更短保留期，以许可为准，
并在 artifact manifest 记录 retention class。

## 9. 远程只下载整表范围

### 9.1 v1 不设计字段级 SourceRequest

很多 API 不能指定返回字段。即使只缺一个字段，供应商仍返回完整表。因此请求固定为：

```python
DownloadRequest(
    table="stock_valuation",
    symbols=(...),
    start="2026-08-01",
    end="2026-08-01",
)
```

没有 `fields` 参数。

Source 身份来自持有该 request 的 `DownloadTask` / `DownloadSource`，request 内不再重复 source，
避免两处值不一致。`symbols="all"`、显式 symbol 列表和日期范围使用不同的 typed scope，不用
一个 `str | tuple` 字段混装。`ProviderBinding.request_shape` 决定按交易日全市场、按 symbol
范围或分页拆任务，并声明最大跨度、分页键和速率预算。

若供应商 endpoint 必须传 `fields`，它只能是 binding 内版本化的完整 provider schema，不能由
调用方按本次读取列投影。该固定清单必须包含主键和版本探针，并在 fixture 中锁定。

### 9.2 字段缺口触发整表下载

```text
发现 dv_ratio ABSENT
-> 请求相关日期/symbol 的完整 stock_valuation
-> Raw 保存供应商完整响应
-> normalize 完整 Candidate
-> MergeEngine 按字段规则合并
```

Coverage 可以按分区、主键、字段、质量和 schema version 检查；检查可以细，下载保持整表。

## 10. 下载和合并算法

### 10.1 默认顺序补充，不拉所有 Source

1. primary Source 下载完整表范围；
2. materialize 后重新计算 Coverage；
3. 仍缺主键/字段时才请求 secondary Source；
4. secondary 同样返回完整表；
5. MergeEngine 合并。

只有 `verify` 主动同时下载 Tushare/AKShare 做交叉比较。

### 10.2 Receipt 状态

| 状态 | 行为 |
|---|---|
| `success` | Raw 正常 materialize |
| `partial` | 成功部分落 Raw，缺失 scope 换源 |
| `no_data` | 写 artifact manifest，不写空 Canonical；有限 TTL 后可重试 |
| `authoritative_empty` | 标记本来为空，避免重复请求 |
| `unsupported` | 跳过 Source，不计故障 |
| `transient_error` | 有界重试后 fallback |
| `permanent_error` | 停止该 Source 任务并上报 |

空 DataFrame 本身只能得到 `no_data`。只有 binding 明确声明 endpoint 的 empty semantics，且
交易日历/universe 能证明请求范围本应为空时，才能升级为 `authoritative_empty`；异常被旧
adapter 吞掉后返回空表的情况一律不能当权威空集。

### 10.3 MergeEngine

1. Existing 与 Candidate 主键取并集；
2. 缺行插入；ABSENT/INVALID 字段允许填充；
3. 低优先级 Source 不覆盖高优先级有效值；
4. 权威修订、质量失败或显式 repair 可覆盖；
5. 冲突超过容差时记录 conflict；
6. 旧缓存按 `legacy_canonical/protected` 处理；
7. 锁内重读后合并，防止并发丢更新。

合并顺序必须完全确定：`authority override > quality state > source priority > provider revision >
observed_at > request_id`。同一输入集合无论任务完成顺序如何都得到相同 checksum。超容差冲突
默认不自动任选一边：保留现有有效值、记录双方证据并把任务标成 partial；只有表级 policy
声明可接受时才自动决胜。

Coordinator 采用 at-least-once 执行，依靠规范化 task key、Raw append-only 和幂等 materialize
保证重跑安全，不承诺远程调用 exactly-once。checkpoint 必须在 catalog commit 发布后推进，
不能在 Raw 下载成功时提前推进。

### 10.4 错误、限流和故障注入

重试遵守仓库 `docs/tasks/error_recovery.md`：参数错误不重试，第三方 traceback 不自动重试，
网络超时有界退避，连续同错不得盲目循环。配额是 `(source, endpoint, credential scope)` 级共享
预算，不能让多个 worker 各自以为拥有完整额度。

锁必须跨进程可见并带 owner/lease；catalog current pointer 使用 compare-and-swap，避免两个
Coordinator 同时发布覆盖。协议测试至少注入：分页中断、Raw 写一半、checksum 失败、
materialize 崩溃、分区 replace 后 catalog 发布前崩溃、过期锁、磁盘满、两个 run 交错完成。
每种故障都要证明旧 snapshot 仍可读、resume 不漏任务、不会产生半可见新 snapshot。

## 11. 例行与维护 API 先冻结

### 11.1 Python API

```python
from analysis_v2.data_platform import DataIngestion

ingestion = DataIngestion.open()
ingestion.daily(as_of="2026-08-02", dry_run=False)
ingestion.weekly(as_of="2026-08-02", dry_run=False)
ingestion.monthly(as_of="2026-08-31", dry_run=False)

ingestion.backfill(
    tables=("stock_daily", "stock_valuation"),
    start="2010-01-01",
    end="2026-08-01",
    sources=("tushare", "akshare"),
    resume=True,
)

ingestion.repair(
    table="stock_valuation",
    start="2026-01-01",
    end="2026-08-01",
    reason="missing_required_fields",
)

ingestion.refresh_raw(
    source="tushare",
    table="stock_daily",
    start="2026-07-01",
    end="2026-07-31",
    reason="provider_revision",
)

ingestion.rematerialize(
    table="stock_daily",
    request_ids=("request_id",),
    binding_version="tushare-stock-daily-v2",
)

ingestion.verify(
    table="stock_daily",
    date="2026-08-01",
    sources=("tushare", "akshare"),
)
```

### 11.2 CLI API

```bash
analysis-v2 data platform sync daily --as-of 2026-08-02 --dry-run
analysis-v2 data platform sync weekly --as-of 2026-08-02
analysis-v2 data platform sync monthly --as-of 2026-08-31
analysis-v2 data platform backfill --tables stock_daily,stock_valuation --start 2010-01-01 --end 2026-08-01 --sources tushare,akshare --resume
analysis-v2 data platform repair stock_valuation --start 2026-01-01 --end 2026-08-01 --reason missing_required_fields
analysis-v2 data platform raw refresh tushare stock_daily --start 2026-07-01 --end 2026-07-31 --reason provider_revision
analysis-v2 data platform materialize stock_daily --request-id <request_id> --binding-version tushare-stock-daily-v2
analysis-v2 data platform verify stock_daily --date 2026-08-01 --sources tushare,akshare
```

双跑期使用 `data platform` 子树，现有 `analysis-v2 data sync ...` 仍指向旧链，避免同名命令
暗中换实现。切换验收后再显式把旧命令委托到新 API，并保留一次发布周期的
`--legacy-engine` 回退开关。CLI 只是 Python API 薄包装。

### 11.3 固定语义

| 计划 | 语义 |
|---|---|
| `daily` | 最近交易日核心日频表的增量和缺口 |
| `weekly` | 低频更新、最近分区完整性、小范围双源抽检 |
| `monthly` | 月/季度表、成分、财务和长期质量检查 |
| `backfill` | 大范围可恢复历史补充，带 checkpoint/预算 |
| `repair` | 对 Coverage/quality 问题定向重拉整表范围 |
| `refresh_raw` | 供应商修订或原始错误，生成 Raw revision |
| `rematerialize` | 映射/合并错误，从已有 Raw 重建，不联网 |
| `verify` | 多源校验，默认不修改 Canonical |

长任务必须支持 dry-run、resume、task id、有界并发、配额、部分成功、失败清单，以及
`result.json/report.md/manifest.json`。

任务三件套统一写到 `data_cache/temp/data/<run_id>/`，复用 `RunContext`。这里的
`manifest.json` 是任务审计，Raw 下的 `artifact_manifest.json` 是请求证据，两者不得同名混义。
进度走 stderr；`--json` 只把 result JSON 写 stdout。

现有 12 张事件表继续遵守按需实时拉规则：不进入 `daily/weekly/monthly`，默认不写 Canonical；
只有显式 event fetch 的 `write_cache=True` 或专门的 event plan 才进入 ingestion。新平台不能
借“统一例行”把 `dragon_tiger`、`limit_up_pool`、`market_spot` 等重新塞回 daily。

### 11.4 现有命令兼容矩阵

新 routine 不能让当前 CLI/API 能力静默消失。双跑期旧命令完全不变；切换时按下表显式委托：

| 现有入口 | 新平台委托 | 兼容要求 |
|---|---|---|
| `data sync daily` | `daily` | 表清单 parity 后才切换 |
| `data sync bulk` | `bulk` compatibility composition | 内部可组合 weekly/monthly，但外部语义和退出码不变 |
| `data sync funds` | `funds` extension routine | 不并入 monthly 后静默扩大范围 |
| `data sync news` | `news` explicit routine | 保持按需/显式语义 |
| `data sync static` | `static` extension routine | 首批不迁移，继续走旧链 |
| `data sync event` / `ondemand` | `event` explicit routine | 不进入默认 daily；`ondemand` 仍为同义入口 |
| `data sync concepts` | `concepts` extension routine | 首批不迁移，继续走旧链 |
| `data sync all` | 已批准 routine 的组合 | event/ondemand 是否包含必须沿用当前定义并在 dry-run 展示 |
| `data event <table>` | live event bridge | 默认内存返回；只有 `--write-cache` 才 materialize |

`weekly/monthly` 是新增稳定 API，不等于删除现有 `bulk`。切换验收需对计划表清单、stage 顺序、
dry-run、退出码 0/1/2 和 stdout/stderr 做 golden parity 测试。`--help`、list 和 dry-run 不得触发
adapter import、网络、目录创建或旧 contract 校验告警，确保只读命令无副作用且 stdout 干净。

## 12. Tushare/AKShare 首批验证

### 12.1 试点表

第一阶段对外只验证两个业务数据集，但物理 contract 不止两张：

| 表 | 验证点 |
|---|---|
| `stock_daily` | raw OHLCV，物理主键固定为 `(symbol, date)`，无 `adjust` 主键维度 |
| `adj_factor`（依赖表） | 独立 endpoint/contract；PanelView 复权所需，不与 daily 响应伪装成一张 Raw |
| `stock_valuation` | 字段覆盖差异、整表补字段、冲突 |

fixture 闭环先用显式 symbol scope。全市场 Coverage 需要某日应有的股票 universe 和交易日历；
没有 expected-key snapshot 时，“Source 返回多少就算完整”会漏掉停牌、退市边界或整页丢失。
因此生产 daily/backfill 切换前必须再迁移最小 `trading_calendar` + `security_master/universe`
reference contract。它们不扩大首批业务验收面，但属于全市场 Coverage 的硬依赖。

这些依赖通过后再考虑 `index_daily`、`financial_income`。在 TS/AK 未完全通过前，不迁移
BaoStock、EastMoney、JoinQuant 等 Source。

这里“TS/AK 两表”是待验证假设，不是既定事实。现有 AKShare `stock_daily` 内部还有腾讯/
新浪/东方财富 fallback，且不同 endpoint 的 amount/turnover 精度不同；新 Source 必须为实际
endpoint 分别建 binding，禁止沿用旧 adapter 的内部 fallback 后统一标成 `akshare`。AKShare
是否能提供满足历史范围和字段要求的 `stock_valuation`，必须先做 capability spike；若只能
提供快照或字段不足，登记为 partial/unsupported，不为凑齐“两表”伪造历史能力。

PanelView 的 qfq 锚点固定为每个 symbol 在
`min(query.end, snapshot 可见最大日期)` 的 adj_factor；hfq 使用 contract 声明的基准公式。
只变换 `open/high/low/close/pre_close`，`change` 重算，`change_pct/volume/amount` 保持原口径。
同一 snapshot + query 必须得到相同锚点和 checksum。

### 12.2 固定 Fixture 与 live smoke

```text
tests/fixtures/data_platform/tushare/<table>/raw.*
tests/fixtures/data_platform/akshare/<table>/raw.*
```

CI 使用脱敏、固定 Raw fixture，不依赖网络。fixture 必须附 endpoint、抓取日期、许可说明和
脱敏记录，避免把供应商不可再分发的数据直接提交。Live smoke 独立运行，只检查 Source API
是否仍可调用；默认 pytest 不运行、无 token 时 skip；schema fingerprint 变化时提示修
binding/fixture，不自动接受新 schema。

### 12.3 独立双跑

```text
旧链路只读快照 -> data_cache/temp/data/<run_id>/old_snapshot
新链路写入     -> data_cache/data_platform/canonical
比较报告       -> data_cache/temp/data/<run_id>/
```

比较主键、行数、schema/dtype、symbol/date、raw/复权口径、字段覆盖、数值容差、FieldState、
provenance、重跑幂等和并发写安全。旧链在双跑开始时固定快照，避免比较期间旧 daily 又推进。
双跑不覆盖现有 market_data。

验收阈值必须在跑数前写入 table-specific golden config，至少包含：主键集合差异上限、必填字段
coverage、数值绝对/相对容差、冲突率、重复键数、schema fingerprint、单分区读取耗时、Raw 与
sidecar 体积。不得在看到结果后临时放宽阈值。

## 13. 测试先行和切换流程

### Phase A：先写失败的协议测试

1. 建立旧 contract/binding/路径 ownership inventory；
2. DataView 永不联网/写文件；
3. DownloadSource 永不读写 Canonical；
4. import boundary；
5. Raw artifact manifest 与任务 manifest；
6. ProviderBinding 映射校验；
7. DownloadRequest 没有 fields/source 重复字段；
8. no_data/authoritative_empty/partial/error；
9. MergeEngine 权威、确定性和并发规则；
10. snapshot catalog 发布/失败不可见；
11. FieldState/PIT/复权口径；
12. routine API signature golden tests。

### Phase B：最小 Kernel

只实现 Query/View、Source/Artifact、Contract/Binding、Materializer/Merge、Catalog、Plan/Coordinator；
不接业务，不修改默认入口。

### Phase C：Tushare 试点 contract 闭环

固定 symbol fixture 完成 `stock_daily + adj_factor + stock_valuation` 从 Raw 到 DataView 的独立
闭环。

### Phase D：AKShare 与多源

先做 capability spike，再按真实能力验证中文字段、单位、no_data、partial、补字段/主键和
conflict provenance；同时补齐全市场 Coverage 所需的最小 reference contracts。

### Phase E：daily/weekly/backfill/repair 双跑

任务报告运行于 `data_cache/temp/data/<run_id>`，新数据只写隔离的
`data_cache/data_platform`；性能和结果通过才接兼容层。

### Phase F：兼容接线

1. StorageDataSource 委托 DataView；
2. 因子 Context 设置 LegacyViewFacade；
3. 旧 DataFetcher/DataDownloader 委托 Coordinator；
4. 旧读快照与新读 shadow compare 一个周期，任何时刻只有一个正式写者；
5. 显式开关切换 reader，再单独切换 writer；
6. 回滚通过 catalog/config pointer 切回旧 reader/writer，不反向覆盖文件；
7. 稳定一个发布周期后删除旧 shim 和受控重复契约。

## 14. 对外兼容与语义收紧

保持旧因子 `get_*` 调用和返回形态；Storage/Session 缓存读取语义保持。物理 Canonical 路径
只允许由 DataView/config pointer 屏蔽，业务代码不得依赖新路径；仓库业务通过 Context 可以
零改动。试点期旧路径不变，新路径隔离；切换期再执行第 18.1 节的 storage cutover 决策。

但旧 AutoDataSource/顶层 `get_*` 的隐式“缓存失败后联网”不能成为最终稳定语义：

```text
缓存读取 -> UnifiedDataView
网络下载 -> 具体 DownloadSource / DataIngestion
```

旧 AutoDataSource 保留一个稳定版本 shim 并告警；明确实时调用点改用具体 DownloadSource；退出 shim
前给出机械清单。这是为了让副作用可见而进行的一次性收紧。

## 15. 建议目录

```text
analysis_v2/data_platform/                 # 全新目录，当前仓库不存在
├── __init__.py                            # 只导出冻结公共 API
├── bootstrap.py                           # 唯一 composition root，加载扩展并注入 snapshot
├── kernel/
│   ├── query.py                           # Query / Predicate / ReadResult / Coverage
│   ├── contracts.py                       # TableContract / ProviderBinding SPI
│   ├── registry.py                        # 显式扩展发现与校验
│   └── types.py                           # FieldState / id / status
├── view/
│   ├── reader.py                          # UnifiedDataView / DataSnapshot
│   ├── panel.py                           # PanelView + adjustment
│   └── namespaces.py                      # market/financial/... 轻门面
├── ingestion/
│   ├── source.py                          # DownloadSource 模板方法
│   ├── artifacts.py                       # Raw + artifact manifest
│   ├── planner.py                         # logical scope -> DownloadTask
│   ├── materializer.py                    # normalize / validate
│   ├── merge.py                           # 确定性字段级 merge
│   ├── catalog.py                         # snapshot commit/current pointer
│   ├── coordinator.py                     # 状态机/checkpoint/budget
│   └── reports.py                         # RunContext 输出适配
├── extensions/
│   ├── tables/{market.py,valuation.py}
│   ├── sources/{tushare.py,akshare.py}
│   ├── bindings/{tushare.py,akshare.py}
│   ├── merge_policies/{stock_daily.py,stock_valuation.py}
│   └── routines/{daily.py,weekly.py,monthly.py,backfill.py,repair.py,verify.py}
└── compat/                                # Phase F 前保持空

tests/data_platform/                       # 同样与既有 tests/data、tests/data_download 隔离
tests/fixtures/data_platform/
```

“一个文件一个源”落实在 `extensions/sources/`，基础设施文件不伪装成 Source。目录名不使用
`v2`、`next`、`new`；它是长期包，不把迁移状态写进永久 import path。

## 16. 长期不变量

1. DataView 不联网、不写文件；
2. DownloadSource 不读写 Canonical；
3. 网络响应先形成 Raw Artifact；
4. Canonical 可追溯到 Raw 或 legacy migration；
5. 远程下载单位是整表范围；
6. Canonical schema 只在 TableContract；
7. Source 字段映射只在一个 ProviderBinding；
8. data_platform 不依赖 core 之外的旧项目模块；
9. 新源/表/字段不修改 Stable Kernel；
10. 因子只读固定 DataSnapshot；
11. 日常任务默认不拉所有 Source；
12. Raw 修正通过 revision，不覆盖；
13. 映射错误通过 rematerialize，不重复联网；
14. TS/AK 双跑通过前不切换默认入口；
15. 双跑期不覆盖现有 market_data，且任何时刻只有一个正式写者；
16. 多分区提交只有 catalog pointer 发布后对 DataView 可见；
17. 事件型 12 表不进入默认例行计划；
18. 凭证和敏感请求信息不进入 manifest、日志或 fixture。

## 17. 实施顺序与本轮边界

```text
0. 评审目录、公共接口、物理口径和路径常量（路径变更需用户批准）
1. 生成旧定义 ownership inventory，写 Kernel/依赖/例行 API 失败测试
2. 实现最小 Kernel + catalog，不接旧入口
3. Tushare 三个物理 contract 的固定 symbol fixture 闭环
4. AKShare capability spike；按真实能力实现或登记 unsupported，并补全市场 Coverage reference
5. 多源整表 merge + repair/rematerialize
6. `data platform` 独立 CLI 与例行任务双跑
7. 临时目录验收、故障注入和性能测试
8. 兼容层接线，先 reader 后 writer 显式切换
9. 观察一个发布周期并验证回滚
10. 删除 shim/受控重复定义，稳定后再迁移其它 Source
```

本轮只完善设计：不改代码、不创建缓存、不下载数据、不迁移因子、不改 Context/CLI，也不
移动 adapter。进入开发后的第一份交付必须是失败的协议测试、Tushare 固定 Raw fixture 和
AKShare capability/许可报告（许可允许时再提交 fixture），不是生产实现。

## 18. 本次评审发现的问题与处理

| 问题 | 严重度 | 本设计的处理 |
|---|---:|---|
| 新文件原拟直接进入现有 `data/`、`data_download/`，与旧 registry/contracts/plans 重叠 | P0 | 全部隔离到 `data_platform/`，CLI 也使用 `data platform` 子树 |
| 现仓库已有 Mixin、SourceBinding、TableDef，再建同名体系会出现双事实来源 | P0 | 新栈取消运行时 Mixin 继承，改名 `ProviderBinding`；双栈重复受 parity 测试约束 |
| 旧 adapter 同时含缓存读取、fallback、复权和派生逻辑，不能直接作为 remote-only Source | P0 | 新建薄 DownloadSource，只做单 endpoint 远程调用 |
| 单分区 atomic replace 无法提供多分区一致快照 | P0 | 增加 catalog commit/current pointer，DataSnapshot 固定 snapshot_id |
| NaN 无法区分 ABSENT/VALID_NULL/INVALID | P0 | 增加 FieldState/provenance sidecar，并设体积基准 |
| `_source` 单列无法表达跨源逐字段合并 | P0 | 字段级 provenance sidecar + 确定性 merge 顺序 |
| `stock_daily.adjust` 在 TS/AK 口径不同，现有批量 qfq 还依赖请求窗口锚点 | P0 | Canonical 固定 raw OHLCV + adj_factor，PanelView 负责 qfq/hfq |
| 说“两个试点表”却没有独立 `adj_factor`，无法可审计地生成 qfq/hfq | P0 | 明确为两个业务数据集、三个物理 contract，并冻结锚点公式 |
| `symbols=all` 没有交易日历和 as-of universe 就无法判断 Coverage 是否完整 | P0 | fixture 先用显式 scope；生产切换前补最小 reference contracts |
| `as_of` 同时混淆存储快照时间和业务可得时间 | P0 | 分开 snapshot commit 与 available_time/knowledge_time；legacy 标 UNKNOWN |
| Raw manifest 与每个 run 必需的 manifest 同名、作用不同 | P1 | Raw 改 `artifact_manifest.json`，任务继续用 RunContext 三件套 |
| 试点期间直接继续写 `market_data` 会破坏独立双跑和回滚 | P0 | 使用 `data_cache/data_platform` 隔离，切换前另做 storage cutover |
| 现有事件 12 表默认按需规则可能被新 routine 反向破坏 | P1 | 明确排除 daily/weekly/monthly，仅显式 event 写入 |
| 新设计只列 daily/weekly/monthly，可能丢失现有 bulk/funds/news/static/event/concepts/all | P0 | 增加现有命令兼容矩阵和 plan golden parity |
| 当前 `data sync --help` 会触发旧 registry 的 `industry.flatten_fields` 警告 | P1 | 新 bootstrap 不 import 旧 registry；help/list/dry-run 增加零副作用与 stdout 纯净测试 |
| AKShare `stock_valuation` 的历史范围与字段能力尚未证实 | P1 | Phase D 前置 capability spike，允许 partial/unsupported，不伪造对等能力 |
| 任意 filters Mapping 可能造成字段绕过或 SQL 注入 | P1 | 改为白名单 typed Predicate |
| source priority + 并发完成顺序会导致非确定结果 | P0 | 冻结完整 tie-break，按输入集合做 permutation test |
| checkpoint 若在 Raw 成功后推进，会漏掉 materialize/commit 失败 | P1 | 只在 catalog commit 发布后推进 |
| fixture/manifest 可能泄露 token、请求头或受限供应商数据 | P1 | 强制脱敏、许可元数据和 secret scanning |

### 18.1 开发前仍需冻结的四项决策

1. `data_cache/data_platform` 是否作为切换后的永久 Canonical root，还是验收后迁入
   `MARKET_DATA_DIR`；
2. FieldState sidecar 的 Parquet long-form 与压缩 bitmap 基准结果；
3. AKShare 两个业务数据集/三个物理 contract 的真实 endpoint、历史覆盖和再分发许可；
4. 全市场 Coverage 使用的 `trading_calendar + security_master/universe` contract、上市/退市/
   停牌 expected-key 规则。

这四项不阻塞协议测试和固定 fixture 的最小 Kernel，但阻塞生产写入、全量 backfill 和默认
入口切换。
