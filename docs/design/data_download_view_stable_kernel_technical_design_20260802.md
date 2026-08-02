# Data Download 与 Unified DataView 稳定内核技术设计

> 状态：权威单一技术设计，尚未开发  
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
| Mixin 统一 | Mixin 按数据类型划分；`UnifiedDataView` 将所有类型组合成一个读取整体 |
| 读写语义 | `DataView` 只读缓存；具体 `DataSource` 独立下载；没有隐式联网读取 |
| 字段统一 | 每个 `(source, table)` 的字段映射只定义在一个 SourceBinding |
| 变与不变 | Stable Kernel 与 Extensions 分目录、分注册协议 |
| 开发顺序 | 先提交协议测试，再实现，再双跑，最后显式切换 |
| 首批验证 | 只做 Tushare、AKShare，不同时迁移其它 Source |
| 例行能力 | 先冻结 daily/weekly/monthly/backfill/repair/rematerialize/verify API |
| 依赖边界 | 项目内只依赖 `analysis_v2.core` 和 data 子系统自身 |
| 下载粒度 | v1 只下载整表范围，不向 Source 传字段列表 |
| 当前重点 | 先稳定 download 框架和 Data API，业务重构全部后置 |

框架稳定后，不因新增源、表、字段、字段映射修正或新计划而修改 Stable Kernel。

## 2. 三个清晰接口

### 2.1 UnifiedDataView：只读 Canonical

```text
允许：读取、过滤、列投影、panel 转换、snapshot、coverage
禁止：访问网络、调用 Source、下载文件、修改缓存、自动补缺
```

```python
from analysis_v2.data import TableQuery, UnifiedDataView

view = UnifiedDataView.open()
result = view.read(
    TableQuery(
        table="stock_daily",
        symbols=("000001.SZ",),
        start="2026-01-01",
        end="2026-07-31",
        columns=("close", "volume"),
        filters={"adjust": "qfq"},
    )
)
```

缓存不足时返回 `partial/missing` 和 Coverage，不自动联网。

### 2.2 DataSource：一个外部数据源的稳定抽象

`DataSource` 不是另一个客户端门面，而是 Tushare、AKShare 等具体源共同实现的抽象。

```python
class DataSource(ABC):
    name: str

    @final
    def download(self, request: DownloadRequest) -> DownloadReceipt:
        """统一执行校验、调用、状态转换、Raw 写入和 manifest。"""

    def capabilities(self) -> tuple[SourceBinding, ...]: ...
```

`download()` 是稳定模板方法。它根据 SourceBinding 找到具体数据类型 Mixin 中的 fetch 方法，
再统一处理 Raw Artifact。TushareSource/AKShareSource 只实现供应商调用，不各自复制落盘和
manifest 逻辑。

```text
允许：调用本 Source、分页、限频、重试、生成 Raw Artifact/manifest
禁止：读取或写入 Canonical、计算缓存缺口、跨源合并、调用业务模块
```

```python
from analysis_v2.data import DownloadRequest
from analysis_v2.data.sources import get_source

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

DataSource 不直接向业务返回来源不明的 DataFrame。成功、部分成功、空结果和失败都形成
manifest；有数据时形成 Raw 文件。

### 2.3 DataDownload：显式下载并生成 Canonical

```text
RoutinePlan
-> 检查 Canonical Coverage
-> 形成整表范围任务
-> DataSource.download
-> Raw Artifact
-> SourceBinding.normalize
-> MergeEngine
-> Canonical commit
```

下游需要新数据时显式执行：

```python
download.daily(...)
view.read(...)
```

禁止提供 `read_or_download()`、`cache_first`、`auto_fetch=True` 等混合接口。

### 2.4 禁止混合读取策略

稳定接口不提供 `cache_only/cache_first/live_only/refresh` 这类可能混合读写的策略：

```text
读取                    = UnifiedDataView
独立下载 Raw            = 具体 DataSource
下载并进入正式缓存      = DataDownload
```

调用方从对象和方法名即可判断是否联网、是否写文件。

## 3. 总体架构

```mermaid
flowchart TB
    Consumer["factors / signals / api / evaluation"] --> View["UnifiedDataView"]
    View --> Canonical["Canonical Cache"]

    CLI["CLI / Scheduler"] --> Coordinator["DataDownload Coordinator"]
    Coordinator --> Planner["RoutinePlan + DownloadPlanner"]
    Planner --> Registry["DataSourceRegistry"]
    Registry --> TS["TushareSource"]
    Registry --> AK["AKShareSource"]
    TS --> Raw["Raw Artifact Store"]
    AK --> Raw
    Raw --> Materializer["Normalize + Merge"]
    Materializer --> Canonical

    Contract["TableContract"] --> Planner
    Contract --> Materializer
    Binding["SourceBinding"] --> Registry
    Binding --> Materializer
```

## 4. 项目依赖边界

### 4.1 唯一允许的项目内依赖

```text
analysis_v2.data          -> analysis_v2.core
analysis_v2.data_download -> analysis_v2.data + analysis_v2.core
其它模块                   -> analysis_v2.data
CLI/Scheduler              -> analysis_v2.data_download
```

第三方 SDK 可以在 Source 插件内部延迟导入。

### 4.2 禁止依赖

`data` 和 `data_download` 禁止 import：

```text
factors, signals, timing_engine, backtesting, evaluation, factor_batch,
ml, scoring, visualization, api, cli_commands
```

`core` 不能反向 import `data`/`data_download`；`data` 不能 import `data_download`。

### 4.3 先建立机械看守

```python
def test_data_only_depends_on_core_and_itself(): ...
def test_data_download_only_depends_on_data_and_core(): ...
def test_core_does_not_import_data(): ...
def test_data_does_not_import_data_download(): ...
```

这些测试必须先于框架实现提交。

## 5. UnifiedDataView：将旧 Mixin 统一成整体

### 5.1 Mixin 按数据类型划分，不按 Source 划分

Mixin 是数据类型的能力契约，不代表 Tushare、AKShare 等数据源。建议首版类型如下：

| Mixin | 负责的数据类型 | 示例表 |
|---|---|---|
| `MarketDataMixin` | 量价、行情、复权、分钟数据 | `stock_daily`, `index_daily`, `stock_minute` |
| `FundamentalDataMixin` | 基本面、财报、估值、分红 | `financial_income`, `stock_valuation`, `dividend` |
| `ReferenceDataMixin` | 标的、交易日历、行业和成分 | `stock_info`, `trading_calendar`, `industry` |
| `MacroDataMixin` | 宏观、利率、汇率和商品 | `macro_indicator`, `bond_yield` |
| `NewsDataMixin` | 新闻原文和新闻元数据 | `news_flash`, `policy_news` |
| `EventDataMixin` | 交易事件和公司事件 | `dragon_tiger`, `block_trade`, `limit_up_pool` |
| `FundDataMixin` | 基金列表、净值和持仓 | `fund_list`, `fund_nav`, `fund_portfolio` |

一个具体 Source 实现其真实支持的多个 Mixin：

```python
class TushareSource(
    DataSource,
    MarketDataMixin,
    FundamentalDataMixin,
    ReferenceDataMixin,
    MacroDataMixin,
): ...


class AKShareSource(
    DataSource,
    MarketDataMixin,
    FundamentalDataMixin,
    ReferenceDataMixin,
    NewsDataMixin,
    EventDataMixin,
    FundDataMixin,
): ...
```

Mixin 定义该数据类型下的 Source 操作协议，返回 source-native payload，不读 Canonical：

```python
class MarketDataMixin:
    def fetch_stock_daily(self, request: DownloadRequest) -> SourcePayload:
        raise UnsupportedOperation

    def fetch_index_daily(self, request: DownloadRequest) -> SourcePayload:
        raise UnsupportedOperation


class FundamentalDataMixin:
    def fetch_stock_valuation(self, request: DownloadRequest) -> SourcePayload:
        raise UnsupportedOperation

    def fetch_financial_income(self, request: DownloadRequest) -> SourcePayload:
        raise UnsupportedOperation
```

具体 Source 只覆盖真实支持的方法。Mixin 默认的 `UnsupportedOperation` 是能力缺失，不计为
Source 故障；Registry 以 SourceBinding 为最终可调用清单。

Source 没有实现的 Mixin 就不声明；实现了某个 Mixin 也不代表支持该类型下的全部表，真实
支持范围仍由 SourceBinding 注册并由 Registry 校验。

### 5.2 UnifiedDataView 将所有类型组合为一个读取整体

下游不选择 Source，也不分别持有七个 Mixin 实例。UnifiedDataView 通过组合暴露完整能力：

```python
view.read(TableQuery(...))
view.market.stock_daily(...)
view.financial.income(...)
view.macro.series(...)
view.events.dragon_tiger(...)
```

这些 namespace 全部委托同一个 `read()`，不各自拥有 Router 或 Source。

### 5.3 冻结的读取协议

```python
@dataclass(frozen=True)
class TableQuery:
    table: str
    symbols: tuple[str, ...] | Literal["all"] | None = None
    start: str | None = None
    end: str | None = None
    columns: tuple[str, ...] | None = None
    filters: Mapping[str, Scalar] = field(default_factory=dict)
    as_of: str | None = None


class UnifiedDataView:
    def read(self, query: TableQuery) -> ReadResult: ...
    def coverage(self, query: TableQuery) -> CoverageReport: ...
    def snapshot(self, as_of: str | None = None) -> DataSnapshot: ...
```

`columns` 只是 Canonical 文件的读取投影，不是远程下载字段。

### 5.4 因子使用 DataSnapshot/PanelView

```python
snapshot = view.snapshot(as_of=run_context.as_of)
close = snapshot.panel("stock_daily", field="close", adjust="qfq")
pb = snapshot.panel("stock_valuation", field="pb_ratio")
```

PanelView 统一 symbol、date index、排序、主键去重、adjust 和缺口报告。因子不再各自 pivot。

### 5.5 旧因子兼容

现有 `self.data_source.get_stock_daily()` 暂不批量修改。`LegacyViewFacade` 只包装 DataView：

```text
旧 get_stock_daily -> TableQuery("stock_daily") -> UnifiedDataView.read
```

因子上下文中的 facade 永不联网。新因子声明 DataRequirement，直接读取 DataSnapshot。

## 6. Stable Kernel 与 Extensions

### 6.1 发布后不因扩展而修改的 Kernel

```text
data/query.py                 TableQuery / ReadResult / CoverageReport
data/view.py                  UnifiedDataView / DataSnapshot / PanelView
data/source.py                DataSource / DownloadRequest / DownloadReceipt
data/mixins.py                数据类型 Mixin 的稳定能力协议
data/contracts/base.py        TableContract / SourceBinding SPI
data/registry.py              扩展发现与校验
data_download/planner.py      Plan -> DownloadTask
data_download/artifacts.py    Raw Artifact / Manifest schema
data_download/materializer.py Normalize -> Merge -> Commit
data_download/coordinator.py  任务状态机与报告协议
```

可以修 bug 和优化内部实现，但新增源、表、字段时不能增加中央 if/elif 或 handler。

### 6.2 经常变化的 Extensions

```text
data/contracts/tables/<domain>.py    新表、新字段、schema version
data/sources/<source>.py             Source 请求、鉴权、错误修复
data/sources/<source>_bindings.py    字段映射、单位转换、能力声明
data/merge_policies/<table>.py       来源优先级和冲突容差
data_download/routines/*.py          例行目标配置
```

一个 Source 的代码量较小时，source 与 bindings 可以同文件；字段映射只能出现一次。

### 6.3 声明式注册

```python
@register_source("tushare")
class TushareSource(
    DataSource,
    MarketDataMixin,
    FundamentalDataMixin,
    ReferenceDataMixin,
): ...

@register_table("stock_daily")
STOCK_DAILY = TableContract(...)
```

Registry 校验未知表/字段、缺失主键、重复注册、错误方法绑定和 schema version，不维护中央
Source/表列表。

## 7. 字段在 Source 的一处按规范统一

### 7.1 唯一 SourceBinding

```python
TUSHARE_STOCK_DAILY = SourceBinding(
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
SourceBinding         拥有 source-native -> Canonical 映射
Source endpoint       拥有供应商请求方式
```

新增字段：Contract 加字段和版本；能提供的 binding 加映射；其它 Source 不改；随后整表 repair。

### 7.3 空值状态

```text
ABSENT          尚未被 Source 覆盖
VALID_NULL      Source 确认业务上为空
VALUE           有有效值
INVALID         有值但质量失败
UNKNOWN_LEGACY  旧缓存无法判断
```

不能只用 pandas NaN 判断是否需要补数。

## 8. Raw 与 Canonical 文件

### 8.1 Raw Artifact

```text
data_cache/raw/<source>/<table>/run_id=<run_id>/
├── part-00000.parquet|json
└── manifest.json
```

manifest 固定记录：版本、run/request id、source/table、规范化请求、时间、状态、行数、checksum、
raw schema fingerprint、binding version、错误类别和 `supersedes_request_id`。

Raw append-only。错误原始数据不原地覆盖；重新下载形成 revision 并声明替代关系。

### 8.2 Canonical

继续使用现有 `data_cache/market_data`。其它模块只能通过 DataView 读取，禁止读 Raw。

```text
read Raw -> verify checksum -> apply binding -> validate contract
-> lock partition -> read existing under lock -> merge
-> temp write -> validate -> atomic replace -> provenance manifest
```

所有正式 Canonical 新数据必须能追溯到 Raw request；旧数据标为 `legacy_canonical`。

### 8.3 修正方式

| 错误类型 | 操作 |
|---|---|
| Source 原始数据后来修订 | `refresh_raw` 生成新 Raw revision，再 materialize |
| 请求范围错误 | 修 Source 后重新下载，保留旧 Raw 证据 |
| 字段映射/单位错误 | 不联网，修 binding 后 `rematerialize` 旧 Raw |
| 合并策略错误 | 不联网，修 policy 后重建 Canonical |
| Canonical 文件损坏 | 从 Raw + manifest 重建 |

## 9. 远程只下载整表范围

### 9.1 v1 不设计字段级 SourceRequest

很多 API 不能指定返回字段。即使只缺一个字段，供应商仍返回完整表。因此请求固定为：

```python
DownloadRequest(
    source="tushare",
    table="stock_valuation",
    symbols=(...),
    start="2026-08-01",
    end="2026-08-01",
)
```

没有 `fields` 参数。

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
| `no_data` | 写 manifest，不写空 Canonical；有限 TTL 后可重试 |
| `authoritative_empty` | 标记本来为空，避免重复请求 |
| `unsupported` | 跳过 Source，不计故障 |
| `transient_error` | 有界重试后 fallback |
| `permanent_error` | 停止该 Source 任务并上报 |

### 10.3 MergeEngine

1. Existing 与 Candidate 主键取并集；
2. 缺行插入；ABSENT/INVALID 字段允许填充；
3. 低优先级 Source 不覆盖高优先级有效值；
4. 权威修订、质量失败或显式 repair 可覆盖；
5. 冲突超过容差时记录 conflict；
6. 旧缓存按 `legacy_canonical/protected` 处理；
7. 锁内重读后合并，防止并发丢更新。

## 11. 例行与维护 API 先冻结

### 11.1 Python API

```python
from analysis_v2.data_download import DataDownload

download = DataDownload.open()
download.daily(as_of="2026-08-02", dry_run=False)
download.weekly(as_of="2026-08-02", dry_run=False)
download.monthly(as_of="2026-08-31", dry_run=False)

download.backfill(
    tables=("stock_daily", "stock_valuation"),
    start="2010-01-01",
    end="2026-08-01",
    sources=("tushare", "akshare"),
    resume=True,
)

download.repair(
    table="stock_valuation",
    start="2026-01-01",
    end="2026-08-01",
    reason="missing_required_fields",
)

download.refresh_raw(
    source="tushare",
    table="stock_daily",
    start="2026-07-01",
    end="2026-07-31",
    reason="provider_revision",
)

download.rematerialize(
    table="stock_daily",
    raw_run_ids=("raw_run_id",),
    mapping_version="tushare-stock-daily-v2",
)

download.verify(
    table="stock_daily",
    date="2026-08-01",
    sources=("tushare", "akshare"),
)
```

### 11.2 CLI API

```bash
analysis-v2 data sync daily --as-of 2026-08-02 --dry-run
analysis-v2 data sync weekly --as-of 2026-08-02
analysis-v2 data sync monthly --as-of 2026-08-31
analysis-v2 data backfill --tables stock_daily,stock_valuation --start 2010-01-01 --end 2026-08-01 --sources tushare,akshare --resume
analysis-v2 data repair stock_valuation --start 2026-01-01 --end 2026-08-01 --reason missing_required_fields
analysis-v2 data raw refresh tushare stock_daily --start 2026-07-01 --end 2026-07-31 --reason provider_revision
analysis-v2 data materialize stock_daily --raw-run-id <run_id> --mapping-version tushare-stock-daily-v2
analysis-v2 data verify stock_daily --date 2026-08-01 --sources tushare,akshare
```

CLI 只是 Python API 薄包装。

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

## 12. Tushare/AKShare 首批验证

### 12.1 试点表

第一阶段只做：

| 表 | 验证点 |
|---|---|
| `stock_daily` | 全市场按日/按 symbol、OHLCV、adjust、主键合并 |
| `stock_valuation` | 字段覆盖差异、整表补字段、冲突 |

二者通过后再考虑 `index_daily`、`trading_calendar`、`financial_income`。在 TS/AK 未完全
通过前，不迁移 BaoStock、EastMoney、JoinQuant 等 Source。

### 12.2 固定 Fixture 与 live smoke

```text
tests/fixtures/data_sources/tushare/<table>/raw.*
tests/fixtures/data_sources/akshare/<table>/raw.*
```

CI 使用脱敏、固定 Raw fixture，不依赖网络。Live smoke 独立运行，只检查 Source API 是否
仍可调用；schema fingerprint 变化时提示修 binding/fixture。

### 12.3 独立双跑

```text
旧链路 -> temp/old_canonical
新链路 -> temp/new_canonical
```

比较主键、行数、schema/dtype、symbol/date/adjust、字段覆盖、数值容差、空值、provenance、
重跑幂等和并发写安全。双跑只写临时目录，不覆盖现有 market_data。

## 13. 测试先行和切换流程

### Phase A：先写失败的协议测试

1. DataView 永不联网/写文件；
2. DataSource 永不读写 Canonical；
3. import boundary；
4. Raw manifest；
5. SourceBinding 映射校验；
6. DownloadRequest 没有 fields；
7. no_data/partial/error；
8. MergeEngine 权威和并发规则；
9. routine API signature golden tests。

### Phase B：最小 Kernel

只实现 Query/View、Source/Artifact、Contract/Binding、Materializer/Merge、Plan/Coordinator；
不接业务，不修改默认入口。

### Phase C：Tushare 两表闭环

固定 fixture 完成从 Raw 到 DataView 的独立闭环。

### Phase D：AKShare 与多源

验证中文字段、单位、no_data、partial、补字段/主键和 conflict provenance。

### Phase E：daily/weekly/backfill/repair 双跑

全部运行于临时目录，性能和结果通过才接兼容层。

### Phase F：兼容接线

1. StorageDataSource 委托 DataView；
2. 因子 Context 设置 LegacyViewFacade；
3. 旧 DataFetcher/DataDownloader 委托 Coordinator；
4. 双写/双读观察一个周期；
5. 显式开关切换；
6. 随时能切回旧入口。

## 14. 对外兼容与语义收紧

保持旧因子 `get_*` 调用和返回形态；Storage/Session 缓存读取语义保持；现有 Canonical 路径
保持。仓库业务通过 Context 可以零改动。

但旧 AutoDataSource/顶层 `get_*` 的隐式“缓存失败后联网”不能成为最终稳定语义：

```text
缓存读取 -> UnifiedDataView
网络下载 -> 具体 DataSource / DataDownload
```

旧 AutoDataSource 保留一个稳定版本 shim 并告警；明确实时调用点改用具体 DataSource；退出 shim
前给出机械清单。这是为了让副作用可见而进行的一次性收紧。

## 15. 建议目录

```text
analysis_v2/data/
├── query.py
├── view.py
├── panel.py
├── source.py
├── mixins.py
├── registry.py
├── contracts/{base.py,tables/}
├── sources/{base.py,tushare.py,tushare_bindings.py,akshare.py,akshare_bindings.py}
├── merge_policies/
└── legacy/

analysis_v2/data_download/
├── artifacts.py
├── planner.py
├── materializer.py
├── merge.py
├── coordinator.py
├── reports.py
└── routines/{daily.py,weekly.py,monthly.py,backfill.py,repair.py,verify.py}
```

“一个文件一个源”落实在 `data/sources/`，基础设施文件不伪装成 Source。

## 16. 长期不变量

1. DataView 不联网、不写文件；
2. DataSource 不读写 Canonical；
3. 网络响应先形成 Raw Artifact；
4. Canonical 可追溯到 Raw 或 legacy migration；
5. 远程下载单位是整表范围；
6. Canonical schema 只在 TableContract；
7. Source 字段映射只在一个 SourceBinding；
8. data 子系统不依赖 core 之外的项目模块；
9. 新源/表/字段不修改 Stable Kernel；
10. 因子只读固定 DataSnapshot；
11. 日常任务默认不拉所有 Source；
12. Raw 修正通过 revision，不覆盖；
13. 映射错误通过 rematerialize，不重复联网；
14. TS/AK 双跑通过前不切换默认入口。

## 17. 实施顺序与本轮边界

```text
0. 评审并冻结公共接口
1. 写 Kernel/依赖/例行 API 测试
2. 实现最小 Kernel
3. Tushare 两表
4. AKShare 两表
5. 多源整表 merge + repair/rematerialize
6. 例行任务独立双跑
7. 兼容层接线
8. 临时目录验收和性能测试
9. 显式切换
10. 稳定后再迁移其它 Source
```

本轮只完善设计：不改代码、不创建缓存、不下载数据、不迁移因子、不改 Context/CLI，也不
移动 adapter。进入开发后的第一份交付必须是失败的协议测试和 TS/AK 固定 Raw fixture，
不是生产实现。
