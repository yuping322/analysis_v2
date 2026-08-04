# data_v2 与 data_download_v2 技术设计

> 状态：权威技术设计，尚未开发
> 日期：2026-08-03
> 取代：`data_download_view_stable_kernel_technical_design_20260802.md`

---

## 0. 五条核心逻辑

```text
1. 业务从 data_download 搬到 data —— data_download 只剩引擎
2. 每个 mixin 和它的 schema 合并 —— 一张表只描述一次
3. AbstractDataSource = 所有 mixin 自动合并的 view —— 外部只从这一处取数
4. 下载与读取分开 —— 下载可以切源，读取只读缓存文件
5. 本地算出来的数据 = 统一格式前的一次转换 —— 不是特殊表
```

下面是这五条的展开。

## 1. 业务搬家：data_download 只剩引擎

```text
data_v2            会变    新增一个源、新增一张表、改一个字段，都只动这里
data_download_v2   不变    做完之后，加源加表不再改这里一行代码
```

判断一个东西该放哪，只问：**新增一个数据源时它会不会改？**

现在的代码正好违反这条。`data_download/fetcher.py` 3881 行里有约 70 个
`_fetch_<table>`，每加一张表都要改这个文件。而其中大部分只是 8 行声明：

```python
@register_handler("financial_income")
def _fetch_financial_income(self, ctx):
    return self._fetch_and_store(
        "financial_income",
        lambda s, sd, ed: self._ds.get_financial(s, "income", period="quarterly"),
        ctx.symbols,
    )
```

这段话说的是"financial_income 怎么取数"——表的属性，不是引擎的属性。搬到表身上去。

留在引擎的是与表名无关的东西：调度、并发、限频、重试、增量跳过、切源、写分区、报告。

## 2. 一张表只描述一次，且不用一张一张写

同一张表的定义现在存在三处：

```text
analysis_v2/schemas/daily.py               STOCK_DAILY = CacheTable(schema={...})
analysis_v2/data/contracts/market_data.py  TableDef(name="stock_daily", schema={...})
analysis_v2/data/abstract_data_source.py   MarketDataMixin.__tables__ = _c_market_data.TABLES
```

前两个是同一份 schema 的字面拷贝（107 张表全部重叠、零差异），第三行只是把它们粘起来。

### 2.1 表定义保持数据形态，不重新表达一遍

`TableDef` 本来就是数据——107 个 dataclass 实例，含 schema、主键、分区列、plan、
限频、路由类别。它已经是超集（`schemas/base.py` 的 docstring 明说，且
`table_def_to_cache_table()` 已存在）。

**所以不需要把它翻译成另一种写法。** 删掉手写的 `CacheTable` 那份，`TableDef` 成为
唯一事实源，`mixin.py` 直接遍历它装配 view 和下载计划：

```text
107 个 TableDef  →  mixin.py 运行时装配  →  107 个 get_*  + 107 张表的下载计划
```

表声明代码：**0 行**。加一张表 = 加一个 `TableDef`，`ds.get_<new_table>()` 立即可用。

如果反过来把 107 张表生成成 `.py` 签入，加表就要重跑生成器再提交——那就兑现不了
"新增表读取零代码"这条验收标准。

### 2.2 mixin 里只放例外

domain 文件因此不再承载 schema，只承载**默认实现覆盖不了的部分**：

```python
# data_v2/domains/market.py —— 全部内容

class MarketDataMixin(DomainMixin):
    """行情域的例外"""

    def fetch_stock_daily(self, ctx: FetchContext):
        """三种复权 + 单日走全市场接口，默认编排不够用"""
        ...

    def get_stock_daily(self, symbol, start_date=None, end_date=None, adjust="qfq"):
        """symbol 传 list 时返回 dict，通用读法不够用"""
        ...
```

预计全仓 16 个 domain 文件加起来约 400 行：12 个自定义 `fetch_*`
（`stock_daily`、`dragon_tiger_detail`、`north_money`、`macro_indicator` 等）
和不到 10 个读取覆盖。其余 95 张表在 domain 文件里一个字都不出现。

"schema = mixin" 的目标是**一张表只描述一次**，这里达到了：描述在 `TableDef`，
mixin 只剩人真正需要写的东西。

### 2.2.1 双跑期 TableDef 和 mixin 分居两个文件——这是暂时的

严格地说，"schema = mixin" 现在还没有完全落地成"一个文件"：

```text
双跑期（P1–P5）  schemas/contracts/<domain>.py   TableDef 声明（旧引擎也要读）
                data_v2/domains/<domain>.py     DomainMixin 例外方法

P6 之后         data_v2/domains/<domain>.py     TableDef 声明 + DomainMixin 例外，同一个文件
```

`TableDef` 留在 `schemas/contracts/` 不是设计选择，是双跑期的硬约束：旧引擎
（`data/_registry.py::AutoRegistry`）和新引擎（`data_v2`）必须读**同一份**
`TableDef`，不能各存一份——那会退回 P0.1 刚消灭的"一张表两处定义"。
`schemas/` 是双方都能读、且零依赖的中立位置，只在迁移期承担这个角色。

P6 删除旧栈后，`schemas/contracts/` 没有继续独立存在的必要——`TableDef` 声明
应直接搬进 `data_v2/domains/<domain>.py`，和该域的 `DomainMixin` 例外方法
同处一个文件，"schema = mixin" 才算真正只有一个文件。这一步已写入迁移计划
P6（见 `docs/plans/data_v2_migration_plan_20260803.md`）。

双跑期的折中：`data_v2/domains/<domain>.py` 顶部显式 import 它管辖的
`TableDef`（而不是完全不提），至少让打开这一个文件的人知道这个域有哪些表，
不用跳去另一个文件才知道全貌：

```python
# data_v2/domains/market.py（双跑期）
from ..schemas.contracts.market_data import TABLES as MARKET_TABLES  # 本域表清单，显式可见

class MarketDataMixin(DomainMixin):
    def fetch_stock_daily(self, ctx: FetchContext): ...
    def get_stock_daily(self, symbol, start_date=None, end_date=None, adjust="qfq"): ...
```

### 2.3 静态可见性的代价

自动装配的 95 个 `get_*` 对 mypy 和 IDE 不可见。这不是新增的损失——现在
`session_cache.py`、`tushare_adapter.py`、`data/__init__.py` 已经在用 `__getattr__`
做同样的委托。两个可选缓解，按需要再上：

1. 生成 `.pyi` stub（107 × 3 行纯签名，比 2500 行声明轻一个量级），CI 校验与
   `TableDef` 同步；
2. 实现 `__dir__` 让 IDE 补全可用，加 `analysis-v2 data tables` 列出全部自动方法。

## 3. AbstractDataSource = 自动合并的 view

外部（因子、信号、评估、API）只认一个对象，不选源、不知道数据从哪来：

```python
ds = AbstractDataSource()          # 所有 mixin 自动合并
df = ds.get_stock_daily("000001.SZ", "2026-01-01", "2026-07-31")
```

### 3.1 读取实现是自动生成的，不手写

现在 `storage.py` 有 79 个 `get_*`，绝大多数是同一段代码：

```python
def get_repurchase_data(self, symbol=None, end_date=None, **kwargs):
    where = {}
    if symbol is not None: _add_symbol_where(where, symbol)
    dt_col = "announce_date"                       # ← 唯一的每表变量
    if end_date: where[dt_col] = (None, end_date)
    df = self._manager.read("repurchase", where=where, order_by=[f"{dt_col} DESC"])
    df["symbol"] = df["symbol"].apply(_infer_exchange_suffix)
    return _set_date_index(df, dt_col)
```

唯一的每表变量是时间列名，而它已经是 `Table.partition_by`。所以 view 的每个 `get_*`
可以由表声明直接生成：

```text
get_<table>(symbol, start_date, end_date)
  = manager.read(table, where=symbol + [partition_by 区间])
  → 按 primary_key 去重 → 以 partition_by 为 index → 返回
```

`AbstractDataSource` 因此不再是手写的 1600 行签名副本（现状是把各 mixin 已声明的
方法连 docstring 又抄一遍），而是把所有 mixin 的表扫一遍自动装配出来的门面。

只有少数表的读取形态确实不同，需要在 mixin 里手写覆盖：`get_stock_daily`
（symbol 为 list 时返回 dict）、`get_financial_batch`、`get_index_components`
（返回 list 不是 DataFrame）。目测 79 个里不超过 10 个。

### 3.2 mixin 的方法签名有两种实现，互不认识

```text
Mixin        声明 get_stock_daily 的签名 + stock_daily 的 schema
  ├─ View    自动实现：从缓存文件读                （不联网）
  └─ Source  手写实现：调 tushare/akshare SDK      （不读缓存）
```

两个实现族不共享继承链，不互相 import，不互相 fallback。这是防止退回旧
`AutoDataSource`"缓存读不到就偷偷联网"的唯一机制——那正是现在
`router.py` 1121 行在做的事，删掉。

## 4. 下载与读取分开

```text
读取   AbstractDataSource → 缓存文件        不联网、不切源、无副作用
下载   引擎 → Source → 缓存文件             联网、可切源、写文件
```

**下载可以切源**：一张表可以由多个 Source 提供，切换是引擎的调度决策（主源失败/
不支持/缺字段时换备源），不是 Source 自己的行为。现在 `akshare_adapter.get_stock_daily`
内部在腾讯/新浪/东方财富之间静默换路，不同上游的 amount/turnover 精度还不一样——
这类源内 fallback 全部剥离，拆成不同 Source 交给引擎调度。

**支持哪些表 = Source 实现了哪些 `get_*`**，不需要能力注册表。

**读取不切源**：只有缓存文件一个来源，读不到就是读不到，返回空并告诉调用方缺什么。
不存在"读的时候顺手下载"这条路径。

```python
# data_v2/sources/tushare.py
class TushareSource(Source):
    name = "tushare"
    def get_stock_daily(self, symbols, start, end, adjust="qfq"):
        ...   # 只做：调 SDK、字段重命名、单位换算、返回 DataFrame
```

Source 禁止：读写 `data_cache/`、跨源 fallback、增量判断、派生列计算。

## 5. 本地计算 = 统一格式前的一次转换

`limit_data`、`limit_up_pool`、`limit_down_pool` 是从 `stock_daily` 算出来的，
不是下载来的。但它们不需要任何特殊机制——因为**下载来的数据同样要转换**
（字段重命名、单位换算、`compute_missing_derived_fields`）。统一成一条链：

```text
输入 DataFrame  →  transform  →  统一格式  →  写分区
```

区别只在输入从哪来：

```python
stock_daily   = Table(..., source="remote")                    # 输入来自 Source
limit_up_pool = Table(..., source="stock_daily", transform=compute_limit_up_pool)
```

引擎不区分这两种：拿到 DataFrame → transform → 按 schema 规范 → 写。
`source="<表名>"` 的表在计划里排在上游表之后，仅此而已。

没有 `derived=True` 标记，没有"允许读缓存的特殊表"。

## 6. 目录

```text
analysis_v2/data_v2/
├── mixin.py                # Table / DomainMixin / View 自动装配 —— 唯一基础设施文件
├── tables/                 # 表定义（= 现 contracts/，格式不变）—— 加表改这里
│   ├── market.py           # 8 个 TableDef
│   ├── financial.py        # 14 个
│   └── ...                 # 共 16 个文件、107 个 TableDef
├── domains/                # 只放默认实现覆盖不了的例外 —— 约 400 行
│   ├── market.py           # fetch_stock_daily + get_stock_daily 覆盖
│   └── ...                 # 多数 domain 文件是空的或只有一两个方法
└── sources/                # 一个源一个文件 —— 加源改这里
    ├── tushare.py
    └── akshare.py

analysis_v2/data_download_v2/
├── plan.py       # 扫描所有 Table.plan → daily / bulk / event 计划
├── engine.py     # 调度、并发、限频、重试、增量跳过、切源、部分失败
├── context.py    # FetchContext + 编排 helper（symbol_batches / trading_days）
├── writer.py     # transform → 按 schema normalize → 分区 upsert（复用 core/store）
├── raw.py        # 落原始响应（可选开关）
├── report.py     # result.json / report.md / manifest.json
└── cli.py
```

### 6.1 默认实现覆盖大多数表

`DomainMixin` 提供默认取数编排：按 symbol 分批调 `get_<table>`，并发数取
`TableDef.sync.workers`。现有 67 个自定义 handler 里约 55 个只是这个模式的重复书写，
搬过来一行都不用写——表定义里加一个 `call` 就够（仅当能力方法名与表名不同时）：

```python
# data_v2/tables/financial.py —— 就是现在的 contracts/financial.py，格式不变
TableDef(
    name="financial_income",
    schema={...},
    primary_key=["symbol", "report_date"],
    partition_by="report_date",
    sync=(SyncSpec(plan="bulk", stage=2, workers=2),),
    provider_method="get_financial",     # 已有字段，不新增概念
)
# domains/financial.py 里没有 financial_income 的任何代码
```

真正要手写 `fetch_*` 的是那十来张有特殊逻辑的表：`stock_daily`（三种复权）、
`dragon_tiger_detail`（两段式）、`north_money`、`macro_indicator`。

### 6.2 引擎里不出现表名

这是"做完不再动"的唯一验收标准，可机械检查：

```python
def test_engine_contains_no_table_names():
    src = read_all("analysis_v2/data_download_v2/")
    for name in all_table_names():        # 107 张
        assert name not in src
```

再加一条：新增一个 dummy source + dummy table 的 fixture，断言引擎目录 git diff 为空。

现有 `fetcher.py` 的通用能力全部保留搬进引擎，不重写：`_should_skip`、
`_incremental_range`、`_upsert_write`、`_fetch_and_store` 的并发路径、限频、
`_get_trading_days`、`fill_gaps`、`verify_completeness`。

### 6.3 raw 落盘

引擎在写分区前把 Source 的原样返回落一份：

```text
data_cache/raw/<source>/<table>/<date>/data.parquet + manifest.json
```

manifest 记 `status`（ok / empty / unsupported / error）+ 行数 + 时间 + 范围。
字段映射改错时不用重新联网拉历史；`status` 让"下过但确实没数据"和"根本没下过"
可区分。引擎里约 20 行加一个开关，不给每张表增加负担。

## 7. 迁移映射

| 现有位置 | 行数 | 新位置 |
|---|---:|---|
| `data/contracts/<domain>.py` 的 `TableDef` | ~2500 | `data_v2/tables/<domain>.py`（git mv，格式不改） |
| `schemas/<freq>.py` 的 `CacheTable` | ~1500 | 删除（`TableDef` 是超集，已有转换函数） |
| `data/abstract_data_source.py` 的 mixin 签名 | 3020 | 删除；`AbstractDataSource` 改为遍历 `TableDef` 自动装配 |
| `data/storage.py` 的 79 个 `get_*` | 1968 | 自动生成，约 10 个手写覆盖 |
| `data/router.py` 的隐式联网 fallback | 1121 | 删除 |
| `data/<source>_adapter.py` 的 `get_*` | ~30000 | `data_v2/sources/<source>.py`（剥掉缓存读取与 fallback） |
| `data_download/fetcher.py` 的 `_fetch_<table>` | ~2500 | `domains/` 的 `fetch_<table>`，约 55 个直接删除 |
| `data_download/fetcher.py` 的通用能力 | ~1400 | `data_download_v2/engine.py` + `context.py` |
| `data_download/plans.py` | 181 | `data_download_v2/plan.py`（仍从 `Table.plan` 派生） |
| `data_download/normalizers.py` + `data_writer.py` | 832 | `data_download_v2/writer.py` |

`session_cache.py`（2083 行）本轮不动，继续作为 view 之上的内存缓存层。

## 8. 验收标准

三条，不成立就是设计失败：

1. **新增一个源**：只加 `data_v2/sources/<new>.py`。其它文件零改动。
2. **新增一张表**：只在 `data_v2/tables/<domain>.py` 加一个 `TableDef`。
   引擎零改动，domain 文件零改动，不跑任何生成器。
3. **读取零手写**：加完表后 `ds.get_<new_table>(...)` 直接可用，不写读取代码。

第 2、3 条合起来意味着：107 张表的声明代码是 0 行，domain 文件里只出现例外。

## 9. 已知的坑

1. **第 3 条比前几版的改动大**。上一版我写的是"读取侧本轮不动"，自动 view 意味着
   `storage.py` + `router.py` 的读路径被替换（约 3000 行删除）。收益是最大的一块
   重复消失，但必须逐 domain 与旧读路径对拍，不能一次切换。
2. **AKShare 源内 fallback** 拆成多个 Source 会让那 6477 行的搬迁变累。不拆的话
   "Source 只做远程调用、切源归引擎"就是假的。这是本次重构最重的一块体力活。
3. **复权**：`stock_daily` 主键含 `adjust`，一张表存三份复权数据是现状，沿用。
   改成 raw OHLCV + adj_factor 是读取侧的独立议题，本轮不碰。
4. **事件型 12 张表**继续按需拉取，`plan="event"` 不进 daily。
5. **107 张表不是一次搬完**，按 domain 迁移，每个 domain 迁完对拍一次。

## 10. 顺序

```text
1. data_v2/mixin.py：Table / DomainMixin / View 自动装配        约 300 行
2. data_download_v2：从 fetcher.py 抽通用能力，不带任何表名     约 600 行
3. 迁 market 域（8 张表）+ tushare 一个源，下载与读取端到端跑通
4. 加 akshare，验证切源发生在引擎而非 Source 内部
5. 逐个 domain 迁移，每个 domain 与旧链对拍（主键集合、行数、dtype、数值容差）
6. 全部迁完后删 contracts/、schemas/、fetcher.py、router.py，
   data_v2 → data、data_download_v2 → data_download 改名
```

第 2 步做完就固定引擎。此后每迁一个 domain 若发现需要改引擎，说明抽象漏了，
记下来集中评估，不要顺手加表名分支——那正是 `fetcher.py` 长到 3881 行的路径。

## 11. 不变量

1. `data_download_v2` 源码中不出现任何表名或源名；
2. 一张表只描述一次（一个 `TableDef`），且不需要为它写声明代码以外的任何东西；
3. View 只读缓存，不联网、不切源；Source 只联网，不读缓存、不 fallback；
4. 切源、重试、限频、增量、并发全在引擎；
5. 新增源只改 `sources/`，新增表只改 `domains/`，读取代码不用写；
6. 下载来的和本地算的走同一条 transform → 统一格式链；
7. 迁移期间新旧链并存，任何时刻只有一条链在写。
