# data_v2 与 data_download_v2 技术设计

> 状态：权威技术设计，尚未开发
> 日期：2026-08-03
> 取代：`data_download_view_stable_kernel_technical_design_20260802.md`

---

## 1. 切分依据：变的是什么

```text
data_v2            会变    新增一个源、新增一张表、改一个字段，都只动这里
data_download_v2   不变    做完之后，加源加表不再改这里一行代码
```

判断一个东西该放哪，只问一句：**新增一个数据源时它会不会改？**

会改 → data_v2。不会 → data_download_v2。

现在的代码正好违反这条：`data_download/fetcher.py` 3881 行里有约 70 个
`_fetch_<table>` 方法，每加一张表就要改这个文件。而其中大部分只是 8 行声明：

```python
@register_handler("financial_income")
def _fetch_financial_income(self, ctx):
    return self._fetch_and_store(
        "financial_income",
        lambda s, sd, ed: self._ds.get_financial(s, "income", period="quarterly"),
        ctx.symbols,
    )
```

这段话的内容是"financial_income 这张表怎么取数"——是表的属性，不是引擎的属性。
它必须搬到表自己身上去。

## 2. schema = mixin

现状是同一张表的 schema 存在两份字面拷贝：

```text
analysis_v2/schemas/daily.py            STOCK_DAILY = CacheTable(schema={...})
analysis_v2/data/contracts/market_data.py  TableDef(name="stock_daily", schema={...})
analysis_v2/data/abstract_data_source.py   MarketDataMixin.__tables__ = _c_market_data.TABLES
```

三个文件描述同一件事，靠 `__tables__ = contracts.TABLES` 粘起来。新版取消这层粘合：

**一个 domain 文件 = 一个 Mixin = 该领域全部表的 schema + 能力接口 + 取数编排。**

`contracts/` 和 `schemas/` 两个包在迁移完成后都消失，schema 只写在 mixin 类体里。

现有 16 个 domain、107 张表，一对一搬过去，不重新划分领域。

## 3. data_v2 结构

```text
analysis_v2/data_v2/
├── mixin.py                # Table / DomainMixin 基类（唯一基础设施文件）
├── domains/                # 一个领域一个文件 —— 加表改这里
│   ├── market.py           # 8 张：stock_daily, market_spot, call_auction ...
│   ├── valuation.py        # 5 张
│   ├── financial.py        # 14 张
│   ├── macro.py            # 15 张
│   ├── news_event.py       # 12 张
│   └── ...                 # 共 16 个文件
└── sources/                # 一个源一个文件 —— 加源改这里
    ├── tushare.py
    ├── akshare.py
    └── ...
```

### 3.1 domain 文件：三样东西写在一处

```python
# data_v2/domains/market.py

class MarketDataMixin(DomainMixin):
    """行情域"""

    # ① schema —— 原 contracts/market_data.py + schemas/daily.py，合并为一份
    stock_daily = Table(
        schema={
            "symbol": "string", "date": "date",
            "open": "float64", "high": "float64", "low": "float64",
            "close": "float64", "pre_close": "float64",
            "change": "float64", "change_pct": "float64",
            "volume": "float64", "amount": "float64",
            "turnover_rate": "float64", "adjust": "string",
        },
        primary_key=["symbol", "date", "adjust"],
        partition_by="date",
        plan=Sync(plan="daily", stage=1, symbols="all", start="2020-01-01", workers=4),
    )

    # ② 能力接口 —— source 实现这个方法就代表支持这张表，不实现就是不支持
    def get_stock_daily(
        self, symbols: list[str], start: str, end: str, adjust: str = "qfq"
    ) -> pd.DataFrame: ...

    # ③ 取数编排 —— 原 fetcher._fetch_stock_daily，可选；不写就用默认实现
    def fetch_stock_daily(self, ctx: FetchContext) -> Iterator[pd.DataFrame]:
        for adj in ctx.missing_values("adjust", ADJUST_TYPES):
            for batch in ctx.symbol_batches(size=30, whole_market_if_single_day=True):
                df = self.get_stock_daily(batch, ctx.start, ctx.end, adjust=adj)
                yield df.assign(adjust=adj)
```

三者靠命名对齐：表名 `stock_daily` → 能力 `get_stock_daily` → 编排 `fetch_stock_daily`。
不需要注册表、装饰器或 binding 对象。引擎按名字找，找不到 `fetch_*` 就用默认实现。

### 3.2 默认实现覆盖大多数表

`DomainMixin` 提供一个默认 `fetch`：按 symbol 分批调 `get_<table>`，并发数取自
`Table.plan.workers`。现有 70 个 `_fetch_*` 里约 55 个只是这个模式的重复书写，
搬过来之后**一行都不用写**：

```python
class FinancialMixin(DomainMixin):
    financial_income = Table(
        schema={...},
        primary_key=["symbol", "report_date"],
        partition_by="report_date",
        plan=Sync(plan="bulk", stage=2, workers=2),
        call=lambda src, s, ctx: src.get_financial(s, "income", period="quarterly"),
    )
    # 没有 fetch_financial_income —— 默认实现够用
```

`call` 只在"能力方法名与表名不同"时需要（如 `financial_income` 走 `get_financial`）。
真正需要自定义 `fetch_*` 的是那十来张有特殊逻辑的表：`stock_daily`（三种复权）、
`limit_data` / `limit_up_pool`（本地计算）、`dragon_tiger_detail`（两段式）、
`north_money`、`macro_indicator`。

### 3.3 source 文件：只有远程调用

```python
# data_v2/sources/tushare.py

class TushareSource(Source):
    name = "tushare"

    def get_stock_daily(self, symbols, start, end, adjust="qfq"):
        ...   # 只做：调 SDK、字段重命名、单位换算、返回 DataFrame

    def get_financial(self, symbol, kind, period):
        ...
```

允许：调 SDK、分页、限频、字段重命名、单位换算。
禁止：读写 `data_cache/`、跨源 fallback、增量判断、派生列计算、import 除
`core` / `data_v2.mixin` 外的项目模块。

**支持哪些表 = 实现了哪些 `get_*`**，不再有 `__tables__`、能力注册表或
`ProviderBinding`。旧 adapter 里"缓存读不到就联网、这个源失败换那个源"的
fallback 全部剥离——换源是引擎的调度决策，不是源自己的行为。

## 4. data_download_v2 结构

```text
analysis_v2/data_download_v2/
├── plan.py       # 扫描所有 Table.plan → daily / bulk / event 计划
├── engine.py     # 调度、并发、限频、重试、增量跳过、换源、部分失败
├── context.py    # FetchContext + 编排 helper（symbol_batches / missing_values / trading_days）
├── writer.py     # 按 Table.schema normalize → 分区 upsert（复用 core/store）
├── raw.py        # 落原始响应（可选开关）
├── report.py     # result.json / report.md / manifest.json
└── cli.py
```

一次同步的全过程：

```text
plan.expand(name, as_of)                # 从 Table.plan 派生任务，不含表名常量
  → engine 对每个 Table：
      增量判断（跳过已有分区）
      按 plan.workers 并发
      调 mixin.fetch_<table>(ctx) 或默认实现
      → raw.save(原样响应)
      → writer.write(df, table)         # 用 table.schema 规范类型、按主键 upsert
  → report 三件套
```

引擎里**不允许出现任何表名或源名字符串**。这是可机械检查的硬边界，也是"做完不再动"
的唯一验收标准：

```python
def test_engine_contains_no_table_names():
    src = read_all("analysis_v2/data_download_v2/")
    for name in all_table_names():        # 107 张
        assert name not in src
```

现有 `fetcher.py` 里那些通用能力全部保留、搬进引擎，不重写：`_should_skip`、
`_incremental_range`、`_upsert_write`、`_fetch_and_store` 的并发路径、限频、
`_get_trading_days`、`fill_gaps`、`verify_completeness`。

### 4.1 raw 落盘

引擎在写分区前把源的原样返回落一份：

```text
data_cache/raw/<source>/<table>/<date>/data.parquet + manifest.json
```

manifest 记 `status`（ok / empty / unsupported / error）+ 行数 + 时间 + 范围。
好处是字段映射改错时不用重新联网拉历史；`status` 让"下过但确实没数据"和
"根本没下过"能区分。这是引擎里一个约 20 行的文件加一个开关，不给每张表增加负担。

## 5. 迁移映射

| 现有位置 | 新位置 |
|---|---|
| `data/contracts/<domain>.py` 的 `TableDef` | `data_v2/domains/<domain>.py` 的 `Table` 类属性 |
| `schemas/<freq>.py` 的 `CacheTable` | 同上（两份合并为一份） |
| `data/abstract_data_source.py` 的 Mixin `get_*` 签名 | `data_v2/domains/<domain>.py` 的 `DomainMixin` |
| `data/<source>_adapter.py` 的 `get_*` | `data_v2/sources/<source>.py`（剥掉缓存读取与 fallback） |
| `data_download/fetcher.py` 的 `_fetch_<table>` | `data_v2/domains/<domain>.py` 的 `fetch_<table>`，多数删除 |
| `data_download/fetcher.py` 的通用能力 | `data_download_v2/engine.py` + `context.py` |
| `data_download/plans.py` | `data_download_v2/plan.py`（仍从 `Table.plan` 派生） |
| `data_download/normalizers.py` + `data_writer.py` | `data_download_v2/writer.py` |
| `data/router.py` 的隐式联网 | 删除。读缓存走 `StorageDataSource`，联网走引擎 |

`data/` 里的读取侧（`storage.py`、`session_cache.py`、`panel_loader.py`）本轮不动，
新链写出的分区布局与现在一致，因子代码零改动。

## 6. 验收标准

这两条如果不成立，设计就是失败的：

**新增一个源** —— 只加 `data_v2/sources/<new>.py` 一个文件，实现若干 `get_*`。
其它文件零改动，包括 `data_download_v2/` 全部、其它 source、所有 domain。

**新增一张表** —— 只在对应 `data_v2/domains/<domain>.py` 加一个 `Table` 声明
（外加至少一个 source 实现 `get_<table>`）。`data_download_v2/` 零改动。

写成测试：新增一个 dummy source 和 dummy table 的 fixture，断言引擎目录的
git diff 为空。

## 7. 已知的坑

1. **AKShare 内部 fallback**：现有 `akshare_adapter.get_stock_daily` 里有腾讯/新浪/
   东方财富多路 fallback，不同上游的 amount/turnover 精度不同。搬进
   `sources/akshare.py` 时按实际上游拆成不同 source，不要保留源内部的静默换路。
2. **复权**：`stock_daily` 主键含 `adjust`，一张表存三份复权数据是现状。新版沿用，
   不在这一轮改口径——改成 raw OHLCV + adj_factor 是读取侧的独立议题。
3. **本地计算的表**：`limit_data`、`limit_up_pool`、`limit_down_pool` 是从 stock_daily
   算出来的，不是下载来的。它们的 `fetch_*` 会读缓存——这是唯一允许 domain 读缓存的
   场景，需在基类上显式标记 `derived=True`，不要让它变成普遍做法。
4. **事件型 12 张表**继续按需拉取，`plan="event"` 不进 daily。
5. **107 张表不是一次搬完**。按 domain 迁移，每搬一个 domain 跑一次新旧对拍。

## 8. 顺序

```text
1. data_v2/mixin.py：Table / DomainMixin / 默认 fetch —— 约 200 行
2. data_download_v2：从 fetcher.py 抽通用能力，不带任何表名 —— 约 600 行
3. 迁 market 域（8 张表）+ tushare 一个源，端到端跑通
4. 加 akshare，验证换源调度在引擎侧而非源内部
5. 逐个 domain 迁移，每个 domain 与旧链对拍（主键集合、行数、dtype、数值容差）
6. 全部迁完后删除 contracts/、schemas/、fetcher.py，
   data_v2 → data、data_download_v2 → data_download 改名
```

第 2 步做完就该固定引擎。此后每迁一个 domain，如果发现需要改引擎，说明抽象漏了，
应该记下来集中评估，而不是顺手加一个表名分支——那正是 `fetcher.py` 长到 3881 行的路径。

## 9. 不变量

1. `data_download_v2` 源码中不出现任何表名或源名；
2. 一张表的 schema 只写在一个 domain 文件里；
3. source 只做远程调用，不读写 `data_cache/`，不做跨源 fallback；
4. 换源、重试、限频、增量、并发全在引擎；
5. 新增源只改 `sources/`，新增表只改 `domains/`；
6. 网络响应先落 raw，再写分区表；
7. 迁移期间新旧链并存，任何时刻只有一条链在写。
