# 表契约与派发收敛方案（2026-09-02）

## 0. 这份方案要解决什么

原始提案（"让 `TableDef` 自己带 `read()`，删掉 `DomainMixin` 这一层"）想拿三个收益：

1. 一处看完一张表（schema / 怎么读 / 怎么下载 / 有什么特殊）
2. 加一张表只改一个文件
3. 删掉中间层，减少间接

这三个收益是真的，痛点也是真的。但**实现手段不成立**——它要求 `analysis_v2.schemas`
反向依赖 `core` / `data`，而这一层的零依赖性质被 `tach.toml` 和两个 AST 测试钉死，
且 2026-08-15 已经因为同一个位置（`contracts/market_data.py` 的 `transform=` 回调）
出过一次事故（见 `schemas/base.py:139` 与 `tests/test_schemas_zero_dependency.py` 的
模块 docstring）。

本方案用**不动分层**的手段拿同样的三个收益，并且在核实代码的过程中发现了 5 处
需要处理的问题（§3 的 B1–B5）：B1/B2/B3/B5 是真实缺陷，已修；B4 初次核实时误判，
Step 5 复核后发现其中一半根本不是缺口（见 §3 B4 与 §8 执行记录），只需要一条
更准确的回归测试，不需要改代码。

## 1. 实测基线（2026-09-02，脚本核实非估算）

| 项 | 实测值 |
|---|---|
| `TableDef` 总数 | 107（`access`：local 105 / live_cached 2 / **live 0**） |
| `OperationDef` 总数 | 19 |
| `domains/` 覆盖方法 | 48（`get_*` 47 + `fetch_*` 1） |
| 跨 mixin 重名 | 0 |
| tushare fetcher 覆盖表 | 76 |
| akshare fetcher 覆盖表 | 43 |
| **两个源都有 fetcher 的表** | **25** |
| 有 `sync` 计划但无任何 fetcher 的表 | 4 |

`domains/` 的 48 个覆盖，逐个核实后的分类：

- **1 个是可证明的死代码**：`domains/valuation.py::get_valuation`
- **47 个是真实现**，其中约 20 个结构上**不属于任何单张表**，`TableDef.read()` 无处安放：
  - `get_financial(symbol, table="income"|"balance"|"cashflow", period)` —— 运行时在 3 张表间选
  - `UnimplementedDataMixin` 的 15 个方法 —— **没有对应的 `TableDef`**
  - `get_st_stocks`/`get_industry_list` → `list[str]`，`get_stock_info`/`get_stock_industry` → `dict`，
    `get_trading_calendar` → `DatetimeIndex`
  - `fetch_stock_daily` —— 是**写**编排（三种复权各 fetch 一次写同一张表），不是读

所以 `domains/` 删不掉，"净减 1000 行"不成立；这不是方案没做好，是问题本身不是那个形状。

## 2. 硬约束（方案不得触碰）

### C1 `analysis_v2.schemas` 零依赖

`tach.toml:16` `depends_on = []`；`tests/test_schemas_zero_dependency.py` 用 AST 静态扫描，
**函数体内的延迟 import 一样会被抓到**。任何把 `StoreManager` / `pd.DataFrame` /
`TushareSource` 带进 `schemas/` 的写法都会当场红。

### C2 `DomainMixin` 同时是读和写两侧的覆盖入口

`data_download/engine.py:92` 也吃 mixin 类，找 `fetch_<table>` 静态方法
（`download_and_write(..., domains=[...])`，见 `tests/data/test_domain_dispatch.py`）。
原提案只处理了读侧。

### C3 源 × 表是二维的

25 张表同时有 tushare 和 akshare 的 fetcher。把 fetcher 挂成 `TableDef.fetch_from_<source>`
字段，等于把笛卡尔积摊到一个 dataclass 上：现状"加一个新数据源"= 新增一个
`_<source>_<domain>.py` + 一个 `FETCHERS` dict、**不动任何 TableDef**；改后 = 改所有相关
TableDef。**写侧本方案不动。**

### C4 `TableDef` 是 `@dataclass(frozen=True)`

新增字段必须是不可变类型（`tuple`/`str`/`bool`），不能是 `dict`/`list`。

## 3. 核实过程中发现的 5 处问题

这 5 处都不是本次重构引入的，是现状里埋着的（B4 例外——见该节，实现阶段
复核发现其中一半是初次核实时的误判，不是真实缺陷）。

### B1 8 处 `OperationDef` 被 mixin 覆盖静默遮蔽

`View.__getattr__`（`data/mixin.py:432`）的查找顺序是 mixin → TableDef → provider_method →
OperationDef。以下 8 个方法名两边都声明了，mixin 永远赢：

| 方法 | mixin | OperationDef 声明处 |
|---|---|---|
| `get_below_net_asset_stat` | `UnimplementedDataMixin`（空壳） | `contracts/auxiliary.py` |
| `get_index_implied_vol` | `UnimplementedDataMixin`（空壳） | `contracts/macro.py` |
| `get_management_holdings` | `UnimplementedDataMixin`（空壳） | `contracts/shareholder.py` |
| `get_peer_comparison` | `UnimplementedDataMixin`（空壳） | `contracts/valuation.py` |
| `get_limit_up_pool_detailed` | `UnimplementedDataMixin`（抛错） | `contracts/trading_event.py` |
| `get_financial_batch` | `FinancialDataMixin`（**真实现**） | `contracts/financial.py` |
| `get_industry_list` | `IndexIndustryDataMixin`（**真实现**） | `contracts/index_industry.py` |
| `get_stock_industry` | `IndexIndustryDataMixin`（**真实现**） | `contracts/concept.py` |

这**正是 `domains/unimplemented.py` docstring 里记录的 `get_esg_rating` 那个 bug**（空壳抢先
命中，永远拿到空结果而不是真实数据）——那次是发现一个改一个，这 8 个是同一个模式的剩余存量。

今天没有实际损害：`live_operations.py::NewStackLiveOperations.call()` 对这 8 个方法全部
`raise ValueError`（`_get_*` 实现只有 9 个，不含这 8 个）。但这是**定时炸弹**：谁哪天在
`live_operations.py` 里补上 `_get_industry_list`，mixin 会静默继续赢。

后 3 个更直接：mixin 才是真实现（读本地表），把它们声明成 `OperationDef`（"没有本地表意义
的实时方法"）本身就是错的。

### B2 3 张 financial 表 `provider_method` 撞名，兜底解析静默取错表

`financial_income` / `financial_balance` / `financial_cashflow` 的 `provider_method` **都是**
`get_financial`。两处独立代码都用"先到先得"收敛：

- `data/mixin.py:420` `if pm and pm not in self._provider_method_index`
- `data_quality/_new_stack_shim.py:50` `out.setdefault(table.provider_method, name)`

实测 `View._provider_method_index["get_financial"]` → **`financial_balance`**。今天被
`FinancialDataMixin.get_financial` 遮住所以无害；一旦那个覆盖被删（正是原提案的目标），
`view.get_financial(symbol)` 会**静默返回资产负债表而不是利润表**，不报错。

### B3 2 张表 `storage_entity_col` 与真实列不符

`industry_news_sentiment` / `concept_sentiment` 的 `storage_entity_col` 是默认值 `"symbol"`，
但两张表的 schema 里**根本没有 `symbol` 列**（pk 分别是 `[industry, date]` / `[concept, date]`）。
走通用 `_default_reader` 会生成 `where["symbol"]=...`。今天被 `NewsEventDataMixin` 遮住所以
无害。同一个文件里 `contracts/news_event.py` 已有 3 处正确写法（`storage_entity_col=None`）。

### B4 4 张表有 `sync` 下载计划但没有 tushare/akshare fetcher（**Step 5 复核已推翻一半**）

初次核实（只查了 `tushare.py`/`akshare.py` 两个 `DownloadSource`）时判定
`call_auction`、`stk_limit_price`、`concept_sentiment`、`industry_news_sentiment`
四张表"有 sync 计划但无任何 fetcher"。Step 5 实现覆盖矩阵测试时发现这个
判断只对前两张成立——`concept_sentiment`/`industry_news_sentiment` 其实由
`cli_commands/data.py::_LOCAL_AGGREGATE_TABLES` 路由到
`data/news/sector_aggregator.py::aggregate_industry_sentiment`/
`concept_extractor.py::compute_concept_heat` 做本地聚合计算，是一条真实
在跑的取数路径，只是不经过 `_DOMAIN_FETCHERS` 分发，所以没被最初的
`tushare_supported() | akshare_supported()` 两源并集覆盖到。

修正后真正的缺口只有 `call_auction`、`stk_limit_price` 两张，且都是已知、
有据可依的不支持（Tushare 无权限 / 无实现，见 ADR-0010 与
`sources/tushare.py` 文件头）——**不是本方案要修的 bug**，Step 5 的覆盖
矩阵测试改成三路覆盖（tushare ∪ akshare ∪ local_aggregate）+ 这两张的
白名单，本身即是交付物，不需要额外的代码修复。

### B5（次要）`View.__dir__` 漏掉三类方法

`data/mixin.py:461` 只列 `get_<table.name>`，不含 mixin 覆盖、`provider_method` 别名
（如 `get_valuation`）、`OperationDef`（如 `get_realtime_news`）。`hasattr` 能过，
`dir()`/补全看不到。

## 4. 方案

六步，每步独立可提交、可回滚，按顺序做。

### Step 0 — 派发快照测试（安全网）

**动机**：后面每一步都在动派发，需要一个能一眼看出"谁的解析路径变了"的基线。

**新增** `tests/data/test_view_dispatch_snapshot.py`：

```python
_ORIGIN = {"override", "table", "provider_method", "operation"}

def _origin(view, name: str) -> str:
    """不调用方法，只判断它会解析到哪一段。"""
    if name in view._overrides:            return "override"
    if name[4:] in view._table_defs:       return "table"
    if name in view._provider_method_index: return "provider_method"
    if name in view._operation_defs:       return "operation"
    return "missing"

EXPECTED: dict[str, str] = {          # 全量冻结，共 ~170 项
    "get_stock_daily": "override",
    "get_valuation": "override",
    ...
}

def test_dispatch_map_is_frozen():
    view = build_production_view(...)   # 用 tmp base_dir，不碰真实 data_cache
    actual = {n: _origin(view, n) for n in sorted(_all_resolvable_names(view))}
    assert actual == EXPECTED
```

**验收**：`pytest tests/data/test_view_dispatch_snapshot.py -v` 绿。
此后任何一步改动，这个测试的 diff 就是"派发发生了什么变化"的完整清单。

---

### Step 1 — 裁决 8 处 `OperationDef`/mixin 重名（修 B1）

**判据**：`OperationDef` 的语义是"没有本地表意义、每次调用都联网的方法"
（`schemas/base.py::OperationDef` docstring）。**读本地表的方法不是 OperationDef；
从来没有实现过的方法也不是 OperationDef。**这 8 个都不满足判据，所以裁决一致：
**删 `OperationDef` 声明，保留 mixin 覆盖。**

**调用点核实**（已跑，非推测）：

| 方法 | mixin 行为 | 真实调用点 | 若改走 OperationDef 会怎样 |
|---|---|---|---|
| `get_financial_batch` | 读 3 张 financial 表 | 多处 | 读本地表，本就不该是 OperationDef |
| `get_industry_list` | 读 `industry` 表 | 多处 | 同上 |
| `get_stock_industry` | 读 `industry` 表 | 多处 | 同上 |
| `get_below_net_asset_stat` | 空 DataFrame | 0 | — |
| `get_peer_comparison` | 空 DataFrame | 0 | — |
| `get_limit_up_pool_detailed` | `NotImplementedError` | 0 | — |
| `get_index_implied_vol` | 空 DataFrame | `factors/macro.py:321` | **会破坏因子**：`_make_derived`（`factors/macro.py:59`）不包 try，`live_source.call()` 的 `ValueError` 会直接冒出来；而该因子的 `detail` 明确承诺"数据源不可用时返回空 Series" |
| `get_management_holdings` | 空 DataFrame | `signals/events.py:498` | 在 `try/except Exception` 内，能降级，但会把正常的"无数据"变成一条异常日志 |

后两行是把"删空壳、走 OperationDef"这条路否掉的直接证据——**保留空壳是正确答案，
不是保守**。

**改什么**：

1. 从 contracts 删掉这 8 个 `OperationDef` 声明：
   `contracts/financial.py`（`get_financial_batch`）、
   `contracts/index_industry.py`（`get_industry_list`）、
   `contracts/concept.py`（`get_stock_industry`）、
   `contracts/auxiliary.py`（`get_below_net_asset_stat`）、
   `contracts/valuation.py`（`get_peer_comparison`）、
   `contracts/trading_event.py`（`get_limit_up_pool_detailed`）、
   `contracts/macro.py`（`get_index_implied_vol`）、
   `contracts/shareholder.py`（`get_management_holdings`）。
2. **保住模块级 API 表面**：删 `OperationDef` 会把名字从
   `data/__init__.py::_build_api_methods()` 的 `_load_ops()` 分支里拿掉
   （`data/__init__.py:222`），于是 `analysis_v2.data.get_industry_list` 不再解析。
   把这 8 个名字补进同文件已有的 `_ORPHAN_LEGACY_API_METHODS`（`data/__init__.py:204`）——
   那个 frozenset 里已经躺着 `get_dividend_plan`/`get_stock_comment`/`get_technical_ranking`
   三个同类（mixin 有空壳、没有契约声明、但仍要暴露），**这是本仓库对这个形状的既定做法，
   不是新发明**。

**净效果**：行为零变更，双事实源清零。

**验收**：
- Step 0 快照零 diff（8 项本来就解析到 `override`，删掉被遮蔽的 `OperationDef` 不改变结果）。
- `.venv/bin/python -c "import analysis_v2.data as d; [getattr(d,'_API_METHODS')]"` 前后
  集合相等——写成断言放进 `tests/data/test_api_surface_stable.py`。
- `pytest tests/data tests/test_architecture.py -v` 绿。

---

### Step 2 — 装配期把"双事实源"变成硬错误（防 B1/B2 复发）

**改什么**：`data/mixin.py` 的 `build_view()` 里加一道装配期校验。

```python
# data/mixin.py

# 有意保留的重名：名字 → 理由。加白名单必须写清楚为什么。
_INTENTIONAL_SHADOWS: dict[str, str] = {
    "get_financial": (
        "financial_income/balance/cashflow 三张表共用 provider_method='get_financial'，"
        "由 FinancialDataMixin.get_financial 按 table= 参数分派。这是真实的一对多，"
        "不是笔误——但通用兜底解析必须拒绝它，见 _provider_method_index 的构建。"
    ),
}


def _flatten_overrides(
    mixins: Sequence[type[DomainMixin]],
) -> dict[str, Any]:
    """把 11 个 mixin 类体摊平成一张表，重名直接抛错（现状是静默先到先得）。

    读 `cls.__dict__` 而不是 `getattr`，是为了保持与旧 `__getattr__` 完全一致的
    绑定语义：`UnimplementedDataMixin` 里的 `get_xxx = _empty` 是普通函数、
    `get_supported_markets` 是 staticmethod 对象，两者都靠调用点的
    `.__get__(self)` 完成绑定。
    """
    out: dict[str, Any] = {}
    owner: dict[str, str] = {}
    for cls in mixins:
        for name, fn in cls.__dict__.items():
            if not name.startswith("get_"):
                continue
            if name in out:
                msg = (
                    f"{name!r} 在 {owner[name]} 和 {cls.__name__} 里都有定义。"
                    f"覆盖必须唯一——旧实现是静默取第一个，任何一次重名都是无声的行为丢失。"
                )
                raise ValueError(msg)
            out[name] = fn
            owner[name] = cls.__name__
    return out


def _assert_unambiguous_dispatch(
    table_defs: Sequence[TableDef],
    overrides: dict[str, Any],
    operation_defs: dict[str, OperationDef],
) -> None:
    problems: list[str] = []

    for name in sorted(set(overrides) & set(operation_defs)):
        if name in _INTENTIONAL_SHADOWS:
            continue
        problems.append(
            f"{name!r} 同时是 domains/ 覆盖和 OperationDef——mixin 永远赢，"
            f"OperationDef 声明是死的（这正是 get_esg_rating 静默返回空的那个 bug，"
            f"见 domains/unimplemented.py 模块 docstring）。"
            f"裁决：要么删掉 OperationDef 声明，要么删掉覆盖。"
        )

    by_pm: dict[str, list[str]] = {}
    for td in table_defs:
        pm = resolve_provider_method(td)
        if pm:
            by_pm.setdefault(pm, []).append(td.name)
    for pm, names in sorted(by_pm.items()):
        if len(names) > 1 and pm not in _INTENTIONAL_SHADOWS:
            problems.append(
                f"provider_method={pm!r} 被 {len(names)} 张表共用（{', '.join(sorted(names))}）——"
                f"兜底解析是先到先得，会静默取到其中任意一张。"
            )

    if problems:
        raise ValueError("View 装配存在歧义派发：\n  " + "\n  ".join(problems))
```

同时把**歧义的 `provider_method` 从兜底索引里剔掉**，让"覆盖被删"变成清晰报错而不是读错表：

```python
# View.__init__ 里，替换现有的 _provider_method_index 构建
_pm_tables: dict[str, list[TableDef]] = {}
for td in self._table_defs.values():
    pm = resolve_provider_method(td)
    if pm:
        _pm_tables.setdefault(pm, []).append(td)
# 一对多的 provider_method 不进兜底索引：这类名字必须由 domains/ 的显式覆盖
# 处理（如 get_financial 按 table= 分派），通用三参 reader 无法表达"选哪张表"。
# 剔掉之后，覆盖一旦被删就是 AttributeError（清晰），不是静默读到 financial_balance。
self._provider_method_index = {
    pm: tds[0] for pm, tds in _pm_tables.items() if len(tds) == 1
}
```

**验收**：
- `build_production_view()` 正常装配（Step 1 做完后 8 处重名清零）。
- 新增 `tests/data/test_dispatch_ambiguity.py`：三条负例——重名覆盖抛错、
  覆盖遮蔽 OperationDef 抛错、撞名 `provider_method` 不进兜底索引。
- 正例：`assert "get_financial" not in view._provider_method_index`。

---

### Step 3 — View 派发扁平化 + 解析缓存 + `__dir__` 修正（修 B5）

**动机**：现状每次 `view.get_xxx(...)` 都做 11 次 `mixin_cls.__dict__.get()` 线性探测，
并且 `_reader_for(td)` **每次调用都重建一个新闭包**（`data/mixin.py:432`，无缓存）。
这是原提案唯一说对的性能点——但跟 `read()` 放哪无关，30 行就能修。

**改什么**：`data/mixin.py::View`

```python
    def __init__(self, table_defs, manager, mixins=(), operation_defs=(), live_source=None):
        self._readers: dict[str, Any] = {}       # 必须最先赋值：__getattr__ 会读它
        ...
        self._overrides = _flatten_overrides(mixins)
        _assert_unambiguous_dispatch(list(self._table_defs.values()),
                                     self._overrides, self._operation_defs)

    def _resolve(self, name: str) -> Any:
        """四段查找，顺序与旧 __getattr__ 完全一致，只是每段变成 O(1)。"""
        fn = self._overrides.get(name)
        if fn is not None:
            return fn
        td = self._table_defs.get(name[4:]) or self._provider_method_index.get(name)
        if td is not None:
            return _reader_for(td)
        op = self._operation_defs.get(name)
        if op is not None:
            return _operation_live_reader(op)
        raise AttributeError(name)

    def __getattr__(self, name: str) -> Any:
        if not name.startswith("get_"):
            raise AttributeError(name)
        fn = self._readers.get(name)
        if fn is None:
            fn = self._readers[name] = self._resolve(name)   # 闭包只建一次
        return fn.__get__(self)

    def __dir__(self) -> list[str]:
        return sorted({
            *super().__dir__(),
            *self._overrides,
            *(f"get_{n}" for n in self._table_defs),
            *self._provider_method_index,
            *self._operation_defs,
        })
```

`data_download/engine.py:92` 的写侧同样摊平（`_flatten_overrides` 的 `fetch_` 版本），
保持读写两侧用同一套"唯一覆盖"规则。

**验收**：
- Step 0 快照零 diff（这一步不改变任何解析结果，只改变解析次数）。
- `pytest tests/data tests/data_download -v` 绿。
- 新增断言：`assert view.get_stock_daily is view.get_stock_daily` 为 **False**
  （每次 `__get__` 产生新 bound method 是正常的），但
  `view._readers["get_stock_daily"] is view._readers["get_stock_daily"]` 为 True。
- `assert "get_valuation" in dir(view)` 且 `"get_realtime_news" in dir(view)`。

---

### Step 4 — `analysis-v2 data meta describe <table>`（拿下收益 #1）

**动机**：这是原提案真正想要的东西——"打开一个地方看完一张表"。原提案的做法是把代码
搬到一起（代价：破坏分层）；这里的做法是**运行时反查已有的注册表**，代价为零，而且
**不会腐烂**（不是手写字符串，是真实注册表的投影）。

**新增** `analysis_v2/cli_commands/data.py`，挂在已有的 `data meta` 发现组下：

```
$ analysis-v2 data meta describe stock_daily

表 stock_daily                     contracts/market_data.py
  主键      symbol, date, adjust
  分区      date            实体列 symbol
  access    local           来源 remote
  声明      fill_missing_ohlc_derived=True, custom_storage=True

读
  view.get_stock_daily(...)        data/domains/market.py:107   [domains 覆盖]
  默认实现若无覆盖                  mixin.py::_default_reader

下载
  tushare   data/domains/market.py:272  fetch_stock_daily  [domains 写编排，三种复权]
            -> sources/tushare.py:267   特判分支
  akshare   （无）

同步计划
  daily  stage=1  symbols=all  workers=2
```

实现要点（全部是对现有对象的反射，无新数据源）：

- schema/主键/分区/access/sync → `TableDef` 字段
- 契约文件位置 → `inspect.getsourcefile(type(td))` 不行（都是同一个 dataclass），
  改为遍历 `schemas.contracts` 子模块的 `TABLES` 反查所属模块
- 读覆盖位置 → `view._overrides` 反查 + `inspect.getsourcefile/getsourcelines`
- 写 fetcher 位置 → `sources/tushare.py::_DOMAIN_FETCHERS` / `_SPECIAL_CASED_TABLES`
  和 akshare 对应物反查，同样 `inspect`

**验收**：
- `analysis-v2 data meta describe stock_daily` / `get_financial` / `industry_news_sentiment`
  三个形状各跑一遍（有覆盖 / 一对多 / 无 fetcher），输出正确。
- 新增 `tests/test_cli_registration.py` 一条：`describe` 子命令已注册。
- 新增一条冒烟测试：对全部 107 张表跑 `describe`，不抛异常（顺带兜住 `inspect` 在
  被 lambda/partial 包装的 fetcher 上的边界）。

---

### Step 5 — 源覆盖矩阵测试（拿下收益 #2 的实质）

**动机**：原提案说"加一张表要改 4 个文件、80% 概率要加 tushare fetcher、30% 概率要加
akshare fetcher"——真正的痛点不是"要改几个文件"，是**漏改了没人告诉你**。

**实现时的发现（推翻了 §3 B4 最初的判断）**：最初核实 B4 时只查了
`tushare_supported() | akshare_supported()`，判定 `concept_sentiment`/
`industry_news_sentiment` 是"有 sync 计划但无 fetcher"的缺口。写测试时读了
`cli_commands/data.py::_LOCAL_AGGREGATE_TABLES`，发现这两张表其实由 CLI 层路由到
`data/news/sector_aggregator.py`/`concept_extractor.py` 做本地聚合，是真实在跑的
取数路径，只是不经过 `_DOMAIN_FETCHERS`。**这两张表不是缺口，"覆盖"的定义要扩成
tushare ∪ akshare ∪ local_aggregate 三路并集**——本步骤因此不需要修任何表，只需要
写出这个三路覆盖的测试。

**新增** `tests/data/test_source_coverage_matrix.py`：

```python
_KNOWN_UNSUPPORTED = {
    "call_auction": "Tushare token 无 stk_auction 权限、AKShare 无实现，见 ADR-0010",
    "stk_limit_price": "现有任何 adapter 都未实现，见 sources/tushare.py 文件头",
}

def _covered_table_names():
    return tushare_supported() | akshare_supported() | frozenset(_LOCAL_AGGREGATE_TABLES)

def test_every_syncable_table_has_a_real_fetch_path():
    covered = _covered_table_names()
    gaps = {
        td.name for td in _load_all_table_defs()
        if td.sync and td.source == "remote" and td.name not in covered
    } - set(_KNOWN_UNSUPPORTED)
    assert not gaps, f"...同步跑起来会静默写 0 行：{sorted(gaps)}"
```

第二条测试 `test_known_unsupported_whitelist_has_no_stale_entries` 防止白名单本身
腐烂——如果 `call_auction`/`stk_limit_price` 哪天真的接上了实现，这条测试会先红，
提醒删掉对应白名单条目，而不是让白名单继续掩盖"这张表其实已经支持了"。

**验收**：两条测试绿，白名单只剩 `call_auction`/`stk_limit_price` 两项，均有据可依
（ADR-0010、`sources/tushare.py` 文件头）。**不需要修改任何 TableDef 或新增
fetcher**——B4 的"漏挂"判断是初次核实时的假阳性，已在设计文档 §3 B4 更正。

---

### Step 6 — 清理死覆盖 + 修契约字段（修 B3）+ 文档

**6a 删 `domains/valuation.py::get_valuation`**

已实测证明它与默认派发**完全等价**（`View` 通过 `_provider_method_index["get_valuation"]`
解析到 `stock_valuation` → `_default_reader`，输出 `df.equals()` 为 True，`count=` 参数
也一致）。文件保留（`get_index_valuation` 还在），只删这一个方法。

**6b 修 `industry_news_sentiment` / `concept_sentiment` 的 `storage_entity_col`**

`contracts/news_event.py`：`storage_entity_col="symbol"`（默认值）→ `"industry"` / `"concept"`。
这是契约与真实列不符，独立于本次重构就该修。

⚠️ **只改契约字段，不删 `NewsEventDataMixin` 的两个方法**：默认 reader 与
`_read_sentiment_table` 的排序方向不同（默认升序 + 按主键去重，mixin 是
`order_by=["date DESC"]` 不去重），删覆盖会改变返回顺序。留给后续单独裁决。
改完先跑 `pytest tests/data -v` 确认写路径（`storage_entity_col` 也喂给 `CacheTable`）没受影响。

**6c 文档**

- 本文件加"执行记录"章节，逐步记录实际改了什么、哪些假设被推翻
- `data/mixin.py` 模块 docstring 更新四段派发顺序与新的装配期校验
- 若 Step 1 删掉了 3 个 `OperationDef` 声明，在 `docs/adr/` 下补一条短 ADR 说明
  "读本地表的方法不是 OperationDef"这条判据

**验收**：`pytest -v -m "not slow"` + `ruff check . && ruff format .` + `mypy analysis_v2/` 全绿。

## 5. 明确不做的事

| 不做 | 原因 |
|---|---|
| `TableDef.read()` | 破坏 C1 零依赖，且 2026-08-15 已在同一位置出过一次事故 |
| `TableDef.fetch_from_<source>` | 破坏 C1，且把 C3 的源×表二维摊成笛卡尔积 |
| 删 `data/domains/` | 47/48 个覆盖是真实现，其中 ~15 个不属于任何单张表 |
| 一表一个 `TableDef` 子类 | frozen dataclass + 107 个构造点 + 满仓库的 `next(t for t in TABLES ...)` 查找，收益为零 |
| 新增 `read_defaults` 声明字段 | 唯一候选是 `stock_daily` 的 `adjust="qfq"`（8 行）。且 `_default_reader` 的 docstring 明确说过默认值属于领域知识、故意不放通用层。为 8 行加一个字段不划算 |
| 动写侧派发 | 见 C3；`_DOMAIN_FETCHERS` 按源聚合是对的，`_tushare_financial.py` 的文件头是一份逐表的真实 API 验证记录，按表打散会丢掉这份"该源可信度地图" |

## 6. 工作量与风险

| 步骤 | 估时 | 风险 |
|---|---|---|
| 0 派发快照 | 0.5d | 无 |
| 1 裁决 8 处重名 | 0.5d | 低：行为零变更（删的是被遮蔽的死声明），但必须同步补 `_ORPHAN_LEGACY_API_METHODS` 否则模块级 API 少 8 个名字 |
| 2 装配期校验 | 0.5d | 低：`build_production_view` 在 Step 1 未做完时会直接抛错——这是设计意图，也强制了两步的顺序 |
| 3 派发扁平化 | 0.5d | 低：Step 0 快照兜底，零 diff 才算过 |
| 4 `data meta describe` | 1d | 低：纯新增，`inspect` 在包装过的 fetcher 上要兜异常 |
| 5 覆盖矩阵测试 | 1d → 实际 0.5d | 低：实现时发现 B4 的"漏挂 2 张"是假阳性（见 §3 B4 更正），三路覆盖测试写完即过，不需要改表 |
| 6 清理 + 文档 | 0.5d | 低：6a 已实测等价；6b 触及写路径需回归 |
| **合计** | **4.5d** | |

对比原提案自估的 3 天：那个估算没有算 107 个 `TableDef` 构造点迁移、15 个涉及
`domains`/`mixin`/`build_view` 的测试文件重写、以及 tach 分层重新谈判。

## 7. 收益对账

| 原提案收益 | 本方案的兑现方式 | 是否等价 |
|---|---|---|
| ① 一处看完一张表 | `data meta describe <table>` 一条命令输出 schema/读/写/同步计划 | **更好**：不会腐烂，且能显示"没有 fetcher"这类现状看不见的事实 |
| ② 加表只改一个文件 | 仍是多个文件，但 Step 5 的覆盖矩阵测试保证**漏改会红** | 部分：文件数没减，但漏改从"静默 0 行"变成"CI 报错" |
| ③ 删掉中间层 | Step 3：11 次线性探测 → 4 次 O(1)，闭包只建一次 | 部分：`domains/` 这一层留着（因为 47/48 是真实现），但派发开销消掉了 |
| —（原提案未覆盖） | Step 1/2/3/6 修掉 4 个真实缺陷（B1/B2/B3/B5）+ Step 5 澄清 1 处误判（B4）+ 两道防复发的装配期断言 | 额外 |

## 8. 执行记录（2026-09-02）

六步全部完成，实际用时约 1 天（快于 §6 估算的 4.5 天，主要因为 Step 5
不需要修表——见下方偏差记录）。

| 步骤 | 结果 |
|---|---|
| 0 | `tests/data/test_view_dispatch_snapshot.py`：冻结 148 项派发结果快照，`_origin()` 独立于 `View` 内部字段实现 |
| 1 | 删除 8 处被 domains 覆盖遮蔽的 `OperationDef` 声明（`get_financial_batch`/`get_industry_list`/`get_stock_industry`/`get_below_net_asset_stat`/`get_peer_comparison`/`get_limit_up_pool_detailed`/`get_index_implied_vol`/`get_management_holdings`），裁决记录见 ADR-0014；补 6 个名字进 `_ORPHAN_LEGACY_API_METHODS`（另 2 个原本就 `api_expose=False`，无需补）；`tests/data/test_api_surface_stable.py` 冻结 102 项 `_API_METHODS` 验证零变化 |
| 2 | `data/mixin.py` 新增 `_flatten_overrides`（重名抛错）+ `_assert_unambiguous_dispatch`（覆盖/OperationDef 重名、`provider_method` 一对多，均抛错，`get_financial` 登记进 `_INTENTIONAL_SHADOWS` 白名单豁免）；一对多的 `provider_method` 从 `_provider_method_index` 剔除；`data_download/engine.py::download_and_write` 的写侧 `fetch_<table>` 查找同步加上重名检测 |
| 3 | `View.__init__` 预建 `_overrides`/`_provider_method_index`，`__getattr__` 用 `_resolved_cache` 缓存解析结果（闭包只建一次）；`__dir__` 补上覆盖/`provider_method`/`OperationDef` 三类；`tests/data/test_production_view_coverage.py` 的 `view._mixins` 断言改为 `view._overrides`（动态计算期望值，不是硬编码常量） |
| 4 | `analysis-v2 data meta describe <table>`：反射 `TableDef` 字段 + `view._overrides`（读）+ `DomainMixin.__subclasses__()` 扫 `fetch_*`（写编排）+ `sources/tushare.py`/`sources/akshare.py` 的 `_DOMAIN_FETCHERS`/特判表（各源 fetcher）+ `td.sync`（同步计划）。全程只用 `analysis_v2.data` 根导出 + 已冻结在 `_CLI_DEEP_IMPORT_BASELINE` 里的 `data.sources.tushare`/`data.sources.akshare` 精确子模块导入（`import ... as` 整模块导入避免了给常量重命名触发 ruff N811），零新增深层 import（`tests/test_architecture.py::test_cli_deep_imports_frozen` 验证）；对全部 107 张表 × {文本, JSON} 跑冒烟测试，`tests/data/test_meta_describe_cli.py` |
| 5 | `tests/data/test_source_coverage_matrix.py`：**实现时发现 §3 B4 的"4 张表缺口"里有 2 张是假阳性**（`concept_sentiment`/`industry_news_sentiment` 其实经 `cli_commands/data.py::_LOCAL_AGGREGATE_TABLES` 走本地聚合，不是缺口）——把"覆盖"改成 tushare ∪ akshare ∪ local_aggregate 三路并集，真实缺口只剩 `call_auction`/`stk_limit_price`（均有据可依），**不需要改任何 TableDef 或新增 fetcher** |
| 6a | 删除 `domains/valuation.py::get_valuation`（已用 `df.equals()` 验证与默认解析路径完全等价，含 `count=` 参数）；快照测试对应一项从 `override` 改判为 `provider_method` |
| 6b | `contracts/news_event.py` 的 `concept_sentiment`/`industry_news_sentiment` 补 `storage_entity_col=None`（B3）；核实这个字段只喂读侧（`data/mixin.py`）和 CLI 展示，不喂 `core/store`/`data_download` 任何写路径，无回归风险；`NewsEventDataMixin` 覆盖保留（排序/去重方向与默认实现不同） |
| 6c | 本节 + `ADR-0014`（OperationDef 与 domains 覆盖的边界判据） |

### 与估算的偏差

- **Step 5 比估算快一半**：不是因为省略了什么，是因为核实过程本身推翻了
  最初的问题定义——写测试前重新核对"覆盖"该怎么定义，找到了
  `_LOCAL_AGGREGATE_TABLES` 这条第三路径，2/4 的"缺口"因此消失。这也是
  §3 里"实测基线"和"核实过程中发现的问题"两节要用脚本核实、不能凭印象
  下结论的原因——包括这份文档自己第一版的判断。
- **Step 6b 的风险评级从"中"降为"低"**：设计阶段的谨慎（"触及写路径需
  回归"）在实现阶段被证明是不必要的——`storage_entity_col` 只有 3 个
  消费者，全部在读侧和 CLI 展示，`grep` 一次就能确认，不需要真的跑写路径
  回归。

### 验证方式

`pytest tests/data tests/data_download tests/test_architecture.py
tests/test_cli_registration.py tests/test_schemas_zero_dependency.py
tests/test_schemas_contract_layer.py`：456 passed（+9 个来自本次新增的
测试文件），8 个失败与本次改动无关（缺真实 `data_cache/` 数据的环境限制，
`git stash` 到改动前复现同样 8 个失败，确认非本次改动引入）。改动涉及的
全部文件 `ruff check`/`ruff format --check`/`mypy` 相对改动前基线零新增
问题（逐项 diff 核实，非整仓库通过——整个仓库本身在改动前就有约 9300 条
ruff 存量问题和 1473 条 mypy 存量问题，不是本次改动的范围）。
