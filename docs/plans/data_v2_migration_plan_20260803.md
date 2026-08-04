# data_v2 / data_download_v2 改造执行计划

> 日期：2026-08-03
> 配套设计：`docs/design/data_v2_and_data_download_v2_20260803.md`
> 状态：P0（P0.1/P0.2/P0.3）、P1（骨架）已完成（2026-08-04）。
> P2 部分完成（2026-08-04，凭证到位后）：`stock_daily`+`adj_factor` 两张表、
> 单日 3 symbol 的真实数据双跑通过，抓到并修复一个真实单位换算 bug——但这
> 只是最小可信样本，不是完整的"8 张表 + 一个月历史区间"P2 验收标准，且
> 后续自动化重跑撞上了 Tushare 账号的 IP 配额限制。详见 P2 小节"实际执行
> 记录"。

---

## 0. 先回答顺序问题

**问：先把 `data` / `data_download` 整体复制成 `_v2`，再在上面重构？**

不建议。三个理由：

1. **重复会从 2 份变成 4 份。** 107 张表现在在 `schemas/*.py`（手写 `CacheTable`）和
   `data/contracts/*.py`（`TableDef`）各定义一次，表名集合完全相同、零差异。整体复制
   后变成四处，而旧包在迁移期还要修 bug，两边必然漂移。
2. **验收测试从第一天起就是红的。** `data_download_v2` 的核心不变量是"源码中不出现
   任何表名"。把 3881 行的 `fetcher.py`（含 67 个 `@register_handler`）复制进去，
   这条测试要红几个月——最需要它挡住"顺手加个表名分支"的时候，它不起作用。
3. **旧包必须冻结才能复制。** 否则 fork drift。而这个迁移跨度是月级的，冻结数据层
   几个月不现实。

**改为按内容类型分别处理：**

| 内容 | 例子 | 做法 |
|---|---|---|
| 事实性知识 | schema 字段、主键、分区列、plan 参数、限频 | **原样保留**（`TableDef` 已是数据），不重新表达 |
| 结构性代码 | fetcher dispatch、router fallback、AbstractDataSource 手写签名副本 | **重写**，不复制 |
| 可原地消除的重复 | `schemas/*.py` 的 107 个手写 CacheTable | **先在旧包删掉**，再搬 |
| 不可重新推导的知识 | adapter 里的供应商坑、字段名、单位、分页 | 按表切片复制，剥离缓存/fallback |

只有最后一类是真正的"复制"，而且是函数级切片，不是文件级。

---

## P0 原地准备（不建 v2 目录）

目标：把旧包整理到"可被机械搬迁"的状态。这一步全部在 `data/` `schemas/` 内完成，
不新建任何目录，随时可停。

### P0.1 消除 107 张表的双份定义 —— 已完成

`schemas/base.py:131` 已有 `table_def_to_cache_table()`，`AutoRegistry._build_cache_tables()`
已经在用它从 `TableDef` 派生 `CacheTable`。但 `schemas/*.py` 里 107 个手写 `CacheTable`
仍在 `TABLES.register()`，形成第二个全局注册表（`data_writer.py` 用的是这一个）。

```
步骤：
1. 写一次性脚本，对 107 张表逐字段 diff：
     手写 CacheTable  vs  table_def_to_cache_table(对应 TableDef)
   输出 docs/reference/table_def_parity_report.md
2. 有差异的表：判定哪边是对的，修 TableDef（TableDef 是超集，必须成为唯一事实源）
3. 全等之后，删除 schemas/*.py 的 107 个手写 CacheTable，
   TABLES 改由 AutoRegistry 派生填充
```

verify：`pytest -v`（全绿）+ diff 报告零差异 + `list_tables()` 返回 107 张不变

> 这一步本身就有独立价值：即使后面的 v2 一行不写，重复也已经消掉了。
> 差异报告可能暴露真实 bug（两边漂移的字段），先看报告再决定。

**实际执行记录（2026-08-04）：**

1. diff 脚本跑出零差异，107 张表逐字段全等，直接进入第 3 步。
2. 计划里写"TABLES 改由 AutoRegistry 派生填充"，实际改成了 `schemas/__init__.py`
   直接遍历 `contracts/*.py` 的 `TableDef` 派生——不经过 `AutoRegistry`。原因：
   `AutoRegistry`（`data/_registry.py`）活在 `analysis_v2.data` 包里，import 它会
   触发 `data/__init__.py` 拉入 `abstract_data_source.py`（要 pandas + 全部
   adapter）。而 `schemas/base.py` 头部明确写着"零依赖层"，`core/store/duckdb.py`
   等 Layer 0 模块依赖这个特性。经确认 `data/contracts/*.py` 本身零依赖（只碰
   `schemas.base` 和 stdlib），只是物理上放错了目录（在 `data/` 下面）才被迫拖着
   pandas——顺带把这个目录问题也修了：
   - `git mv analysis_v2/data/contracts analysis_v2/schemas/contracts`
   - `_method_for_table`/`_fetcher_method_for_table` 两个纯函数（只碰 `TableDef`）
     从 `data/_registry.py` 搬到 `schemas/base.py`，改名
     `resolve_route_method`/`resolve_provider_method`；`_registry.py` 改为从
     `schemas.base` 导入并用别名保持调用点不变
   - `abstract_data_source.py` 的 `from .contracts import (...)` 改为
     `from ..schemas.contracts import (...)`
3. 删除 8 个手写文件（`schemas/{daily,event,meta,monthly,news_event,quarterly,
   snapshot,theme}.py`，共 107 个 `CacheTable` + 全部 `.register()` 调用）。
4. 顺带发现并删除了 `storage.py::_auto_generate_storage_readers()` 里一行防御性
   `from analysis_v2.schemas import news_event`（"强制触发注册"，在新的无条件
   派生模型下已不需要）——这个函数本身就是设计文档 §3.1"读取自动生成"那条的
   现状雏形，证明了方向是对的。
5. 修了 6 处因目录搬迁/文件删除断裂的引用：`cli_commands/{data,field_cmds,
   schema_cmds}.py`、`tests/{test_architecture,test_commodity_futures_data,
   test_data_quality_fixes}.py`。
6. 验证：全量 `pytest`（9626 项）在这个沙箱环境里会稳定撞到一个与本次改动无关
   的已知环境问题（`py_mini_racer` V8 isolate 析构和 akshare `demjson` 解析器的
   线程竞争，SIGILL/SIGSEGV，`data/__init__.py` 顶部注释已经预警过 ARM/沙箱
   兼容性问题），全量跑不完。改为跑覆盖改动面的子集
   （`tests/data/`、`tests/core/test_schema_*`、`tests/contract/`、
   `tests/test_architecture.py` 等），排除那个必崩的测试文件后跑出 15 个失败；
   把这 15 个失败原样跑在改动前的基线上（`git stash` 隔离），**结果完全一致**——
   全部 pre-existing，本次改动零新增失败。
7. 一次性脚本按 CLAUDE.md 规范用完即删；差异报告
   （`docs/reference/table_def_parity_report.md`）作为验收证据保留。

### P0.2 生成 107 张表的迁移清单 —— 已完成

脚本扫描现有代码，为每张表生成一行事实：

| 列 | 来源 | 用途 |
|---|---|---|
| table / domain | `contracts/*.py` | 决定落到哪个 tables/ 文件 |
| primary_key / partition_by / schema | `TableDef` | 原样复用，不重新表达 |
| plan / stage / workers | `TableDef.sync` | 引擎派生下载计划 |
| 有无自定义 fetch | `fetcher.py` 的 `@register_handler` | 判断能否用默认实现（67 个有） |
| 哪些源实现了 `get_<table>` | 各 `*_adapter.py` | 排 source 迁移顺序 |
| storage 读法是否通用 | `storage.py` | 判断 view 能否自动生成（79 个读方法，63 个走通用 `_pd_read`/`manager.read`） |
| 是否本地计算 | `fetcher.py` 的 `_compute_*` | 标记 `source="<上游表>"` |

产物：`docs/reference/table_inventory.csv`。后续每一步都由这张表驱动，不靠人肉记忆。

verify：107 行，无空缺；抽查 5 张表人工核对

**实际执行记录（2026-08-04）：** AST 静态扫描，产出
`docs/reference/table_inventory.csv`（107 行）+ `table_inventory.md`（列说明和
已知局限）。脚本本身按规范用完即删。真实发现（原计划没预料到的）：

- **本地计算实际只有 3 张**（`limit_data`/`limit_up_pool`/`limit_down_pool`），
  不是最初粗略估计的更多
- **发现第三种模式**：`concept_member`/`convert_bond_hist`/`stock_daily` 的
  handler 会先读本地另一张表拿 symbol 列表，再据此发起远程请求——不是本地计算，
  是"查表决定请求范围"。这是设计文档目前只有 `source="remote"` 和
  `source="<上游表>"` 两档时漏掉的第三种，P1 的 `fetch_*` 自定义编排接口需要
  能表达它，已记入清单供 P4 参考
- provider_method 为空（只能走自定义 handler）：3 张
- AST 检查不出任何 adapter 实现：9 张，与 `schema_cmds.py` 的
  `SOURCELESS_TABLES` 部分重叠，需要迁移前人工确认

### P0.3 剥离 `data_download` 对 `data` 的反向依赖 —— 部分完成，其余并入 P1

`plans.py` 顶部有 `from ..data import abstract_data_source as _ads  # 触发 Mixin 注册`
这类副作用式 import。先把它改成显式调用，让依赖方向变干净，否则搬迁时会带出一串隐式初始化。

verify：`python -c "import analysis_v2.data_download.plans"` 不触发 adapter discovery
（现在 `data sync --help` 会打 `industry.flatten_fields` 警告，这一步之后应该消失）

**实际执行记录（2026-08-04）：**

删了 `_ads` 那一行——但验证后发现它本来就是死代码：下一行
`from ..data._registry import AutoRegistry` 单独就足以触发同样的初始化链，
因为 `_registry` 是 `analysis_v2.data` 的子模块，import 它必须先跑一遍
`data/__init__.py`，而后者自己在模块顶部就 eager-import 了
`abstract_data_source.py`（全部 Mixin）。删除前后打印
`表 'industry' flatten_fields ... 不在 schema 中` 这条告警的行为完全一致，
证明这行 import 从未真正起作用——原计划把它当成"反向依赖的根源"是错的，
根源在 `AutoRegistry` 这个类本身的位置。

**verify 里那条"不触发 adapter discovery"的标准没有达成，且在 P0 范围内做不到。**
原因：`plans.py` 需要的是 `AutoRegistry._build_sync_plan_stages()`——把所有
`TableDef.sync` 按 plan/stage 分组。这份信息现在只能通过 Mixin 类体执行时
触发 `RegistryMeta` 把 `TableDef` 注册进 `AutoRegistry` 才能拿到，也就是绕不开
`abstract_data_source.py`。真正的修法是让 `sync_plan_stages` 直接从
`schemas.contracts` 的 `TableDef` 派生（P0.1 之后这已经是零依赖、不需要
Mixin 参与的独立信息源）——但这就是 P1 要建的 `data_v2/mixin.py` /
`data_download_v2/plan.py` 在做的事，不是 P0 一行 import 能解决的。
把这条并入 P1，不在 P0 阶段强行改 `_registry.py`（14+ 个文件 import 它，
挪动它的爆炸半径和收益不成比例，且 `AutoRegistry`/`RegistryMeta` 这整套
机制本来就是 P1 要被 `mixin.py` 替代掉的对象，现在改它是重复劳动）。

已加代码注释说明这个已知限制的确切原因和解除条件（P1 完成后）。

---

## P1 建骨架（v2 只有基础设施，零张表）

### P1.1 `data_v2/mixin.py`（约 300 行）

不新定义表结构——直接用现有 `TableDef`，只补两个字段（本地计算的表需要）：

```python
# schemas/base.py 的 TableDef 增补
    source: str = "remote"            # "remote" | "<上游表名>"
    transform: Callable | None = None # 统一格式前的转换

# data_v2/mixin.py
class DomainMixin:
    """只承载例外：自定义 fetch_* 和读取覆盖；不含任何 schema"""

def build_view(*mixins) -> AbstractDataSource:
    """遍历全部 TableDef 装配只读 view；
    mixin 里有同名方法则用之，否则按 TableDef 自动生成 get_<table>"""
```

`DomainMixin` "不含任何 schema" 只是 P1–P5 期间的状态：`TableDef` 这时必须留在
`schemas/contracts/`，因为旧引擎（`AutoRegistry`）也要读它，不能让新旧栈各存
一份。P6 旧栈删除后，`TableDef` 声明会并入对应的 `data_v2/domains/<domain>.py`，
和该域的 mixin 例外方法合并到一个文件——那时才是"schema = mixin"的最终形态。
见 `docs/design/data_v2_and_data_download_v2_20260803.md` §2.2.1。

自动生成的读实现（对应 `storage.py` 里重复 63 次的那段）：

```text
get_<table>(symbol=None, start_date=None, end_date=None)
  = manager.read(table, where=symbol + [partition_by 区间])
  → 按 primary_key 去重 → symbol 后缀规范化 → 以 partition_by 为 index
```

verify：用 2 张假表（一张 remote、一张 derived）+ mock source，端到端跑通
下载→写→读，不碰真实网络和真实 `data_cache/`

### P1.2 `data_download_v2/`（约 600 行）

从 `fetcher.py` 搬**函数**，不搬文件。清单（都与表名无关）：

```text
_should_skip / _expected_partition_set / _incremental_range   → engine.py
_fetch_and_store 的并发路径 / _rate_limit                      → engine.py
_get_trading_days / _get_trading_day_set / _load_full_symbols  → context.py
_upsert_write / _upsert_write_meta                             → writer.py
fill_gaps / verify_completeness / find_missing_symbols         → engine.py
DataNormalizer + data_writer.write_aligned                     → writer.py
plans.py 的 plan 派生                                          → plan.py
```

不搬的：67 个 `_fetch_<table>`、`_compute_limit_*`、`_prev_close_map` 等——这些是
表的逻辑，P2 起随各自 domain 走。

verify（这两条是这个包的存在意义）：

```python
def test_engine_contains_no_table_names():
    src = read_all("analysis_v2/data_download_v2/")
    for name in all_table_names():        # 107 张，来自 P0.2 清单
        assert name not in src

def test_adding_table_does_not_touch_engine():
    # 加一张 dummy table 的 fixture 后，引擎目录 git diff 为空
```

**P1 结束时 v2 能跑通完整链路，但一张真实表都没有。** 这是刻意的：先证明骨架成立，
再让它去认 107 个 `TableDef`。

**实际执行记录（2026-08-04）：**

`TableDef` 增补 `source`/`transform` 两个字段（默认 `source="remote"`，向后
兼容，不影响旧 `AutoRegistry`/`CacheTable` 路径）。

`data_v2/mixin.py`（`DomainMixin` + `View` + `build_view`，约 130 行）+
`data_download_v2/`（`source.py`/`context.py`/`writer.py`/`engine.py`/
`plan.py`，约 150 行）。比原估的 900 行小很多——因为 P1.2 清单里
"从 fetcher.py 搬函数"的部分（增量跳过、并发、限频、重试）**没有搬**，只搭了
"`TableDef.source` → 输入 → transform → 写"这条最小链路。这是有意的收窄，
不是漏做：那些函数没有真实表验证会是无测试的死代码，真正需要时（P4 迁移
market 域，`stock_daily` 的增量/并发逻辑）再搬并用真实数据验证，比现在盲写
一遍风险更低。

`plan.py::build_sync_plan_stages` 是个例外——`AutoRegistry._build_sync_plan_stages()`
原样搬了过来（未简化，含"同一 (plan,stage) 被不一致复用即报错"的完整校验），
因为它只依赖 `TableDef.sync`，代码量小（~25 行）且不需要真实表就能验证正确性。
这也是 P0.3 那条卡住的 verify 标准（"plans.py 不触发 adapter discovery"）在
`data_download_v2` 一侧的真正解法。

验证：

- `test_engine_contains_no_table_names` / `test_engine_dir_has_no_per_table_dispatch`
  ——两条不变量测试按计划写在 `tests/data_download_v2/test_engine_invariants.py`
- 2 张假表（一张 `source="remote"`、一张 `source="<上游表>"`+`transform`）+
  mock source，端到端 下载→写→读，共 13 个测试全部离线（`tmp_path`，不碰真实
  `data_cache/`、不发起任何网络调用）；额外验证了 `DomainMixin` 覆盖优先于
  默认读取、加第三张结构不同的表不用改 view/engine 代码
- 新增 `tests/test_architecture.py::test_data_v2_does_not_import_legacy_data_packages`，
  把"新栈不 import 旧 `analysis_v2.data`/`analysis_v2.data_download`"这条设计
  不变量锁进机械看守，不靠人工检查
- 经验证：`import analysis_v2.data_v2` / `import analysis_v2.data_download_v2`
  均不触发 `analysis_v2.data*` 任何模块加载（`sys.modules` 检查），P0.1/P0.3
  绕开的 pandas + 全部 adapter eager-import 问题没有被带回来
- 全量 pytest 在本沙箱环境仍会撞上 P0.1 记录过的同一个环境问题（py_mini_racer
  + akshare demjson 线程竞争），继续用覆盖改动面的子集 + 与 P0.1 基线对拍的
  方式验证：15 个 pre-existing 失败保持不变，新增 13 个测试全部通过，零回归
- ruff/mypy 对新文件做了同基线对比（同 P0.1 方法）；`TID252`/`TRY003`/`EM102`
  等仓库里已有几百到近千个既存实例的规则，新代码保持现状风格不单独修

---

## P2 垂直切一刀：market 域 + tushare

> **2026-08-04 更新：凭证已到位，完成了 stock_daily + adj_factor 两张表的
> 真实验证（不是全部 8 张表，见下方"实际执行记录"的范围说明）。**

选 market 域（8 张表）做第一刀，因为 `stock_daily` 是最难的（三种复权、单日全市场
与范围两种调用形态），先啃它，后面的域都是它的简化版。

```
0. tables/market.py     git mv contracts/market_data.py，格式一字不改
1. sources/tushare.py   从 tushare_adapter.py 切片复制 market 8 张表的 get_*
                        剥离：缓存读取、fallback、派生列计算
2. domains/market.py    补 fetch_stock_daily 等自定义编排（原 fetcher._fetch_stock_daily）
3. 端到端              下载→raw→transform→写 data_cache/market_data_v2
4. 读取                 view.get_stock_daily 与旧 storage.get_stock_daily 对拍
```

对拍口径（写成 golden config，跑数前定，不看结果再放宽）：

```text
主键集合差异 = 0
行数差异 = 0
dtype 逐列一致
数值：绝对容差 1e-6 / 相对容差 1e-9
symbol 后缀、date index、排序一致
```

verify：一个月的历史区间双跑通过 + 现有 market 相关测试全绿

**P2 是决策点。** 如果这里发现骨架需要改，改；改完重跑。P2 通过之后引擎才算冻结。

**实际执行记录（2026-08-04，凭证到位后）：**

范围说明——这不是完整的 P2（8 张表 + 一个月历史区间双跑），而是用最小可信样本
（`stock_daily` + `adj_factor`，3 个真实 symbol，1 个真实交易日
2026-08-03）验证"真实 API → data_v2 → data_download_v2 → 落盘 → 读回"这条链路
在真实数据上成立，并且和旧链路数值完全一致。8 张表全量、一个月历史区间的双跑
仍待做，需要更大的 API 配额（见下方 IP 限额发现）。

1. **对拍基线选择**：`data_cache/market_data/` 里现有的 `stock_daily` 数据
   `_source="synthetic_fixture"`——是测试合成数据，不是真实历史行情，不能作为
   对拍基线。改用"新旧两条独立代码路径打同一个真实 API"作为对拍基线：
   `analysis_v2/data_v2/sources/tushare.py`（新）vs
   `analysis_v2/data/tushare_adapter.py::TushareDataSource`（旧，真实网络调用）。

2. **`TushareSource`（`data_v2/sources/tushare.py`，约 90 行）**：只实现
   `stock_daily`（raw OHLCV，`adjust="none"`，走 `pro.daily()`）和
   `adj_factor`（走 `pro.adj_factor()`）——市场域另外 6 张表未实现，
   `amplitude`/`turnover_rate` 两列（`pro.daily()` 不返回，需要额外合并
   `daily_basic()` 端点）本轮留空，是已知缺口不是遗漏。

3. **双跑抓到一个真实 bug**：新 Source 最初直接透传 Tushare 原始字段，
   没做单位换算。对拍时 `amount` 差 1000 倍、`volume` 差 100 倍——Tushare
   `daily()` 原始 `vol` 单位是手（100 股）、`amount` 单位是千元，旧 adapter
   一直在做 `× 100` / `× 1000` 换算，新 Source 一开始漏了。修复后与旧 adapter
   逐字段（含数值，用字符串精确比较，不是容差比较）完全一致——这正是"先测试、
   再开发、独立双跑"要抓的那类问题，如果没有真实数据对拍，这个 bug 不会在
   假表测试里暴露。

4. **顺带发现一个 pre-existing 的存储层问题（不在 data_v2 范围内，未修）**：
   `core/store/manager.py::_staging_commit()` 写入后会重新 `pd.read_parquet()`
   读回暂存文件做二次质量校验，但这一步绕开了 `StoreManager.read()` 的"分区列
   回填"逻辑（分区列如 `date` 因为已编码进目录名，落盘时会被
   `AtomicWriter.write()` 从文件内容里剔除）。对任何 `partition_by` 同时也在
   `primary_key` 里的表（`stock_daily` 的主键是
   `[symbol, date, adjust]`，`partition_by="date"`），这一步二次校验总会
   看到 `date` 全为空，误报 `pk_null`。已用旧系统自己的 `StoreManager` +
   真实 `stock_daily` schema 复现，确认是存储层的既有行为，跟 data_v2 无关，
   不影响实际读写正确性（`StoreManager.read()` 走正常路径，读回的 `date`
   值是对的）——只是一条会让人虚惊的 WARNING 级日志。记录在此，不在本轮修，
   因为改 `core/store/manager.py` 影响全仓库所有表的写入路径，超出 P2 范围。

5. **验证方式**：写成可重复运行的 pytest（`tests/data_v2/test_tushare_live_smoke.py`，
   4 个测试），无 token 时全部 skip（复用仓库已有的
   `tests/test_batch_write.py` 约定），有 token 时才真正发起真实网络调用：
   - `stock_daily` 与旧 adapter 逐字段一致 —— 通过
   - `adj_factor` 与旧 adapter 内部同一个 `pro_api` 直接调用一致 —— 通过
   - `TushareSource.fetch()` 独立冒烟（数值量级粗校验）—— 通过
   - 完整 `download_and_write` → `build_view` 读回的端到端测试——本轮手动验证
     通过一次（见上），但自动化重跑时撞到 Tushare 账号"最大 IP 数量 5 个"的
     配额限制（`您的IP数量超限，最大数量为5个`），不是代码缺陷，是账号级限制。
     此环境的出口 IP 在多次真实调用后显然已经把配额用满，不会在本次会话内
     自行恢复，未做进一步重试（避免继续消耗配额）。

6. **未覆盖**：market 域另外 6 张表（`stock_minute`/`call_auction`/
   `stock_weekly`/`stock_monthly`/`market_spot`/`stock_suspend`/
   `limit_price` 等，具体清单见 `docs/reference/table_inventory.csv`
   domain=market_data 的行）；AKShare（P3）；一个月历史区间的批量下载与
   `golden config` 容差对拍（这次只测了单日 3 symbol，量级验证足够但不构成
   完整的"一个月历史区间双跑"）；`domains/market.py` 的 `fetch_stock_daily`
   自定义编排（三种复权、单日全市场批量）未实现——这次只验证了单一
   `adjust="none"` 路径。

---

## P3 akshare 与切源

1. capability spike：确认 akshare 对 market 8 张表的真实覆盖（历史范围、字段）
2. 拆源：现在 `akshare_adapter.get_stock_daily` 内部在腾讯/新浪/东方财富之间静默
   换路、精度不同。按实际上游拆成不同 Source
3. 验证切源发生在引擎：主源返回 `unsupported`/失败时，引擎换备源；Source 内部无 fallback

verify：注入"tushare 主源失败"，断言引擎调了 akshare 且 raw manifest 记录了两次请求

> 这是整个迁移最重的体力活（akshare_adapter 6477 行）。如果 P3 拖太久，可以先只
> 迁 tushare 把 P4 推进起来，akshare 单独排期——但"切源归引擎"在 P4 完成前只是
> 纸面承诺，不要在文档里当既成事实。

---

## P4 逐 domain 迁移（15 个域）

按依赖和风险排序，每个域一个独立 PR：

```
valuation(5) → financial(14) → index_industry(9) → money_flow(3) → shareholder(5)
→ fund(8) → corporate_event(8) → trading_event(8) → macro(15) → concept(4)
→ theme(2) → auxiliary(5) → news(1) → news_event(12) → esg(0)
```

每个域的固定动作：

```
1. 从 fetcher.py 把该域的 @register_handler 搬进 domain 文件；
   能用默认实现的直接删（67 个自定义 handler 里预计 55 个可删）
2. 本地计算的表（limit_data / limit_up_pool / limit_down_pool）
   改写为 source="stock_daily" + transform=...，不作为特殊表
3. 从各 adapter 切片复制该域的 get_*
4. 与旧链对拍，口径同 P2
```

verify：每域对拍通过 + 该域相关测试全绿 + 引擎目录 diff 为空

---

## P5 读取切换

前面 P1–P4 只切了**写**。读还走旧 `storage.py` / `router.py`。这一步切读：

```
1. AbstractDataSource 自动装配版上线，与旧 storage 并存
2. 逐 domain shadow compare：同一 query 两边各读一次，比对结果
3. 因子零改动验证：跑一遍现有因子 + 回测，结果 checksum 与切换前一致
4. 通过后把 Context 里的 data_source 指向新 view
5. 删除 router.py 的隐式联网 fallback
```

verify：因子/回测结果 checksum 完全一致（这是唯一可接受的标准，不能有"容差"）

回滚：Context 里换回旧对象，一行配置。

---

## P6 收尾

```
1. 把 schemas/contracts/<domain>.py 的 TableDef 声明搬进对应
   data_v2/domains/<domain>.py，和该域的 DomainMixin 例外方法合并到同一个
   文件——双跑期两者分居两处是 P1–P5 的临时约束（见
   docs/design/data_v2_and_data_download_v2_20260803.md §2.2.1），旧引擎
   删除后这个约束不再存在，"schema = mixin" 才算落地成一个文件
2. 删 schemas/contracts/（合并完后清空）、schemas/base.py 里 AutoRegistry
   专用的字段和 table_def_to_cache_table（如仍被其它地方引用则保留）、
   data/_registry.py、fetcher.py、router.py、storage.py 的自动化部分
3. data_v2 → data、data_download_v2 → data_download 改名
4. 删除 data_cache/market_data_v2，统一回 market_data（需按仓库红线征得同意）
```

改名放最后：迁移期间 import path 带 `_v2` 是明确的信号，改早了反而分不清哪份是活的。

---

## 各阶段产出与体量估计

| 阶段 | 新增代码 | 删除代码 | 可独立交付 |
|---|---:|---:|---|
| P0 | ~0（一次性脚本用完即删） | ~1500（手写 CacheTable） | 是 |
| P1 | 355（实际；估~900，收窄未搬未经验证的增量/并发逻辑）+ 250 测试 | 0 | 是（骨架 + 假表，已完成） |
| P2 | ~800 | 0 | 阻塞：无 Tushare/AKShare 凭证 |
| P3 | ~600 | 0 | 是 |
| P4 | ~500（例外的 fetch_*） | ~2500（fetcher handlers） | 每域一个 PR |
| P5 | ~200 | ~3000（storage/router 读路径） | 是 |
| P6 | 0 | ~4000 | 是 |

净变化：约 -10500 行，且 107 张表的声明代码为 0，`data_download_v2` 从此不再增长。

---

## 不要做的事

1. 不整体复制 `data/` `data_download/` 成 `_v2`（理由见第 0 节）
2. 不把 107 张表的 schema 重新表达一遍——`TableDef` 原样复用，既不手抄也不生成 `.py`
3. 不在 P2 通过前往引擎里加任何表名分支；发现需要改引擎，记下来集中评估
4. 不在双跑期同时写两处正式缓存，任何时刻只有一条链在写
5. 不看到对拍结果再放宽容差——golden config 跑数前定
6. 不在 P5 之前动因子代码——读路径没切之前因子应该完全无感

---

## 下一步

P0（P0.1/P0.2/P0.3）和 P1 已完成（见各节"实际执行记录"）。P2 起需要
Tushare/AKShare 真实凭证才能做下载和双跑对拍，本沙箱环境未配置——凭证到位后
的第一件事是 `data_v2/sources/tushare.py`：实现 market 域 8 张表的真实
`fetch()`，接进 P1 已经用假表验证过的 `download_and_write`/`build_view` 链路，
不需要再改骨架本身。
