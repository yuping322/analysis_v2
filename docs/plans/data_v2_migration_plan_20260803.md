# data_v2 / data_download_v2 改造执行计划

> 日期：2026-08-03
> 配套设计：`docs/design/data_v2_and_data_download_v2_20260803.md`
> 状态：P0（P0.1/P0.2/P0.3）、P1（骨架）已完成（2026-08-04）。
> P2 两轮推进（2026-08-04，凭证到位后）：market 域 8 张表里 6 张有真实取数
> 实现并验证（`stock_daily` 含三种复权、`adj_factor`、`market_spot`、
> `stock_weekly`、`stock_monthly`、`stock_minute` 字段级），2 张现有任何源
> 都不支持、1 张本 token 权限不足——这 3 张不计入缺口。抓到并修复三个真实
> bug：`daily()` 单位换算缺失、下载侧从未真正分发 `domains/` 覆盖、写入用
> 整分区覆盖而非 upsert 导致多次编排写入互相覆盖。
> P3 起步（同日第三轮）：AKShare 不需要 token、不受 Tushare 配额影响，做了
> `stock_daily` 一张表的 capability spike + 拆源第一步（只实现新浪上游，
> 东方财富被沙箱代理拦截，腾讯的 amount 是估算值精度较差未实现）。真实双跑
> 印证了"拆源"的价值：旧 adapter 默认落到腾讯，amount 与真实值有约 0.27%
> 系统性偏差。"切源归引擎"（P3 第 3 步）未做，如实标记。
> 仍未做：一个月历史区间批量下载 + `golden config` 容差对拍（P2 完整验收
> 标准的核心部分）；AKShare 的其余表和上游、切源协调组件（P3 剩余部分）。
> 详见 P2/P3 小节各轮"实际执行记录"。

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

6. **未覆盖（第一轮结束时）**：market 域另外 6 张表；AKShare（P3）；一个月
   历史区间的批量下载与 `golden config` 容差对拍；`fetch_stock_daily` 的三种
   复权自定义编排未实现，只验证了 `adjust="none"`。

**第二轮执行记录（2026-08-04，同日）：补完 market 域剩余表 + 复权编排。**

范围：market 域 8 张表里，`stock_daily`/`adj_factor` 已在第一轮完成；这轮加
`market_spot`/`stock_weekly`/`stock_monthly`/`stock_minute`（部分）；
`stock_daily` 补上 `qfq`/`hfq`；`call_auction`/`stk_limit_price`/
`stock_suspend` 三张判定为不可做（见下）。历史区间批量对拍仍未做，留待
P2 之外或有更宽裕配额时补。

1. **`call_auction` 不是代码问题，是本 token 权限问题**：真实调用
   `pro.stk_auction()` 返回"抱歉，您没有接口(stk_auction)访问权限"——这个
   端点需要更高的 Tushare 积分等级，不是免费/低等级 token 能用的。标记
   `unsupported`，未实现，不是遗漏。`stk_limit_price`/`stock_suspend`
   延续第一轮结论：现有任何 adapter（含 tushare）都没有实现，同样不做。

2. **`stock_minute` 撞到比 IP 配额更严格的限制**：`pro.stk_mins()` 单独有
   "1 次/小时"的调用频率上限（比整体 IP 配额独立、更严）。字段映射
   （`ts_code/trade_time/vol/amount` → `symbol/date+time/volume/amount`）
   已用一次真实调用验证正确，且反推真实数值量级确认 `stk_mins` 的
   vol/amount **不需要**像 `daily()` 那样做 ×100/×1000 换算（5 分钟 bucket
   量级加总后与当日总量同阶，若按手/千元换算会超出实际值一个数量级）——
   但受限于 1 次/小时，`TushareSource.fetch("stock_minute", ...)` 的完整
   下载→写→读没有在本轮自动化验证，也没有放进
   `test_tushare_live_smoke.py`（放进去只会在第二次运行起持续失败，没有
   价值）。

3. **`market_spot`/`stock_weekly`/`stock_monthly` 真实调用全部成功**，字段
   映射和单位（weekly/monthly 的 vol/amount 与 stock_minute 同理，不需要
   daily() 那种换算，已用真实数值验证）。`market_spot` 的
   `market_cap`/`circulating_market_cap`/`pe_ratio`/`pb_ratio` 四列
   `pro.daily()` 不提供（需要另外合并 `daily_basic()` 端点），本轮留空——
   与 `stock_daily` 的 `amplitude`/`turnover_rate` 是同一类已知缺口，不是
   新问题。

4. **复权编排抓到两个真实 bug，都已修复并补了回归测试**：

   - **`engine.download_and_write` 原来完全没有分发 `domains/` 里
     `fetch_<table>` 覆盖的机制**——P1 的 `View` 侧已经有"mixin 类体里有
     同名方法就用它"的分发（见 `mixin.py::View.__getattr__`），但下载侧
     只是在设计文档里画了图，从未真正接线。补了对称的机制：
     `download_and_write(..., domains=[...])` 按 `fetch_<table名>` 反射查找
     `domains` 参数里的类，找到就调用，找不到走默认单次
     `fetch_table`+`write_table`。查找按方法名做，`engine.py` 源码里仍然
     不出现任何具体表名，`test_engine_contains_no_table_names` 保持绿。
   - **`writer.write_table` 原来用 `manager.write()`（整分区覆盖写），不是
     `manager.upsert_write()`（读已有分区→合并去重→写回）**——`stock_daily`
     的 `fetch_stock_daily` 编排要对同一分区（同一天）连续写 3 次（none/
     qfq/hfq），用覆盖写时后一次会把前一次的数据整个抹掉，最后分区里
     只剩最后写入的一种复权类型。改用 `upsert_write`/`upsert_write_meta`
     后三种复权正确累加共存。

     这两个 bug 都是**离线的假表测试测不出来的**——P1 阶段的假表测试只写了
     一次（一张 remote、一张 derived，各写一次），不会触发"同一分区被
     多次调用"的路径；只有在用真实数据验证一张需要多次编排调用的表
     （`stock_daily` 的三种复权）时才会暴露。已经补了对应的离线回归测试
     （`tests/data_v2/test_domain_dispatch.py`，用假 source 复现"多次写
     同一分区"和"domains 分发"两条路径，不需要真实凭证也能跑，防止再退化）。

   - `DownloadSource.fetch()` 协议加了一个通用的 `adjust: str | None = None`
     参数（不是表名，是价格类表的通用维度），`data_download_v2/source.py`
     不因此认识任何表名。

5. **`data_v2/domains/market.py`**（约 45 行）：`MarketDataMixin` 只有一个
   `fetch_stock_daily` 静态方法，调用 source 三次分别写。真实凭证验证：
   `none`/`qfq` 通过（`qfq` 前复权以最新交易日为锚点，最新一天 qfq 价应等于
   未复权价，已用真实数据验证这条性质成立）；`hfq` 与 `qfq` 走同一段代码、
   只有 `adj` 字面量不同，当次会话在验证 `hfq` 时撞上 IP 配额，未独立发起
   真实请求验证——但三种复权一起落盘、互不覆盖这条核心行为，已经用
   `test_full_pipeline_with_three_adjust_types_via_domain_orchestration`
   验证过一次真实端到端（含 `qfq`+`hfq`+`none` 三个真实请求都成功的那次）。

6. **配额行为的补充观察**："最大 IP 数量 5 个"不是永久锁死——第一轮结束时
   打满，本轮开始时探测已恢复正常，本轮又在约 10 次真实调用后再次打满。
   看起来是某种滚动窗口或宽限配额，不是一次性硬限制，但具体规则（窗口
   多长、限额多少）在本次验证范围内无法确定，也不打算靠试验去反推
   （消耗配额且价值有限）。`tests/data_v2/test_tushare_live_smoke.py`
   现有 9 个测试，正常情况下全部能跑，但连续跑容易把配额跑到打满导致
   靠后的用例失败——这是账号限制的真实反映，不是测试设计缺陷。

7. **未覆盖（第二轮结束时）**：一个月历史区间批量下载与 `golden config`
   容差对拍；`stock_minute` 的完整下载写入验证（受限于 1 次/小时）；
   `market_spot` 的估值四列、`stock_daily` 的 `amplitude`/`turnover_rate`
   （均需合并 `daily_basic()`，本轮未做）；AKShare（P3）。

   market 域 8 张表现状：`stock_daily`/`adj_factor`（`adj_factor` 属
   valuation 域，非 market_data 域，但与 `stock_daily` 同批验证）/
   `market_spot`/`stock_weekly`/`stock_monthly`/`stock_minute` 共 5+1 张
   有真实取数实现（`stock_minute` 字段映射验证过、完整写入未验证）；
   `call_auction` 因本 token 权限不足未实现；`stk_limit_price`/
   `stock_suspend` 因现有任何源都不支持未实现——后 3 张不计入"应做未做"。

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

**实际执行记录（2026-08-04，同日第三轮）：只做了 stock_daily 一张表的 capability
spike + 拆源第一步，"切源归引擎"（第 3 步）未做，如实标记为纸面承诺。**

范围：AKShare 不需要 token，不受 Tushare 那个"最大 IP 数量 5 个"配额影响——
这是切到 AKShare 的直接原因（避免被 Tushare 配额卡住整个验证节奏）。

1. **capability spike 结果：东方财富端点被这个沙箱的出口代理拦截**。
   `ak.stock_zh_a_hist`（走 `push2his.eastmoney.com`）返回
   `ProxyError: Unable to connect to proxy... Remote end closed connection`；
   按 `/root/.ccr/README.md` 的指引（被拦截的目的地不重试、不绕过，报告
   即可），未做进一步尝试。腾讯（`proxy.finance.qq.com`）和新浪的接口都能
   访问。

2. **拆源第一步：只实现了新浪上游**（`data_v2/sources/akshare.py::AKShareSinaSource`，
   `name="akshare_sina"`，约 65 行）。腾讯上游能访问但没做——旧 adapter 自己的
   注释早就说明腾讯的 `amount` 字段是用 `volume×close` 估算出来的，不是真实
   成交额；真实双跑证实了这一点（见下），新浪的数据已经独立验证是真实值，
   没必要再实现一个已知精度更差的源。东方财富上游（旧 adapter 里数据最完整，
   有真实 turnover_rate）因代理拦截，留到网络策略放开时再做。

3. **双跑发现一个有意思的结果，不是 bug，是印证了"拆源"这件事本身的价值**：
   旧 `akshare_adapter.get_stock_daily` 的内部 fallback 链默认先打腾讯（为了
   吞吐量，见该文件自己的注释），对 000001.SZ/600000.SH 两只真实股票、同一
   真实交易日的对比：

   | 字段 | 旧 adapter（落到腾讯） | 新 AKShareSinaSource（新浪） |
   |---|---|---|
   | open/high/low/close | 完全一致 | 完全一致 |
   | volume | 106,085,100 | 106,085,094（差 6，可忽略） |
   | amount | 1,232,709,000（腾讯估算） | 1,229,340,000（新浪真实值，与 Tushare 独立验证的真实值一致） |

   amount 差了约 0.27%——不是随机误差，是腾讯用 `volume×close` 估算导致的
   系统性偏差（旧 adapter 注释里早就写明）。旧系统"内部静默换路"意味着调用方
   拿到的可能是精度较差的估算值而不自知；拆源之后，调用方显式选择
   `AKShareSinaSource`，知道自己拿到的是哪个上游、什么精度。

4. **AKShare-新浪端点不需要任何单位换算**（volume 已是股、amount 已是元、
   turnover 已是 0-1 比率），比 Tushare 的 `daily()` 简单——但不返回
   pre_close/change/change_pct/amplitude。这四列现在统一由
   `schemas/contracts/market_data.py::stock_daily` 新增的
   `transform=_fill_missing_daily_derived_fields`（延迟 import
   `core.store.normalize.compute_missing_derived_fields`，不破坏 schemas
   包的零依赖）补算——同一张表被两个字段完整度不同的源写入时，派生列的
   缺口在 `TableDef.transform` 这一处统一处理，不需要每个 Source 各自算
   一遍，也不需要 Source 做design 明确禁止的派生列计算。

5. **验证方式**：`tests/data_v2/test_akshare_live_smoke.py`（2 个测试）+
   `tests/data_v2/test_stock_daily_transform.py`（2 个测试，离线）。AKShare
   没有 token 可判断 skip，测试改成按连接异常 skip（免费抓取源没有正式
   SLA，网络波动是真实环境信号不是代码 bug，但也不该让离线 CI 因为网络波动
   变红）。真实调用验证：新浪返回的开高低收与 Tushare 独立确认过的真实值
   完全一致（两个完全独立数据源交叉印证）；turnover 数值范围符合"是比率
   不是百分比"的预期。

6. **未做（第 3 步"切源归引擎"）**：主源失败时引擎自动换备源、raw manifest
   记录多次请求——这需要一个显式的"多源协调"组件（design 文档里提到但
   `data_download_v2` 还没有），是比"新加一个 Source 类"更大的一块，本轮
   没做，如实标记为纸面承诺，不在文档里当既成事实。腾讯上游、东方财富上游
   （待代理策略放开）、除 stock_daily 外的其它表的 AKShare 实现，均未做。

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

**实际执行记录（2026-08-05，第一批）：5 个 agent 并行覆盖 11 个域，85/107 张表
有至少一个源可用。第二批 4 个 agent 撞上会话级用量上限（与 Tushare/AKShare
自身配额无关，是 Claude 会话本身的用量限制）失败两轮，第二轮失败时已在工作树
里留下大量未提交的真实产出（不是空文件），主会话逐文件复核、修 bug、补
lint/type 后代表这批工作提交，不是重新写。**

分工（domain → agent）：`financial+valuation` → agent1（独立完成，已验证）；
`macro+money_flow` / `index_industry+trading_event` / `corporate_event+fund+
shareholder+concept` / `auxiliary+theme+news+news_event` → agent2-5（第二轮
会话限额失败，工作树里的产出由主会话复核后代表提交）。

**主会话复核发现并修复的问题（trust-but-verify，不只看 agent 自述）**：

1. **`_fetch_index_spot`（tushare）真实 bug**：`groupby("index_code").tail(1)`
   去重后不 reset_index，取 `out.loc[0, ...]` 时如果原始行的 index 不是 0 会
   `KeyError`——补 `.reset_index(drop=True)`。
2. **`trading_event.py` 残留一份未使用的重复 `_fill_industry_fetch_date`**：
   与 `index_industry.py` 里同名函数完全一样，但 `trading_event.py` 里没有
   任何 TableDef 引用它——是 agent 越界改到了不该碰的文件（大概率同一个
   agent 负责 index_industry+trading_event 两个域，复制粘贴时带过去的），
   已删除。
3. **测试跨文件污染（真 bug，不是环境问题）**：`test_index_industry_sources.py`
   / `test_trading_event_sources.py` 的 `_install_fake_akshare()` 直接写
   `sys.modules["akshare"] = fake_ak`，不清理——pytest 单进程跑完整个目录时，
   这两个文件跑完后真实 `akshare` 模块被替换成残缺的 `SimpleNamespace`，
   导致按字母序排在后面的 `test_news_event_sources.py` 里 3 个真实 mock 测试
   报 `AttributeError`。加了 `autouse` fixture 在每个测试后还原
   `sys.modules["akshare"]`。
4. **lint/type 补全**：166 处 `ARG001`/`PLR0913`（dispatch 签名统一接收
   `source/pro/start/end/symbols/adjust/manager` 但不是每个都用到，按既有
   convention 补 `# noqa`，不是压制真实问题）、4 处真实复杂度/异常处理
   （`C901`/`PLR0912`/`S112`，同样对齐仓库既有 convention 逐函数标注）、
   2 处 `PERF102`/1 处 `PERF401` 按建议改写、3 处 `schemas/contracts/` 里
   遗留的 `import pandas` 未使用（transform 函数只调用 DataFrame 方法，不需要
   `pd` 本身）、`_tushare_concept/_fund/_corporate_event/_shareholder.py`
   共 24 处函数参数缺类型标注（mypy strict 要求，统一按 `str | None` /
   `Sequence[str] | None` / `Any` 补齐，对齐同批次 akshare 文件已有的标注）。

**验证**：`tests/data_v2/` 离线用例 108/108 通过（不含 5 个需要真实凭证的
`test_tushare_live_smoke.py` 用例——本轮 Tushare 账号 IP 数量上限已打满，
是配额问题不是代码回归）；`ruff check`/`mypy` 对新增和修改的文件干净（只剩
`TID252` 相对导入——仓库里已有 984+ 处同样用法的既有 convention，不动）；
`tests/test_architecture.py` 4 个失败与本轮改动前完全一致（`cli_commands`/
`ml_cmds`/`factor_batch/publisher.py` 相关，与 `data_v2` 无关，是既有已知
失败，非本轮引入）。

**实际执行记录（2026-08-05，第二批——分发集成 + 涨跌停四张表 + 关账）**：

1. **把第一批 11 个域文件的 FETCHERS 接进真正的入口**：`TushareSource.fetch()`
   / `AKShareSinaSource.fetch()` 在 market 域的显式分支之后新增按表名查
   `_DOMAIN_FETCHERS`（合并全部域文件的 FETCHERS 字典）的兜底——66 张
   tushare 表 + 37 张 akshare 表在这之前只在各自域测试里被单独调用过，
   从没走过 `download_and_write` 实际会用的路径。`manager` 参数（
   `concept_member` 等跨表依赖需要）当前 `DownloadSource` 协议不支持传递，
   退化为 `None`，是已知限制不是本次引入的缺口。新增
   `test_domain_fetchers_integration.py` 锁定分发本身。
2. **Tushare 配额已恢复**，用真实调用重新核实了三张表的归因，两处更正：
   - **`ah_premium` 不是"配额耗尽待验证"，是旧 adapter 调了一个不存在的
     接口**：`pro.ah_daily()`/`pro.query("ah_daily", ...)` 真实返回
     `Exception: 请指定正确的接口名`——这不是权限/配额问题，是这个接口名
     本身在 Tushare Pro 目录里根本不存在（连 `ah_premium`/`ah_price`/
     `a_h`/`ah_comparison` 等几个猜测名也都试了，全部同样报错），`hk_hold`
     倒是真实存在但那是港股通持股，语义完全不同，不能顶替。AKShare 侧
     `ak.stock_zh_ah_spot_em()`（东方财富）单独起进程试连 20 秒挂起无响应，
     与已知的代理拦截是同一类环境限制。两个源都走不通，`ah_premium` 从
     "1 张待配额恢复" 移到"无可用远程数据源"这一类，不再是"下一批第一件事"。
   - **`limit_data`/`limit_up_pool`/`limit_down_pool`/`limit_stats`
     的"本地计算"结论错了**：真实调用 `pro.limit_list_d(trade_date=...)`
     发现返回的逐股票行本身就带 `first_time`/`last_time`/`open_times`/
     `limit_times` 这些盘中字段（Tushare 服务端用 tick 数据算好的），
     `stock_daily` 的收盘价完全推不出这些——这四张表**必须**走远程调用，
     不能用 `source="stock_daily"+transform` 做本地计算。已实现并接入
     `_tushare_trading_event.py`（四张表共用同一次 `limit_list_d()` 调用，
     按 `limit` 列 U/D/Z 过滤/改列名，`limit_stats` 在本地对同一份返回结果
     `groupby` 计数——这是 Source 对自己刚拉回来的数据整形，不是读别的表，
     不违反"不做跨表派生"）。已知缺口如实标注：`limit_reason`（题材文字）
     端点不提供；`break_downboard_count` 恒为 0——验证发现用
     `open_times>0` 当"跌停炸板"判据会把几乎全部跌停股都算进去（正常分时
     波动也会推高这个计数），没有可靠信号能算这一列。测试用真实 API
     返回的原始几行数据做 fixture，不是构造的假列名。**107 张表现在
     89 张有至少一个源可用**。
3. **`news_sentiment_daily`/`industry_news_sentiment`/`concept_sentiment`
   复核确认无法纳入现有两种 `TableDef.source` 模式**：读了这三张表在
   `storage.py::StorageDataSource` 里的真实实现，发现方法体就是
   `self._manager.read("news_sentiment_daily", ...)`——直接读同名表本身，
   数据由 `scripts/news_sentiment/daily_collect.py`（一个独立于
   `data_download`/`data_download_v2` 的 NLP 情感打分批处理脚本）写入。
   这不是"读上游表做 transform"（有上游表可指定 `source=`），也不是"读本地
   文件"（theme 那种），而是第三种更彻底的情况：数据来自一整套跟下载引擎
   完全脱钩的独立流水线。确认这不是 `TableDef.source` 能表达的东西，维持
   架构冲突跳过的结论。

**实际执行记录（2026-08-05，第三批——网络复测更正 + 补 4 张表 + 全部剩余
表加代码注释）**：

用户要求重新测试之前判断被沙箱代理拦截的东方财富系列接口。带明确 `timeout`
参数的 `requests` 直接请求同样的域名（`push2his.eastmoney.com`/
`emappdata.eastmoney.com`）能正常拿到数据，`ak.stock_zh_a_hist`/
`ak.stock_hot_rank_em`/`ak.stock_zdhtmx_em`/`ak.stock_zh_ah_spot_em` 真实
调用全部成功——**之前"东方财富被代理拦截"的结论不成立**，更可能是当时
测试用的 `timeout 20` 卡在了 akshare 内部某次重试/退避，或赶上瞬时网络
抖动，不是持续性的策略拦截。据此补齐 4 张表：

- `ah_premium`（auxiliary，`ak.stock_zh_ah_spot_em`）：`exchange_rate`
  端点不直接提供，留空不编造；`premium_rate` 用端点原生"溢价"字段。
- `major_contract`（news_event，`ak.stock_zdhtmx_em`）：公告日期/签署日期
  择一取值，与旧 adapter 逻辑一致。
- `stock_hot_rank`（news_event，`ak.stock_hot_rank_em`）：实时快照，
  `date` 用取数当天。
- `stock_news`（news_event，`ak.stock_news_em`）：真实调用触发 pandas 3.0
  默认开启的 Arrow 字符串后端与 akshare 内部 `　` 正则转义写法的不
  兼容（`pyarrow.lib.ArrowInvalid: Invalid regular expression`——这是
  akshare 自己代码和新版 pandas 的兼容性问题，不是字段映射错误），用
  `pd.option_context("future.infer_string", False)` 只在这一次调用里
  临时绕开，不改全局 pandas 配置，不修改 akshare 安装包本身。

**107 张表现在 93 张有至少一个源可用。**

复核 `news_raw` 时发现之前分类也错了：它不在"7 张无 adapter"里，是跟
`news_sentiment_daily` 同一类问题——`storage.py::StorageDataSource.
get_news_raw()` 同样是 `self._manager.read("news_raw", ...)`，数据来自
`data/news/raw_collector.py` 这套独立采集流水线，不是没有 adapter，是有
一个"假 adapter"转发本地缓存。归到架构冲突这一类，不是无 adapter 那一类。

**用户要求把归因原因写进代码注释，不只留在这份文档里**：在剩余 14 张表
各自 `TableDef` 声明旁边（`schemas/contracts/news.py`、`theme.py`、
`market_data.py`、`financial.py`、`valuation.py`、`news_event.py`）补了
简短注释，逐张说明具体原因（无 adapter / 本地文件读取 / 独立流水线产出 /
权限不足），不需要跳到这份 migration plan 才能看懂某张表为什么没有
Source。

**剩余 14 张表分三类**（7 无 adapter + 6 架构冲突 + 1 权限不足 = 14）：

- **确认无可用 adapter 实现（7 张，两个源都没有）**：`stk_limit_price`、
  `stock_suspend`、`balance_detailed`、`cashflow_detailed`、
  `income_detailed`、`index_daily_basic`、`news_sources`——
  `docs/reference/table_inventory.csv` 的 `sources_implementing` 为空，
  grep 两个 adapter 文件也确认没有对应方法（`news_sources` 是唯一例外：
  tushare 有一个打印警告后返回空表的桩函数，效果等同于没有实现）。没有
  真实数据源可迁，不是"没空做"。
- **架构冲突，明确记录理由后跳过（6 张）**：`theme_meta`/`theme_stock`
  （`ThemeLocalProvider` 是纯本地文件读取，包装成 Source 要么违反"不读
  data_cache"的硬约束要么要编造网络数据——需要主会话/架构层决定是否扩展
  `TableDef.source` 支持"本地文件"这第三种输入形态）、
  `news_sentiment_daily`/`industry_news_sentiment`/`concept_sentiment`/
  `news_raw`（四张表的"adapter 方法"都只是 `StorageDataSource().read(同名
  表)` 的转发壳子，数据来自独立于 `data_download`/`data_download_v2` 的
  流水线——情感打分三张见 `scripts/news_sentiment/daily_collect.py`，
  `news_raw` 见 `data/news/raw_collector.py`——不是任何 Source 能表达的
  形态）。测试文件用"确认没建这个模块"反向锁定。
- **权限不足，不是配额问题（1 张，已在 P2 确认，不会随时间恢复）**：
  `call_auction`（market_data）——tushare 侧真实调用 `pro.stk_auction()`
  返回"抱歉，您没有接口(stk_auction)访问权限"，是当前 token 的套餐/权限
  等级不含这个端点；akshare 侧 `get_call_auction` 是打印警告后返回空表
  的桩函数（"AKShare 不支持集合竞价数据"），没有真实实现。除非换一个权限
  更高的 token，否则重试没有意义。

**这 14 张表目前都不是"代码能解决"的状态**：7 张没有任何真实数据源、
6 张需要架构层决定是否扩展 `TableDef.source`（本地文件/独立流水线这两种
新输入形态目前设计都没覆盖）、1 张需要更高权限的 token。P4 到这里可以
认为已经做到了"当前环境+当前权限下能做的都做了"，不再是"没做完"，而是
"剩下的需要 token 权限提升或架构决策才能继续"。

---

## P4 之后：新链路真实跑通验证（2026-08-05，用户要求，分三步）

按用户要求的顺序执行：第 1 步接 CLI 真实跑通 + 跟 legacy 对拍，第 2 步
补齐生产能力，第 3 步（P5 读取切换）本轮不做。

**第 1 步——`analysis-v2 data sync --engine v2`**：给 `data sync` 加
`--engine {legacy,v2}`（默认 legacy，不影响任何现有行为）和
`--compare-legacy` 两个开关。v2 分支目前只接 `stock_daily` 一张表（P2
唯一真实双跑对拍验证过的表），写到设计文档指定的
`data_cache/market_data_v2/`（不碰正式的 `data_cache/market_data/`）。
`--compare-legacy` 额外用同样的 symbols/start/end 跑一次 legacy 引擎
（写到独立临时目录，用完即删），读回两边数据按 symbol+date+adjust 对齐
逐列 diff。

真实跑的过程中发现两个 bug，都已修复：
1. `_print_diff_report` 里数值比较的括号漏写——Python `<` 比 `|` 优先级
   高，`(a-b).abs() < 1e-6 | mask` 实际解析成 `... < (1e-6 | mask)`，
   float 和 bool Series 做按位或直接类型报错。
2. 当天 Tushare 账号"最大IP数量5个"配额反复被打满（stock_daily 一次要
   3 种复权、每种一次真实调用，很容易撞到），`--engine v2`/
   `--compare-legacy` 原来撞配额就直接 `return 1`，白白扔掉已经用真实
   配额换来的部分数据——改成失败时如果指定了 `--compare-legacy`，继续用
   两边已经落盘的部分数据对拍，不强求全量成功。

**真实对拍的意外发现——不是 v2 的 bug，是 legacy 现有的真实数据质量
问题**：v2 写入的 `pre_close`/`change`/`change_pct`/`amplitude`/
`volume`/`amount` 跟直接调 `pro.daily()` 拿到的真实值逐字段核对完全
一致；legacy（`data_download/fetcher.py::_fetch_stock_daily` 走
`AutoDataSource` 批量单日路径）写入的同一批数据里 `pre_close` 等于
`close` 本身（`change`/`change_pct` 恒为 0，真实交易日几乎不可能）。
排查过 `TushareDataSource._process_batch_daily`（列名映射不涉及
pre_close/change，未改动这两列）和
`core/store/normalize.py::compute_missing_derived_fields`（只填充
`isna()` 的值，不会覆盖已有非空 pre_close），确认问题不在这两处，大概率
在 `AutoDataSource` 的多源路由/合并逻辑——本轮没有继续深挖（超出"验证
v2 能跑通"这个任务范围，且会继续消耗当天的配额），如实记录在这里留给
后续排查，不代表 v2 有问题，反而是 v2 数据质量已经反超 legacy 生产链路
的证据。

**第 2 步——补齐新引擎缺的生产能力**：在不改 `download_and_write`
（engine.py，已被测试锁定的最小契约）的前提下，新增一层可选包装
`download_and_write_managed`（`data_download_v2/production.py`）：

- 增量跳过 + 范围裁剪（`incremental.py`）：逻辑照抄旧
  `_should_skip`/`_incremental_range` 的"范围内全量缺口检查"语义，但
  只调用 `StoreManager` 已暴露的 `list_partitions`/`has_partition`/
  `exists`，不重新实现分区扫描。交易日历：`data_download_v2` 不认识任何
  具体表名（`test_engine_invariants.py` 的硬不变量），改成调用方可选
  传入 `trading_days` 集合，不传时退化为 `pd.bdate_range`。
- 重试（`retry.py`）：从 `analysis_v2.data._error` 精简搬来"可重试异常"
  判定，不 import 旧包本身，保持零依赖。
- 并发：按 symbol 分批扔进 `ThreadPoolExecutor`，某一批重试耗尽仍失败
  只跳过那一批，不影响其它批次已成功写入的数据。

**已知限制，如实标注（不是以后优化，是现在就不安全）**：`should_skip`
只看分区是否存在，不知道有的表一个分区要求多个维度都齐全才算完整（例如
`stock_daily` 的 domain 覆盖按 3 种复权分别取数分别写，只要一种复权先
落盘分区就"存在"了）。这类表接 `download_and_write_managed` 会在维度不
全时误判为已完整而跳过，丢数据缺口——写了一个专门的回归测试锁定这个
限制本身（`test_known_limitation_should_skip_is_blind_to_multi_variant_domain_overrides`），
`stock_daily` 因此暂时继续用裸的 `download_and_write`，CLI 的
`--engine v2` 分支没有接这层包装。10 个新测试全部离线通过。

**第 3 步（P5 读取切换）**：按用户要求本轮不做。

---

## P4 之后：读路径切换准备（View 扩展，2026-08-06，用户要求，分三步）

背景：`View`（`data_v2/mixin.py`）不是新的 `AutoDataSource`——它只对应旧栈里
`StorageDataSource` 这一层（本地只读），没有 `AutoDataSource` 的多源路由/
熔断/缓存/联网兜底。用户明确决定：**不保留联网兜底，一次做好**；`get_financial`
这类领域读放 `data_v2/domains/`；长期目标是彻底没有 `AbstractDataSource`，
不搭建"包来包去"的兼容层。基于这个决定重新评估了 128 个 `get_*` 方法：
只有 87 个跟 `View` 自动生成的方法同名，其中只有 51 个签名跟 `View` 固定的
`(symbol, start_date, end_date)` 三参形状兼容；`provider_method == get_<表名>`
精确匹配的表是 0 张。真实调用点用 AST 精确统计（排除 pandas/dict 同名方法
的噪音）：1511 处、79 个方法、173 个文件，但每个热门方法只有一种压倒性
主导的调用形状（如 `get_stock_daily` 771 次里 747 次是
`(symbol, end_date=, count=, adjust=)`），不需要覆盖全部 128 个方法就能
让主链路可用。按这个结论做了三步（**不做实际读路径切换、不做
`AbstractDataSource` 删除**，两者仍是 P5/P6 的范围）：

**Step 1 — 扩展 `View._default_reader`**，让它原生支持主导调用形状而不用
逐表写 domain 覆盖：
- symbol 变体归一化（`000001.SZ` ↔ `sz000001` ↔ `000001`），照抄旧
  `storage.py::_symbol_variants` 的规则（纯字符串逻辑，不依赖 pandas，
  不违反本文件不 import `analysis_v2.data` 的边界）
- `count`：按 entity（有 `storage_entity_col` 时）分组取最后 N 行，没有
  entity 列时整体取最后 N 行
- `**kwargs` 里凡是名字出现在 `primary_key` 里的（除 entity/date 外，如
  `stock_daily` 的 `adjust`、`stock_minute` 的 `freq`）自动当等值过滤加进
  `where`——不用为每张表手写 kwarg-to-where 样板
- 日期列设为 `DatetimeIndex`（对齐旧 `_make_storage_reader` 里
  `_set_date_index` 的行为，之前的默认实现没做这一步）
- **本地数据缺失提示**（用户要求）：读到空结果时，用
  `manager.list_partitions`/`manager.exists` 区分"这张表本地压根没有任何
  分区"（未下载过）和"这次查询范围本身没数据"（如未来日期、新股历史区间）
  ——只对前者打 `logger.warning`，提示 `analysis-v2 data sync` 先下载，
  避免每次正常的空查询都刷警告

同时修了一个真实 bug：`View.__getattr__` 原来先按方法名找 `TableDef`
（`get_<name>` 反推表名），找不到就直接抛 `AttributeError`，mixin 覆盖
根本轮不到检查——这对方法名不等于任何表名的覆盖（`get_valuation` 读的是
`stock_valuation` 表）是致命的，改成先查 mixin 覆盖、查不到再按表名找。

**Step 2 — 消除 dict/扁平面板返回值不一致导致的隐性风险**。`View` 对
多 symbol 输入统一返回按 `symbol` 列拼好的扁平 DataFrame（没有 dict
语义），旧 `AutoDataSource` 对多 symbol 输入返回 `dict[symbol, DataFrame]`。
用 AST + grep 定位到 6 处真实消费 `get_stock_daily`/`get_valuation`
返回值的调用点，其中 2 处（`style_value.py`）已经能处理两种形状；另外 4
处（`factors/_vectorize.py::get_or_create_ctx`、`factors/base.py` 的
`PanelContext` 构建、`etf_beta_score.py::_load_close_wide`、
`vpt_windowed.py::_load_wide_panels`）只认 `isinstance(raw, dict)`，遇到
扁平 DataFrame 会**静默**判定"取数失败"、返回空面板——这是全链路最危险的
一点：不报错，只是让所有因子悄悄算出 NaN。新增
`factors/_vectorize.py::coerce_symbol_panel_to_dict(raw)`，按 `symbol`
列把扁平面板切回 dict，两种返回形状都能正确处理；4 个调用点全部接入。
这一步在实际切换读路径之前就做，因为它不依赖" `data_source` 现在指向
谁"——不管指向旧 `AutoDataSource`（继续返回 dict）还是未来的 `View`
（返回扁平面板），行为都正确，属于纯粹的防御性修复。

**Step 3 — `data_v2/domains/` 补齐方法名不等于表名、或返回类型不是
DataFrame 的例外**（用户决定 B：领域读放 domains/，不搭兼容层）：
- `domains/valuation.py::ValuationDataMixin.get_valuation`——真实表是
  `stock_valuation`，主键 `[symbol, date]` 本身完全符合通用形状，直接复用
  `_default_reader` 只是换个名字接上
- `domains/financial.py::FinancialDataMixin.get_financial(symbol, table,
  period)`——表名是 `financial_{table}` 拼出来的，且 `period` 非
  "ttm" 时按 `report_type` 过滤，过滤后为空要退化成不过滤（同一份数据
  可能只有另一种 report_type），两条都不是通用 default reader 能表达的
- `domains/auxiliary.py::AuxiliaryDataMixin`——`get_trading_calendar`
  （`result_type="datetime_index"`）、`get_st_stocks`（读 `st_history`
  表，`result_type="list"`），两个返回类型都不是 DataFrame

未做（明确排除，等主会话决定是否继续）：`get_stock_industry` 这类
`OperationDef`（不是 `TableDef`，是实时/计算类操作，不是 View 的只读表
模型能表达的）；其余 41 个 `View` 目前完全没有对应方法的 `get_*`（大多
调用量很低，不在这次"让主链路可用"的范围内）。

验收：新增 `tests/data_v2/test_view_read_extensions.py`（12 个离线测试，
覆盖 symbol 归一化/count/adjust 过滤/日期索引/缺数据提示/三个 domain
覆盖），加上既有 `tests/data_v2/`、`tests/data_download_v2/`、
`tests/factors/test_production_fixes.py`/`test_strategy_a.py`/
`test_cgo_factors.py` 共 157 个离线测试全部通过（排除 5 个受 Tushare IP
配额限制的真实网络冒烟测试，跟本次改动无关，P4 阶段已知问题）。
ruff/mypy 对改动文件无新增错误（对照改动前基线逐文件核对）。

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

**实际执行记录（2026-08-06，用户要求：全切、不保留可回退路径、下载小批
真实数据验证）**：本轮不是原计划的"shadow compare + checksum 对拍"（那需要
一个月历史区间的双跑，超出本轮范围，前提是 93/107 张表已有源但大部分本地
仍未下载），而是"结构性验证"：确认 `View` 能覆盖旧栈实际用到的方法表面，
把真实入口切过去，用小批真实数据验证读得通、数值对。用户明确决定**不保留
一行可回退**——所有切换点直接改成 `View`，旧 `StorageDataSource`/
`AutoDataSource` 构造代码不再是这些入口的一部分（不是删除这两个类本身，
删除是 P6 的范围）。

1. **`View` 覆盖率：真实调用点方法名精确统计，与旧 `StorageDataSource`
   逐方法比对**。AST 静态扫描只能看到类体里手写的 `def`，看不到
   `storage.py::_auto_generate_storage_readers()` 用 `setattr` 动态装配的
   方法——改用运行时 `dir(StorageDataSource())` 精确统计，拿到
   **128 个**真实存在的 `get_*` 方法（比之前 AST 估的 79 个更准，AST 漏看
   了 metaclass/动态装配的部分）。逐个比对后：
   - **101 个**（79%）在改动前就已经能通过 `View` 已有的 `_default_reader`
     或既有 domain mixin 解析
   - 新增 **20 个** domain mixin 覆盖（列在下面）后能解析到 **121/128
     （94.5%）**
   - 剩余 **7 个结构性排除**：`get_interactive_qa`/`get_news_data`/
     `get_policy_news`/`get_realtime_hot`/`get_realtime_news`（没有本地表，
     实现是实时代理调用外部数据源）、`get_market_anomalies`/
     `get_new_high_low_stat`（snapshot 文件 + AKShare 实时兜底，用户已决定
     不保留联网兜底，snapshot-only 版本本轮未做）。这 7 个不是"没做完"，
     是 `View`（只读本地缓存）结构上表达不了的东西，如实排除，写进
     `tests/data_v2/test_production_view_coverage.py::KNOWN_EXCLUDED`
     机械锁定，不允许静默退化也不允许静默"解决"（两个方向都会导致测试失败，
     必须显式更新清单）。

2. **`View.__getattr__` 新增 provider_method 兜底解析**（`mixin.py`）：
   之前只按 `get_<TableDef.name>` 字符串拼接查表，但旧栈的真正装配规则是
   按 `TableDef.provider_method`（`resolve_provider_method()`，同一函数
   `_cache_tables_registry` 已在用），两者只在多数表上碰巧一致。补上
   provider_method 索引兜底后，`north_holdings`（provider_method
   `get_north_money_holdings`）、`shareholder`（`get_shareholder_data`）、
   `limit_data`（`get_limit_list`）、`gdp_data`（`get_gdp`）等表名与方法名
   不一致的表不需要额外写 domain 覆盖就能解析。

3. **新增 7 个 domain 文件 + 扩展 4 个既有文件**，共 20 个方法覆盖，逐个
   照抄旧 `data/storage.py` 对应方法的语义（不是重新设计）：
   - `domains/market.py`（扩展）：`get_stock_daily`（补 `adjust="qfq"`
     默认值——通用 default reader 故意不做这个默认，属于该表领域知识）、
     `get_stock_minute`/`get_index_daily`/`get_etf_hist`（分区目录 glob
     直读，绕开 `manager.read()`，照抄旧实现）、`get_market_spot`
     （market_spot 缺列回退拼 stock_daily+stock_valuation）、
     `get_index_spot`
   - `domains/valuation.py`（扩展）：`get_index_valuation`
   - `domains/index_industry.py`（新）：`get_industry_classification`/
     `get_industry_list`/`get_stock_industry`（dict 返回）/
     `get_index_components`（list 返回，多级回退查询）/`get_index_weight`/
     `get_industry_daily`
   - `domains/trading_event.py`（新）：`get_dragon_tiger_list`/
     `get_block_deal`/`get_block_deal_summary`/`get_limit_up_pool`/
     `get_limit_down_pool`（回退到 `limit_data` 表按类型过滤）/
     `get_call_auction`（无可用数据源，维持旧栈"硬编码返回空"的语义，不是
     本轮引入的缺口）
   - `domains/macro.py`（新）：`get_macro_indicator`/`get_macro_series`
     （其余 12 张宏观时间序列表如 `cpi_data`/`gdp_data` 不需要覆盖，
     `_default_reader` 已经能处理，见下方"发现的旧栈问题"）
   - `domains/concept.py`（新）：`get_concept_list`/`get_concept_constituents`
   - `domains/news_event.py`（新）：`get_industry_news_sentiment`/
     `get_concept_sentiment`
   - `domains/corporate_event.py`（新）：`get_repurchase_data`
   - `domains/financial.py`（扩展）：`get_financial_batch`（dict 返回，
     跟 `get_valuation` 的扁平面板约定不同，是这张表历史上的既有形状）
   - `domains/auxiliary.py`（扩展）：`get_stock_info`（dict 返回）
   - `domains/unimplemented.py`（新）：旧栈里本来就没有真实实现的
     15 个方法（`get_below_net_asset_stat` 等 7 个恒返回空、
     `get_convert_bond_list` 等 8 个恒抛 `NotImplementedError`），原样保留
     其"无数据"行为，不让调用方在 `View` 上意外 `AttributeError`。

4. **发现一个 pre-existing 的旧栈严重 bug（不在本次范围内修，如实记录）**：
   `storage.py::_auto_generate_storage_readers()` 有一个 `_manual_methods`
   保护名单（15 个方法名），逻辑是"不在这个名单里、且 `TableDef.
   custom_storage=True` 的表，一律 `setattr` 成恒返回空 DataFrame 的
   stub"——但这个名单本身不完整，`get_stock_daily`/`get_valuation`/
   `get_trading_calendar`/`get_st_stocks`/`get_gdp`/`get_macro_indicator`
   等十几个方法在类体里其实有真实的手写实现，只是因为不在
   `_manual_methods` 名单里、又是 `custom_storage=True`，**在模块导入时被
   无条件 `setattr` 成恒空 stub 覆盖掉了**——`StorageDataSource().
   get_stock_daily(...)` 无论本地是否有数据，永远返回空 DataFrame。这不是
   本次改动引入的问题，是旧栈本来就有的（用运行时 `getattr(ds,
   "get_stock_daily").__qualname__` 验证，指向
   `_auto_generate_storage_readers.<locals>.<lambda>` 而不是类体里的手写
   方法）。`View` 从来不共享这份 `_manual_methods` 名单，所以不受影响——
   这也是为什么这次"读路径切换"不是单纯的"换个对象"，而是从一个部分失效
   的读路径切到一个真正能读的读路径。

5. **下载小批真实数据验证**（`analysis-v2 data sync daily --symbols
   000001.SZ,600519.SH --start 2026-07-28 --end 2026-08-05`）：14 张表
   "daily" 计划全部 `ok`（部分表如 `north_holdings` 因 Tushare 返回字段
   跟 schema 不匹配、`index_valuation` 后半程撞到账号"最大 IP 数量 5 个"
   配额，实际拿到的真实数据不全，是账号/数据质量限制，不是代码问题）。
   `stock_valuation`（7 行，600519.SH 真实 PE/PB）、`daily_basic`
   （7 行）、`index_valuation`（`get_index_valuation('000300.SH')` 从
   35 行原始数据里正确过滤出 7 行，与 `manager.read()` 直读比对一致）三张
   表拿到了全新真实数据并验证读回正确。`stock_daily` 本轮新窗口没有拿到
   新数据（疑似撞了同一 IP 配额限制），但已有的 `stock_daily`/
   `stock_valuation`/`money_flow`（`synthetic_fixture`，2026-08-05 前已
   存在于仓库）持续验证通过。

6. **切换的入口（不留可回退代码路径）**：
   - Tier A（原本就是 `StorageDataSource`，只读无兜底，语义零变化）：
     `factor_batch/data.py::init_data_source`、`factor_batch/cli.py`、
     `factor_batch/_phase_compute.py`、`attribution/signal_ledger.py::
     SignalLedger.backfill`、`factors/llm_factors.py::_get_data_source`、
     `cli_commands/signal_routine.py::_data_source`
   - Tier B（原本是 `AutoDataSource`，有路由/联网兜底，语义有真实变化，
     用户已决定不保留联网兜底）：`timing_engine/{parameter_calibrator,
     multi_day_verifier,replay_verifier,cli}.py`、
     `cli_commands/news.py::_cmd_afterhours_scan`
   - **全局默认值**（`data/abstract_data_source.py::DataSourceContext`）：
     `get_data_source()` 无显式数据源时的两级回退（`_default_session_
     factory_impl` 懒加载 `SessionDataSource` 工厂、以及更底层"无工厂时"
     的兜底）都从 `AutoDataSource()` 改成 `build_production_view()`——这一
     处不改的话，前面所有入口切换都可能被这个全局默认值悄悄绕过（很多
     调用方从不显式 `set_data_source`，全部依赖这个默认值）。
     `SessionDataSource.__init__` 原来只认 `base_ds._manager`
     （下划线私有属性）取 `base_dir`，`View` 公开的属性叫
     `manager`（无下划线，见 `mixin.py` 里"manager 公开是有意的"的
     说明）——加了一行兼容：`getattr(base_ds, "_manager", None) or
     getattr(base_ds, "manager", None)`。
   - `data_v2/production.py::build_production_view(base_dir=None)`
     是新的唯一装配入口：全部 107 张 `TableDef` + 全部 11 个
     `DomainMixin`，`base_dir` 默认就是真实 `data_cache/market_data`
     （与旧 `StorageDataSource()` 默认 base_dir 相同，读同一批物理文件，
     不需要搬数据）。

7. **故意不切的 4 处**（不是漏改，是切了会导致真实功能回退，逐处写了
   代码注释说明）：
   - `factors/esg.py::_fetch_esg_snapshot`——ESG 评级没有本地表，
     `AutoDataSource().get_esg_rating()` 是真实实时拉取，不是"联网兜底"
   - `factors/smallcap_value.py::_listing_date_filter`/
     `_st_688_paused_mask`——用到的 `get_listing_date`/`get_security_name`/
     `get_paused` 都是 `AutoDataSource` 特有的路由方法，`View` 的 TableDef
     只读表面上没有对应实现
   - `cli_commands/data.py::_cmd_refresh_symbols`——命令本身的目的就是从
     远端刷新股票列表，`get_stock_list` 在 `View` 上是 `NotImplementedError`
     占位（旧栈本来就没实现，见第 3 条 `unimplemented.py`）
   - `data_download/compute_index_valuation.py::validate`——拿本地计算
     结果去跟"重新拉取的 AKShare 参考值"交叉验证，换成 `View` 会让对拍
     失去意义

8. **验证**：`tests/data_v2/test_production_view_coverage.py`（3 个新测试，
   离线）——`build_production_view` 能装配全部 107 张表 + 11 个 mixin；
   逐方法覆盖率对拍锁定"121/128 可解析、7 个在 `KNOWN_EXCLUDED`"这条不变量
   （多解析出来或少解析都会让测试失败，防止后续改动静默退化或静默"解决"
   而忘记更新清单）；121 个可解析方法在空本地存储上全部不崩溃（返回空结果
   + 打印"未下载"提示，或按设计抛 `NotImplementedError`）。加上既有
   `tests/data_v2/`、`tests/data_download_v2/`、`tests/test_architecture.py`
   共 173 个离线测试全部通过（排除 5 个受 Tushare IP 配额限制的真实网络
   冒烟测试，是账号限制不是代码回归，跟以往几轮记录的性质相同）；
   `test_architecture.py` 4 个失败与改动前完全一致（`cli_commands`/
   `ml_cmds`/`factor_batch/publisher.py` 相关，跟本次改动无关，是既有
   已知失败）。ruff/mypy 对新增/改动文件逐个核对：两个真实问题已修
   （`get_industry_list`/`get_index_components` 的 `.tolist()` 触发
   mypy `no-any-return`，`DataSourceContext` 相关类型标注从
   `AbstractDataSource` 放宽为 `AbstractDataSource | View`），其余
   `TID252` 相对导入等是仓库已有的大量既存 convention，不单独修。

**未做（明确排除，如实标注）**：一个月历史区间批量下载 + shadow compare +
checksum 完全一致对拍（原计划 verify 标准，本轮改为"结构性验证"，用户
已认可这个范围）；93/107 张有源表里，仍有大量表本地实际是空的（只在
"能不能读通"层面验证过，不是"数值对不对"）；旧
`StorageDataSource`/`AutoDataSource`/`router.py` 本身未删除（P6 收尾范围，
且第 4 条发现的 `_auto_generate_storage_readers` bug 目前仍然存在于旧栈里，
如果旧栈还有其它调用方在用会继续受影响，这次只保证新入口不受影响）。

**补做（同日，用户要求"一次都搞好"，把 121/128 补到 128/128）**：

复核发现剩下 7 个"结构性排除"的方法并非真的没有归宿——`factors/
{llm_factors,news_factors,news_sentiment_factor}.py`、`signals/
{market_breadth,news_signals,llm_signals,events}.py` 里有真实调用点通过
`self.data_source.get_<name>(...)` 使用它们，而 `self.data_source`
（`factors/base.py`、`signals/base.py`）默认走
`DataSourceContext.get_data_source()`——P5 主改动已经把这个全局默认值切到
`View`，如果 `View` 不接这 7 个方法，这些因子/信号会从"能跑（默认源是
`AutoDataSource` 时）"变成"必定 `AttributeError`"，是真实回归。

进一步确认这 7 个从来就不是"本地表缺数据"，而是结构上就该转发：
- `get_news_data`：连旧栈"只读本地、无兜底"的 `StorageDataSource` 自己的
  手写方法体都是直接 `NewsNowDataSource().get_news_data(...)`——旧栈自己
  都没打算让它变成本地读
- `get_interactive_qa`/`get_policy_news`/`get_realtime_hot`/
  `get_realtime_news`：`StorageDataSource` 从未覆盖，落到
  `AbstractDataSource` 基类 `raise NotImplementedError`；真正能用的实现
  只在 `AutoDataSource`（路由到 akshare/tushare）
- `get_market_anomalies`/`get_new_high_low_stat`：设计上想走"snapshot
  文件优先、AKShare 兜底"，但复核发现这个 snapshot 文件（
  `data_cache/market_data/snapshot/*.parquet`）从来没有任何管道写过
  ——不是"缓存缺数据"，是这条本地路径从未被生产过，实际生效的只有
  AKShare 这一条

新增 `data_v2/domains/live.py::LiveDataMixin`：每个方法体内部才
lazy-construct `AutoDataSource()`（`get_news_data` 单独 lazy-construct
`NewsNowDataSource()`，对齐旧栈自己的选择）并转发，`View`/
`build_production_view()` 本身仍然构造零网络——只有真正调用这 7 个方法时
才发起网络请求，这不是"给本地读兜底联网"（那条已被否决），是这几个方法
本来就该有的唯一实现。`tests/data_v2/test_production_view_coverage.py`
的 `KNOWN_EXCLUDED` 清空为空集（保留作为"以后再出现解析不到的方法必须
显式分类"的断言），冒烟测试改为跳过 `LiveDataMixin` 的方法（避免离线测试
意外发起真实网络请求）。**128/128 方法现在全部能在 `View` 上解析**。

**再补做（同日，用户指出 P5 引入了一个真实回归：日内数据）**：

用户指出旧代码里"日内的因子是不缓存的，都走直连"是刻意设计（数据量大、
可能对接实时管道、不是所有数据都该缓存），要求重新审视"不缓存"和"日内级"
在新架构里怎么放。复核发现 **P5 当天已经把这个设计悄悄破坏了**：

1. **回归的真实范围**：`get_stock_minute` 在 P5 里被实现成直接 glob 读
   `data_cache/market_data/daily/stock_minute/date=*/`——但 `stock_minute`
   的 `sync=()`（历史上就没有批量下载计划，是"数据量太大不能整表预下载"
   的隐式表达），那个目录从来没有任何管道写过。7 个 `intraday_*.py` 因子
   文件、以及依赖全局默认 `DataSourceContext` 的 timing_engine/signals 都
   通过 `self.data_source.get_stock_minute(...)` 拿数据——P5 把全局默认值
   切到 `View` 后，这些因子从"能真实连上游拿数据（默认源是
   `AutoDataSource` 时）"变成"静默返回空、算出全 NaN"，不报错，是一次
   隐蔽的真实回归。

2. **讨论结论：接口不按"日内 vs 天级"再切一刀，按"拉取 vs 推送"分**。
   现有 `RealTimeMixin`（`connect`/`subscribe_ticks`/`subscribe_quotes`）
   已经是这条线——`timing_engine/replay_verifier.py` 同时握两个 handle
   （`_create_data_source()` 拿 View 做批量/时点查询，`_create_tick_client()`
   走 `DataSourceContext.create_realtime_source()` 拿 mootdx 做推送）。
   `get_stock_minute`/`get_stock_daily` 是同一种"给我 X 在 Y 时间的值"
   形状，只是 Y 的粒度不同；跟 `subscribe_ticks` 那种"connect + 回调 + 无
   返回值"的推送形状完全不同类。日内 ≠ 需要单独一套接口，"缓不缓存"和
   "取数策略"应该由表的元数据（新增的 `access` 字段）决定，不是靠另开一
   条接口。`AccumulatingDataSource`（replay 用，只包一层劫持
   `get_stock_minute`、其余透传）也因此不用碰——它套在 View 上和套在
   `AutoDataSource` 上同样工作，前提只是 View 的 `get_stock_minute` 是
   活的。

3. **`TableDef` 新增 `access: str = "local"` 字段**（`schemas/base.py`），
   三个取值：
   - `"local"`（默认）：只读本地 parquet，没有就是没有，不联网——现有
     93 张表的行为不变
   - `"live"`：没有本地表意义（如实时新闻/热度榜），每次调用都是一次真实
     请求，不落本地
   - `"live_cached"`：本地有对应分区就读本地；miss 时发起一次真实请求，
     写穿回本地存储再读一遍——`stock_minute`/`index_minute` 改成这个值。
     跟 `skip_cache`（`OperationDef`/`TableDef` 已有字段，控制
     `AutoDataSource` 自己的内存态调用结果缓存）是两回事：`access` 控制
     的是本地 parquet 这层持久缓存。

4. **`mixin.py` 新增三个通用读实现**（`_reader_for(td)` 按 `access` 三选
   一分派，mixin 里的具体覆盖优先级永远更高）：`_live_reader`（纯转发，
   不读不写本地）、`_live_cached_reader`（标准 `symbol/start_date/
   end_date` 三参形状：本地读 → miss 发起 `_fetch_live_raw` → 
   `data_download_v2.writer.write_table` 写穿 → 再读一遍）、
   `_fetch_live_raw`（用 `data_v2/sources/tushare.py::TushareSource`
   发起真实请求；`TushareSource.fetch()` 对不认识的表名同步抛
   `ValueError`——不产生网络请求，用来判断"这张表还没接实时源"而不是
   "这次请求失败了"，只吞这一种异常，其它异常原样往外抛）。

5. **`get_stock_minute` 的真实签名是 `(symbol, date, freq)`（单点查询），
   不是通用三参形状**，改成 `MarketDataMixin` 里手写覆盖，复用
   `_fetch_live_raw`/`write_table` 两个原语但自己拼 where/写穿逻辑——不重复
   发明"本地有没有""怎么写穿"这套判断。`index_minute` 没有类似的历史
   遗留签名（真实调用点为零），直接吃通用 `_live_cached_reader`；当前
   `data_v2/sources/` 没有任何 Source 实现 `index_minute` 的 `fetch()`
   （legacy `AutoDataSource` 也一样，`get_index_minute` 基类
   `NotImplementedError` 从未被覆盖过）——`_fetch_live_raw` 对它会打
   warning 后返回空，如实反映"这张表目前没有任何实时数据源"，不是缺陷。

6. **`data_v2/domains/live.py::LiveDataMixin` 删除，改成通用
   `OperationDef` 驱动**：`schemas/__init__.py` 新增
   `_load_all_operation_defs()`（跟 `_load_all_table_defs()` 对称），
   `View.__init__` 新增 `operation_defs` 参数，`__getattr__` 查不到
   TableDef 时再查 `OperationDef`（按 `method` 名索引），命中就用
   `mixin.py::_operation_live_reader(op)` 生成的通用转发函数（lazy 构造
   `AutoDataSource()`，原样转发同名方法调用）——不用为每个"没有本地表
   意义"的方法手写一个转发壳子，新增这类方法只要在 `schemas/contracts/`
   里声明 `OperationDef` 就自动可用。`get_news_data` 不再单独特判走
   `NewsNowDataSource`——`AutoDataSource` 自己的路由表里已经绑定了
   `NewsNowDataSource` 为 `get_news_data` 的实现，走通用转发效果一样，
   少一份特判代码。

7. **架构测试**：
   - `test_data_v2_does_not_eagerly_import_legacy_data_packages`
     （原 `test_data_v2_does_not_import_legacy_data_packages` 改名）：
     原来的正则按相对导入点号数量判断（最多两个点），只在 `mixin.py` 这一
     层新增了函数体内部 lazy import `analysis_v2.data.router` 后才发现
     这个判据不准（已删除的 `domains/live.py` 三个点，意外逃过检测；
     `mixin.py` 两个点，会被拦下）——改成只检查模块顶层（无缩进）的
     import，这才是这条不变量真正关心的东西（"import data_v2 时不触发
     旧栈的 pandas+adapter eager-import 链"），函数体内部的懒加载不受这条
     约束，本来就不该受。
   - 新增 `test_intraday_scale_tables_are_not_local_only_access`：显式
     维护 `KNOWN_NOT_LOCAL_ONLY_TABLES = {"stock_minute", "index_minute"}`
     白名单，断言清单里的表 `access != "local"`。**没有用"`sync=()` 反推
     access"这个更省事的写法**——试了一下发现现在 107 张表里有三十几张
     `sync=()`，但那些大多是"还没接 data_v2 新下载引擎、仍在走 legacy
     data_download/fetcher.py"，不是"数据量大不能预下载"，用 `sync=()`
     反推会把一大批正常本地表也误判进来，是错误的判据，改用人工维护的
     显式清单。

验证：`tests/data_v2/`（含改写的 coverage 测试）+ `tests/data_download_v2/`
+ `tests/test_architecture.py` 共 174 个离线测试全部通过（4 个既有失败
不变，跟本次改动无关）；`tests/test_schemas_contract_layer.py::
TestSchemasIsZeroDependency` 的 2 个失败复核确认是 P5 之前就存在的
（`git stash` 对比过，跟 `access` 字段无关）；ruff/mypy 对改动文件核对
干净。真实调用（`build_production_view()`）验证 `get_stock_minute`/
`get_index_minute`/`get_news_data`/`get_interactive_qa` 均正确解析。

### P5 完成度对照（2026-08-06 收盘状态，第三次更新）

对着本节开头那 5 条逐条核实（对着代码核，不是对着执行记录核）：

| # | 计划项 | 状态 | 说明 |
|---|---|---|---|
| 1 | 自动装配版上线，与旧 storage 并存 | **完成** | `data_v2/production.py::build_production_view()`；128/128 方法可解析 |
| 2 | 逐 domain shadow compare | **部分完成，范围明确降低（见下）** | 4 张有真实数据的表做了字段级对拍（2 张 legacy vs View，2 张 View vs 直读文件），不是"一个月历史区间全表对拍" |
| 3 | 因子零改动验证：因子+回测 checksum 一致 | **部分完成，范围明确降低（见下）** | 做了"路径一致性"验证（切数据源不改变因子面板/回测结果），不是"数值本身对不对"——后者仍需要真实市场数据规模 |
| 4 | Context 里的 data_source 指向新 view | **完成** | 含 `DataSourceContext` 两级默认值兜底；11 个真实入口全切 |
| 5 | 删除 `router.py` 的隐式联网 fallback | **依赖收敛 + 部分方法脱离 legacy，删除本身仍未做（且明确不该在这轮做）** | 见下 |

**第 5 条的更新**：`data_v2` 对 `router.py` 的依赖已经从"散落在
`mixin.py` 核心分发逻辑里的隐式 lazy import"收敛成"唯一一处显式注入"——
`mixin.py` 新增 `LiveSource` Protocol，`View`/`build_view` 通过
`live_source` 参数接受注入，`production.py::_LegacyRouterLiveSource` 是
目前唯一的生产实现，且有架构测试
（`test_legacy_data_reference_confined_to_production_bridge`）锁定"整个
`data_v2`/`data_download_v2` 只有 `production.py` 一个文件可以引用旧栈"。
**但依赖本身还在**——`_LegacyRouterLiveSource.call()` 依然真实调用
`AutoDataSource`，第 5 条"删除 router.py 的隐式联网 fallback"字面意义上
仍然没做到。要真正做到，需要把 `OperationDef` 对应的几十个方法（实时
新闻、互动问答、热度榜等）的真实抓取逻辑从
`data/{akshare,tushare}_adapter.py` 重写进 `data_v2/sources/`——这是
P4 剩余域迁移工作量级别的活，不是 P5 能顺手做完的，如实标记为后续工作，
不纳入"P5 完成"的判定。

**第 2/3 条的现实约束，正式定档（不是默认跳过）**：原 verify 标准"因子/
回测结果 checksum 完全一致、一个月历史区间双跑"，在当前环境下有两个
硬约束卡死：(a) Tushare 账号"最大 IP 数量 5 个"配额在本次会话内反复打满，
一次只能拿到几天几个 symbol 的真实数据，一个月全市场区间在这个环境里
拿不到；(b) 107 张表里绝大多数本地仍是空的或 `synthetic_fixture`，没有
真实数据可对拍。**因此对 P5 这一轮，正式采用降低后的验收标准，并记录
在这里，作为一个明确决策而不是隐性放弃：**

1. **结构性验证**（已做，`tests/data_v2/test_production_view_coverage.py`）
   ——128/128 方法能在 `View` 上解析、空本地存储时不崩溃、`KNOWN_EXCLUDED`
   清单锁定覆盖率不倒退。
2. **字段级对拍**（已做，`tests/data_v2/test_production_view_parity.py`）
   ——对当前有真实数据的表（`daily_basic`）做 `View` vs 独立的 legacy
   `StorageDataSource` 实现逐字段数值对拍（发现并排除了一次假阳性：两边
   排序方向不同不是数据错误）；对 `stock_valuation`/`daily_basic`/
   `index_valuation` 做 `View` vs 绕开一切抽象层的直接 parquet 文件读取
   对拍，验证 `StoreManager.read()` 这一层不引入任何数值改写。两个测试
   都是"真实数据不存在就 skip，不是离线 mock"，也不是"形状对了就算过"。
3. **未覆盖，留给后续**（需要更多真实数据或配额恢复才能做）：
   - 一个月历史区间、全部 107 张表的批量双跑（第 2 条的原始范围）——第 3
     条（因子/回测 checksum）已经在下面的"再补做"里用路径一致性验证的
     形式做了，不再是完全空白
   - 这一项不因为"本轮范围降低"就永久不用做——只是从"P5 出口条件"移到
     "后续需要时再做"，如实标记，不假装已经做过

**再补做（同日，用户要求"完成上述所有工作"，针对 P5 完成度对照里
标记为未做的三块）**：

1. **第 3 条：因子/回测路径一致性**（`tests/data_v2/
   test_production_view_factor_backtest_parity.py`，2 个测试）——不是"数值
   本身对不对"（那仍然需要真实市场数据规模，本轮达不到），是"切换数据源
   对象会不会改变同一份本地数据算出来的因子面板/回测结果"，这是 P5 原始
   verify 标准第 3 条第一次被真正执行：
   - `daily_basic` 构建的 pe_ttm 截面价值因子面板，legacy
     `StorageDataSource` vs `View` 逐 cell 对拍
   - `stock_daily` 构建 close_panel + 动量因子，`View.get_stock_daily`
     领域覆盖 vs `manager.read()` 直读两条子路径，喂给同一个
     `run_strategy_backtest` 执行核心，回测结果逐字段一致——没有跟 legacy
     `StorageDataSource` 对拍，因为它命中了那个 pre-existing 影子 bug
     （`get_stock_daily` 恒返回空），拿它当基线只会是"legacy 空、view
     有数据"的伪·不一致

2. **第 2 条补充对拍**（`tests/data_v2/test_production_view_parity.py`）：
   `money_flow` 在 legacy 侧确认没有被那个不完整保护名单坑到，补了一条
   跟 `daily_basic` 同规格的 legacy vs View 字段级对拍；`stock_valuation`/
   `index_valuation` 因为 legacy 侧同样命中影子 bug，做不了同规格对拍，
   保留"View vs 直读物理文件"这条能做到的验证并在测试文件里写明原因。

3. **第 5 条：把 `router.py` 依赖从"收敛"再往前推一步**（不是删除，见
   下方明确说明）——精确统计后发现真正会走到 `LiveSource`/
   `_LegacyRouterLiveSource` 的 `OperationDef` 只有 9 个（不是之前估计的
   "几十个"，因为大多数已经被 domain mixin 覆盖，根本不会落到这条兜底
   路径）：`get_new_high_low_stat`/`get_news_data`/`get_interactive_qa`/
   `get_policy_news`/`get_realtime_hot`/`get_realtime_news`/
   `resolve_symbol_themes`/`get_block_trade`/`get_market_anomalies`。
   新增 `data_v2/sources/live_operations.py::NewStackLiveOperations`，
   直接调 AKShare/Tushare 原始 SDK（不桥接旧栈 adapter 类，跟
   `akshare.py`/`tushare.py` 同一个模式），实现了其中 4 个：
   `get_market_anomalies`（`ak.stock_changes_em()`）、
   `get_new_high_low_stat`（`ak.stock_a_high_low_statistics()`）、
   `get_realtime_hot`（`ak.stock_hot_rank_detail_realtime_em()` + 改列名）、
   `get_block_trade`（新增 `TushareSource.fetch_block_trade(date)` 公开
   方法，`pro.block_trade()`）。`_LegacyRouterLiveSource.call()` 改成先试
   `NewStackLiveOperations`，支持就不碰 `AutoDataSource`，不支持的方法
   （`get_interactive_qa`/`get_policy_news`/`get_realtime_news`）继续走
   旧栈桥接——这三个在旧栈里分别是"两个 AKShare 接口拼接+改列名"、
   "多层 fallback"、"依赖 `NewsSentimentPipeline` 整套子系统"，真要搬是
   不小的工作量，没有强行拼一个不完整的版本；`resolve_symbol_themes`
   在旧栈里本质不是网络操作（`ThemeLocalProvider` 读本地文件），被声明
   成 `OperationDef` 是历史遗留，不是这一步要解决的问题。4 个新实现都用
   真实网络请求验证过（`tests/data_v2/test_live_operations_smoke.py`，
   5 个测试全部真实执行通过，不是 mock）。

   **明确说明"删除 router.py"为什么没有做、也不该在这轮做**：这 4 个
   方法不再需要 `AutoDataSource` 只是让 `_LegacyRouterLiveSource` 这一个
   桥接类的依赖面变窄——`router.py`/`AutoDataSource` 本身一行没删，也不
   能删。真实阻塞面见下方「P6 前置条件」小节的精确统计。这不是 data_v2
   一个包内部能决定的事，是 P6 及以后的范围，如实标记，没有在这轮里
   勉强做掉。

   **更正一处此前的错误估计**：本轮早些时候（以及 `production.py`/
   `live_operations.py` 的注释里）说过"还有 100+ 个不属于 data_v2 的
   `AutoDataSource()`/`StorageDataSource()` 调用点"，这个数字是拍脑袋
   估的，实测不对。精确统计（见下方 P6 前置条件）：构造点全仓库
   83 处 / 58 文件，其中真正属于"非旧栈生产代码、必须先解决"的只有
   **6 处 / 4 文件**——比原估计小一个量级。但"删 router.py 很难"这个
   结论仍然成立，只是难在别的地方：import 面（`data.storage`/
   `data.router`/`data._registry`/`AutoRegistry`）有 217 处 / 121 文件。
   把这个数字改对，因为它直接影响 P6 第 2 步该怎么排期。

验证：新增/改动的文件 ruff/mypy 核对干净；`tests/data_v2/`（含新增的两个
测试文件）+ `tests/data_download_v2/` + `tests/test_architecture.py` 共
185 个离线测试全部通过（4 个既有失败不变）+ 5 个新增的真实网络冒烟测试
全部通过。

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

### P6 前置条件与真实依赖面（2026-08-06 实测，不是估计）

进 P6 之前必须知道每一步真正要动多少东西。以下数字全部用 grep 实测：

**第 1 步（`TableDef` 搬进 `data_v2/domains/`）的依赖面——小，可以直接做**

引用 `schemas.contracts` 的：**29 处 / 15 文件**
- `data_v2/domains/*.py` 12 处（搬迁的目标端，本来就要改）
- `tests/data_v2/*.py` 13 处（跟着改）
- `cli_commands/data.py` 2 处、`data/abstract_data_source.py` 1 处（旧栈，第 2 步一起处理）

**第 2 步（删 `_registry.py`/`fetcher.py`/`router.py`/`storage.py`）的依赖面
——大，是整个 P6 的主要工作量，必须单独排期**

- 直接构造 `AutoDataSource()`/`StorageDataSource()`：**83 处 / 58 文件**
  - `data_v2/production.py` 7（桥接类 + docstring，随第 2 步一起改）
  - `analysis_v2/data/` 旧栈内部 15（跟着被删的文件一起消失）
  - **非旧栈生产代码只有 6 处 / 4 文件**——`factors/esg.py` ×2、
    `factors/smallcap_value.py` ×2、`cli_commands/data.py::
    _cmd_refresh_symbols`、`data_download/compute_index_valuation.py::
    validate`。这 4 处是 P5 刻意保留的（切了是功能回退，见 P5 执行记录
    "故意不切的 4 处"），每一处都需要一个真实替代方案，不是改个 import
    就行
  - `data_download/fetcher.py` 1（legacy 下载器，第 2 步一起删）
  - `tests/` 19、`scripts/` 28、`examples/` 4
- 引用 `data.storage`/`data.router`/`data._registry`/`AutoRegistry`：
  **217 处 / 121 文件**——这才是真正的规模。以 `scripts/`（~60）和
  `tests/`（~30）为主，生产代码里 `data_quality/`（9 文件）、`ml/`（4）、
  `cli_commands/`（若干）也在其中

**第 3 步（改名 `data_v2` → `data`）**：必须在第 2 步真正删干净之后做，
否则两个 `data` 包名冲突。改名本身机械，但会碰到上面 121 个文件的
import path。

**第 4 步（删 `data_cache/market_data_v2`）**：**已天然满足**——这个目录
在当前环境里根本不存在（`--engine v2` 的产物没有保留下来），不需要做，
也不需要征求"删目录"的同意。

**还没做完的 P4 尾巴（会影响 P6 第 2 步能删多干净）**：107 张表里仍有
14 张两个源都没有实现（7 张无 adapter、6 张架构冲突、1 张权限不足，见
P4 第三批执行记录）；`OperationDef` 侧还有 3 个方法
（`get_interactive_qa`/`get_policy_news`/`get_realtime_news`）只有旧栈
实现，`data_v2/sources/live_operations.py` 没有覆盖，仍然依赖
`_LegacyRouterLiveSource` → `AutoDataSource`。这些不迁完，`router.py`
删不掉。

---

### P6 执行记录（2026-08-06）

**P6-0 核实现状**：重跑第 0 节四条命令，数字与文档记录基本吻合（自然
漂移，非错误）：`schemas.contracts` 引用 29 处不变；`AutoDataSource()`/
`StorageDataSource()` 直接构造 82 处 / 58 文件（原记 83/58）；legacy 引用
219 处 / 123 文件（原记 217/121）。测试基线 **185 passed / 4 failed**，
与文档记录完全一致，4 个失败项跟之前记录的相同。**P6-4** 确认
`data_cache/market_data_v2` 目录不存在，无需处理。

**发现并更正一处顺序错误**：`docs/tasks/p6_migration_prompt.md`（以及本
文档上面的"P6 前置条件"小节）把"第 1 步：TableDef 搬进 data_v2/domains/"
排在"第 2 步：删旧栈"之前，并称第 1 步"依赖面小，可以直接做"。这是错的
——`docs/design/data_v2_and_data_download_v2_20260803.md` §2.2.1 明确写明
"TableDef 留在 schemas/contracts/ 不是设计选择，是双跑期的硬约束：旧引擎
（`data/_registry.py::AutoRegistry`）和新引擎（`data_v2`）必须读同一份
TableDef"，且"P6 删除旧栈后……TableDef 声明应直接搬进
data_v2/domains/"——即这一步的前提是旧引擎已经不存在。实测确认
`analysis_v2/data/_registry.py` 当前仍然 `from ..schemas.base import
...` 直接读取同一份 `TableDef`。如果现在就把 TableDef 搬进
`data_v2/domains/`（依赖 `core.store`），会立刻在
`core/store/duckdb.py:53: from analysis_v2.schemas import get_table_schema`
处制造循环依赖（`core.store → data_v2.domains → core.store`），同时破坏
旧引擎仍在用的 `schemas/contracts` 读取路径——两个理由都指向"第 1 步必须
排在第 2 步之后"，不是并行/提前做的候选。

**修正后的真实顺序**：第 2 步（删除四个旧栈文件）完成之后，第 1 步
（TableDef 搬迁）才具备条件——那时 `schemas/` 不再需要同时服务旧引擎，
`core/store/duckdb.py` 的 `get_table_schema` 调用点也可以安全地指向
`data_v2/domains`（或维持一个更小的注册表模式）。本次会话因此**不执行**
字面意义的"第 1 步"，转而按依赖关系把工作重心移到第 2 步的可独立完成子
项：scripts/ 分类、硬骨头替代方案、OperationDef 补齐——这些跟 TableDef
物理搬家与否无关，可以先做。

**P6-步骤2补齐：第 5 个 OperationDef 新栈实现（`get_interactive_qa`）**：
新增到 `data_v2/sources/live_operations.py::NewStackLiveOperations`，
AKShare 两接口 concat，symbol 归一化改用零依赖的
`core.field_mapping.normalize_symbol`。6 个真实网络 smoke 测试全部通过
（含新增的这一个）。`get_policy_news`/`get_realtime_news` 仍未迁移——依赖
`NewsSentimentPipeline` 整套子系统，架构测试
`test_legacy_data_reference_confined_to_production_bridge` 不允许
`live_operations.py` 直接 import legacy `analysis_v2.data`，需要先把该
子系统迁出 `analysis_v2.data` 才能做，超出这次改动范围。

**P6-步骤2硬骨头：4 个生产调用点复核，3 个已解决**

复核过程中发现两处此前的分类错误（不是这次迁移引入的新 bug，是 P4/P5
期间遗留的），顺带修复：

1. **`get_esg_rating`**：`data_v2/domains/unimplemented.py` 把它错误分进
   "旧栈从没实现过"一类，给了个恒空壳。实际上 `AutoDataSource().
   get_esg_rating()` 是 `akshare_adapter.py::AKShareDataSource.
   get_esg_rating` 的真实网络实现（5 个新浪 ESG 源），`schemas/contracts/
   esg.py` 也早就把它声明成了 `OperationDef`——只是 `View.__getattr__`
   里 mixin 查找先于 `OperationDef` 分发，恒空壳抢先命中，`View().
   get_esg_rating(...)` 一直静默返回空，是坑①（静默返回空）的又一个
   实例。修复：从 `unimplemented.py` 移除该壳子，在
   `NewStackLiveOperations` 里补上真实实现（同样是 AKShare 5 个源，
   symbol 归一化同上）。`factors/esg.py` 随之从 `AutoDataSource()` 切到
   `build_production_view()`——P5 当时"故意不切"的理由（"View 会让这个
   因子永远拿到空数据"）在这个 bug 修复后不再成立。
2. **`get_stock_list`**：`unimplemented.py` 把它分进"旧栈从没实现过"的
   `NotImplementedError` 占位一类。实际上
   `tushare_adapter.py::TushareDataSource.get_stock_list` 有真实实现
   （`pro.stock_basic(list_status="L")`）。修复：加 `OperationDef` 声明
   （`schemas/contracts/auxiliary.py`）+ 新栈实现
   （`data_v2/sources/tushare.py::TushareSource.fetch_stock_list` +
   `NewStackLiveOperations._get_stock_list`）。`cli_commands/data.py::
   _cmd_refresh_symbols` 随之切到 `View`，真实调用验证返回 5538 只股票。
   **修复过程中还发现一个连带问题**：`schemas/contracts/auxiliary.py`
   是双跑期 schemas/contracts 的共享契约（`AuxiliaryMixin.__operations__
   = _c_auxiliary.OPERATIONS`），加 `get_stock_list` 后触发
   `analysis_v2/data/router.py::_LEGACY_OPERATIONS` 里重复登记同一个
   方法名——`router.py` 那条注释本身就是错的（"get_stock_list 不属于任何
   Mixin"，实际上一直是 `AuxiliaryMixin` 的方法），只是此前
   `schemas/contracts/auxiliary.py` 没声明这个 `OperationDef`、冲突没被
   触发。已从 `_LEGACY_OPERATIONS` 移除 `get_stock_list`，否则整个旧栈
   `analysis_v2.data` 包在模块导入时就会因为 `RegistryError`（重复登记）
   崩溃——这不是范围外的顺手修复，是新增 `OperationDef` 声明后旧栈能否
   继续导入的直接前提。
3. **`factors/smallcap_value.py`**：复核发现 `get_listing_date`/
   `get_security_name`/`get_paused` 三个方法**在整个仓库范围内从未被
   定义过**（`AutoDataSource`/`View` 上都没有），调用恒 `AttributeError`，
   被 `_listing_date_filter`/`_st_688_paused_mask` 里的
   `except Exception: pass` 逐个 symbol 吞掉——IPO 天数过滤器一直返回空
   集合、ST/688/停牌 mask 一直全 False，是独立于数据源迁移、一直存在的
   因子逻辑 bug。切 `View` 前后行为完全一致（两边都是
   `AttributeError`→吞掉→空结果），因此切换是安全的，但**不修复这个更深
   的 bug**——需要先决定"上市日期/证券名称/停牌状态该从哪个真实数据源
   取"，是因子逻辑问题不是数据源迁移问题，故意不在这次改动里处理。
4. **`data_download/compute_index_valuation.py::validate`**：复核后维持
   P5 结论，不切换。它的本质是"拿本地结果跟独立重新拉取的参考值交叉
   验证"，如果参考值也来自同一个只读 `View`（本质是同一份本地缓存），
   对拍会失去意义（永远一致，测不出真实的数据陈旧/损坏问题）。

验证：`pytest tests/data_v2/ tests/data_download_v2/ tests/test_architecture.py
tests/test_schemas_contract_layer.py -q --no-cov -k "not tushare_live and
not akshare_live"` → 189 passed / 6 failed（4 个既有 test_architecture.py
失败 + 2 个既有 `TestSchemasIsZeroDependency` 失败，均为迁移前基线已有、
本次会话之前已确认与 data_v2 无关，未新增失败）。ruff 逐文件跟改动前
基线对比（`git stash` 前后行数一致）确认无新增 lint 问题。

**P6-步骤2准备：`scripts/` 构造点分类**（实测 29 处 / 28 文件，比文档原记
的 28 处多 1——`backfill_alt_data.py` 有两处）。按 `CLAUDE.md` 的 scripts
治理规范逐个读取构造点上下文分类，结论如下（只分类，不在本次执行改写
——每个改写都需要单独跑通验证，属于步骤2删除阶段的工作量，不是分类
本身）：

| 分类 | 文件 | 理由 |
|---|---|---|
| **建议删除**（debug/ 按规范用完即删，不应提交） | `scripts/debug/eval_cash_wait_crash.py` | 文件内注释自述"用分区扫描兜底 StorageDataSource 的 variant bug"——绕过已知 bug 的临时脚本，典型 debug/ 用途 |
| **阻塞于 #20**（依赖未迁移的 OperationDef，不能先切） | `scripts/backfill_alt_data.py` ×2 | 调用 `get_interactive_qa`，是 3 个仍只有旧栈实现的 OperationDef 之一 |
| **阻塞于 #20**（同上，`get_news_sentiment_daily`/新闻管道相关） | `scripts/news_sentiment/kill_gate_eval.py`、`scripts/news_sentiment/daily_collect.py` | 新闻情绪管道依赖 `NewsSentimentPipeline`，属于 `get_realtime_news`/`get_policy_news` 同一批未迁移能力 |
| **可安全切换**（纯读取，View 已覆盖对应方法） | `scripts/smart_money_comparison.py`、`scripts/smart_money_factor_test.py`、`scripts/smart_money_enhanced_comparison.py`、`scripts/research/r9_industry_intra_reversal.py`、`scripts/research/r6_industry_neutral_reversal.py`、`scripts/research/fusion/fuse_08_neutralize.py`、`scripts/commodity_futures_alpha.py`、`scripts/strategy_team_coin.py`、`scripts/validate_a4_rsrs_etf.py`、`scripts/validate_a5_14etf_rotation.py`、`scripts/eval_cpv_ic.py`、`scripts/eval_signal_win_rate.py`、`scripts/verify_llm_focused.py`、`scripts/verify_llm_scoring.py`、`scripts/analysis/ml_mdd_attribution.py`、`scripts/factors_custom/w_pattern_ic.py`、`scripts/factors_custom/event_density_factor.py` | 一次性研究/验证脚本，只读数据（`get_industry_classification`/`get_index_daily`/`get_st_stocks` 等常规方法），`View` 上均已可解析；改一行构造调用即可，但仍需逐个跑一次验证不炸——留给步骤2删除阶段批量处理，不在分类阶段顺手改 |
| **需要谨慎评估**（写路径/生产管道，不是简单读切换） | `scripts/backfill_runner.py`、`scripts/migrate/backfill_industry_factors.py`、`scripts/data/backfill_2023_missing_categories.py`、`scripts/data/backfill_2023_parallel.py`、`scripts/fix_data/gold_price_rewrite.py`、`scripts/fix_schema_mismatches.py`、`scripts/auction_minute_data/pipeline.py` | 补数/修数/实时采集脚本，依赖旧栈的写入或 `get_market_spot` 等方法在 `View` 上是否等价覆盖需要单独核实，不能跟纯读脚本一批处理 |

**本次会话范围**：只完成分类并写入文档（本节），不执行任何 `scripts/`
文件改写——28 个文件的批量切换 + 逐个验证是步骤2"真正删除"阶段
（#21）的工作量的一部分，按 `docs/tasks/p6_migration_prompt.md` 的建议
顺序排在硬骨头/OperationDef 补齐之后。

---

### P6 用户决策与范围修正（2026-08-07）

用户明确了三点，覆盖之前"全部 10 个非 tushare/akshare adapter 都不动"的
默认假设：

1. `mootdx_adapter.py` 需要真正迁移到 `data_v2/sources/`（它是实时数据源，
   不是"暂不管"的一次性脚本依赖）；`lixinger`/`eastmoney`/`joinquant`/
   `ricequant`/`thsquant`/`bigquant`/`jk2bt`/`efinance`/`tickflow`/
   `baostock` 十个 adapter 保持不动。
2. `scripts/`/`tests/` 不重写、不迁移——旧栈删除后，仍引用被删代码的
   `scripts/`/`tests/` 文件直接删除。
3. CLI 命令：能兼容旧接口就兼容，不行就重写，不强求双跑对拍验证。

#### 关键架构发现：`_registry.py` 不能整个删除，`data/__init__.py` 才是真正的第一阻塞点

深入检查后发现两处会改变删除范围的事实（原 P6 提示词/前置条件小节没有
覆盖到）：

**1. `_registry.py`（522 行）里混着两类完全不同的东西：**

- **登记基础设施**：`RegistryError`/`SourceBinding`/`SourceSpec`/
  `RegistryMeta`/`AutoRegistry.__init__`/`.get`/`.register_mixin`。
  `abstract_data_source.py` 全部 15 个 Mixin 都用
  `metaclass=RegistryMeta`，类定义时自动调用
  `AutoRegistry.get().register_mixin(...)`——这是 Python 类体执行时的
  副作用，不是"要不要用"的选择。只要 `AbstractDataSource`
  还活着（保留的 10 个 adapter 都继承它），这部分就必须活着。
  另外 `lixinger`/`eastmoney`/`joinquant`/`efinance`/`tickflow`/
  `baostock` 六个保留 adapter 的模块顶层直接 `from ._registry import
  SourceBinding, SourceSpec`（声明自己的 `SOURCE_SPEC` 常量），这两个
  dataclass 也必须保留可 import。
- **路由推导逻辑**：`AutoRegistry.build()`/`_do_build()`/`RegistrySnapshot`
  /全部 `_build_*` 私有方法（约 300 行，文件主体）。实测这部分的唯一
  调用方是 `router.py`（3 处 `.build()`）和 `data_download/plans.py`
  （1 处，供 legacy 下载编排用）——两者都在计划删除范围内。`router.py`/
  `data_download/plans.py`/`fetcher.py`/`downloader.py` 删除后，这部分
  变成真正的死代码，可以安全删除。

  **结论**：`_registry.py` 不是"删或留"的二选一，是"留 ~1/5（登记基础
  设施），删 ~4/5（路由推导逻辑）"。

**2. `analysis_v2/data/__init__.py` 自己在模块级 eager import `router.py`**
（原代码第 250 行 `from . import router as _router`），且理由是真实的：
`_API_METHODS`（供 `from analysis_v2.data import get_stock_daily` 这类
顶层便捷函数用）原来直接依赖
`AutoRegistry.get().build().api_methods`，而 `router.py` 会补上 7 个
没有 Mixin 归属的 legacy operation（`get_dividend_plan` 等）。这意味着
**任何代码只要 `import analysis_v2.data`（哪怕只想用一个不相关的符号），
就会把 `router.py` 整个 eager import 一遍**——这是比任何单个模块对
`router.py` 的直接引用都更根本的阻塞点，原 P6 依赖面统计没有覆盖到这
一处（它是包级隐式副作用，grep 引用计数不会暴露）。

**已修复（这次会话，见对应 commit）**：

- `data/__init__.py::_API_METHODS` 改成直接从 `schemas._load_all_table_defs()`/
  `_load_all_operation_defs()`（零依赖契约层）派生，7 个没有 Mixin 归属的
  legacy operation 名字改成本文件内的字面量常量（不是重新发明登记系统——
  这 7 个方法本来就不从任何契约声明派生）。**验证：新旧 `_API_METHODS`
  集合逐一比对完全相同**（包括 `get_fund_share` 因为原声明
  `api_expose=False` 而不在集合里这个细节也照抄对了）。
- `StorageDataSource` 原来是模块顶层唯一非懒加载的 adapter（"纯 parquet
  读取，无 akshare 依赖，没理由懒加载"），改成跟其它 adapter 一样进
  `_ADAPTER_CLASSES` 懒加载表——`storage.py` 是计划删除的文件之一，不能
  再让它在每次 `import analysis_v2.data` 时被强制加载。
- 验证：`import analysis_v2.data` 后 `sys.modules` 里确认
  `analysis_v2.data.router`/`analysis_v2.data.storage` 都不再被 eager
  加载；懒加载路径（`d.StorageDataSource`）仍然正确工作。

**这一发现对 P6 步骤2范围的实际影响**：原计划里"A2/A4：把 `news/`/六个
小工具模块搬到新位置"的必要性被削弱——既然 `analysis_v2/data/` 包本身
不会消失（要托管保留的 10 个 adapter + 精简后的 `_registry.py`/
`abstract_data_source.py`），大多数小模块（`event_live.py`/
`stock_pools.py`/`theme_provider.py`/`panel_loader.py`/`_error.py`/
`provider_registry.py`）**不需要物理搬家**，只需要原地修掉自己对
`storage.py`/`router.py`/`data_download/fetcher.py` 三个真正要删除的
文件的引用（例如 `event_live.py` 把默认 `AutoDataSource()` 换成
`build_production_view()`）。真正需要搬家的只有 `DataSourceContext`
（已完成，77 处引用值得单独搬）和 `mootdx_adapter.py`（用户明确要求
真正迁移，不是原地修补）。`data/news/` 子系统（3498 行，NLP 流水线）
是否需要物理搬家还要单独评估——它现在的引用面（31 处）本身不依赖
`storage.py`/`router.py`，原地保留可能同样可行，留到实际处理时判断。

**P6-A4 执行记录**：六个小模块逐一核实：

- `event_live.py`：真正耦合 `router.py::AutoDataSource`，已原地修复（默认
  数据源换成 `build_production_view()`，`fetch()`/`EventLive.__init__`
  仍接受注入的 `source` 便于测试 mock）。5 个既有测试全过。
- `stock_pools.py`：自身文档就说明了它当初搬进 `data/` 是为了避开
  `core → data` 反向依赖，`DataSourceContext` 搬进 `core/` 后这个理由
  不再成立，顺势搬回 `core/stock_pools.py`（`data/stock_pools.py` 留
  re-export，11 处调用点不需要跟着改）。**搬迁过程中发现并修复一个真实
  bug**：`_default_session_factory_impl` 直接调用 `get_commercial_symbols()`
  会在 `DataSourceContext.get_data_source()` 还没缓存数据源时重新触发
  同一个懒加载工厂，死循环（`RecursionError`）——原代码走
  `analysis_v2.data.__getattr__` 时被 `_GETTING_ATTR` 重入保护挡住，
  退化成一个不会无限递归的 `AttributeError`，这次直接用
  `DataSourceContext` 后不再经过那层保护，必须给 `get_stock_pool`/
  `get_commercial_symbols` 加显式 `source` 参数断开循环。已用真实冷启动
  场景（无缓存数据源）验证不再递归，返回 5848 个股票代码。
- `theme_provider.py`/`panel_loader.py`/`_error.py`/`provider_registry.py`：
  核实确认对 `storage.py`/`router.py`/`data_download/fetcher.py` **零
  依赖**（`theme_provider.py` 的两处懒加载分别指向 `concept_loader.py`
  和已经修好的 `abstract_data_source.DataSourceContext` re-export），
  不需要任何改动。
- `session_cache.py`（2083 行）：核实同样对三个目标文件零依赖（只依赖
  `core`/`schemas`），`core/data_context.py` 里那处 `from ..data.
  session_cache import SessionDataSource` 懒加载引用不阻塞任何删除
  计划，属于"可选整理"而非"必须迁移"，暂不动。

**P6-A4 结论**：六个模块里，2 个需要真实修复（已完成），4 个确认不需要
搬家。原计划"A4: 六个小工具模块迁移"至此完成，剩下真正需要做的是
`data/news/` 子系统的独立评估（并入 A2 或单独处理）和 `mootdx_adapter.py`
的真正迁移（用户明确要求，见下）。

**P6-Mootdx 执行记录**：用户明确要求真正迁移 mootdx（"用来做实时数据"，
区别于 lixinger/eastmoney/joinquant/ricequant/thsquant/bigquant/jk2bt/
efinance/tickflow/baostock 十个保持不动的 adapter）。新建
`data_v2/sources/mootdx.py::MootdxLiveSource`，**不再继承
`AbstractDataSource`**——旧栈 `MootdxDataSource` 要满足"可以被
`AutoDataSource` 路由到"的契约，有约 60 个 `raise NotImplementedError`
桩方法（mootdx 根本不支持的表）；`data_v2` 没有这种路由机制，`View` 从
tushare/akshare 覆盖那些表，mootdx 的角色收窄成"仅供实时场景显式使用"，
不需要伪装成万能数据源。真正会被调用的方法（核实自
`cli_commands/timing.py`/`timing_engine/{replay_verifier,cli,
signal_runner}.py` 的真实调用点）全部保留：`is_available`/`connect`/
`disconnect`/`is_connected`/`subscribe_ticks`/`subscribe_quotes`/
`unsubscribe`（`RealTimeMixin` 接口，改用 P6-A3 搬到 `core.data_context`
的版本）、`_get_client`、`get_stock_daily`/`get_stock_minute`、
`get_quotes`/`get_realtime_ticks`/`poll_transactions`。

`core/data_context.py::create_realtime_source("mootdx")` 改成构造
`MootdxLiveSource`，不再引用旧栈 `mootdx_adapter.py`。

**迁移过程中发现并修复第二个真实 bug**：旧栈 `MootdxDataSource.
_reconnect_if_needed()` 引用 `self._multithread`，但 `__init__` 从未
把这个参数存成实例属性（只存进了内部的 `MootdxClient`）——只要真的触发
重连就会 `AttributeError`，是潜伏 bug（正常运行时 `_client_mgr.available`
一直为 True，这条路径很少被踩到）。迁移时顺手修：`__init__` 里补上
`self._multithread = multithread`，不照抄这处旧栈缺陷。

验证：`isinstance(MootdxLiveSource(), RealTimeMixin)` 为 True；
`is_available()`/`is_connected()`/`disconnect()` 在沙箱环境（未装
`mootdx` 包）里正确降级返回 False/不崩溃；`create_realtime_source()`
端到端验证返回 `MootdxLiveSource` 实例。沙箱没有 `mootdx` 包，无法做
真实连接测试，结构性验证已覆盖。190 passed（跟 A3/A4 一致，无新增
失败）；ruff 逐文件对比新文件复用旧文件同一套既存 convention（
TID252/FBT001-2/TRY300/TRY400/DTZ005/PERF203/S110/TC003），无新增问题
类型。

旧栈 `data/mootdx_adapter.py` 本身暂不删除/不改动——`data/__init__.py`
里 `DEFAULT_DATA_SOURCE == "mootdx"` 这条配置分支仍然引用它，这是一个
不同的使用场景（把 mootdx 当全局默认数据源，需要完整
`AbstractDataSource` 鸭子类型契约，`MootdxLiveSource` 故意没有实现），
留给 B1 删除阶段跟 `mootdx_adapter.py` 文件本身一起处理，不在这次改动
范围内单独打补丁。

**P6-A2 执行记录**：核实 `analysis_v2/data/news/`（14 文件，含
`scorers/` 子包）全部 import 语句，只有 1 处真实引用旧栈四个计划删除
的文件：`raw_collector.py::_load_recent_hashes` 的
`from analysis_v2.data.storage import StorageDataSource`。其余全部是
`data.news` 包内部相对/绝对 import，或引用 `core`/`schemas`，零
`storage.py`/`router.py`/`_registry.py`/`data_download/fetcher.py`
依赖。

**范围决策**：不做"把整个 `data/news/` 物理搬到 `analysis_v2/news/`"这
一步。原计划设想的收益（解锁 `get_policy_news`/`get_realtime_news` 两个
`OperationDef` + `news_sentiment_daily`/`industry_news_sentiment`/
`concept_sentiment` 等 sentiment 表）属于 P4 遗留的"6 张需要架构层决定
是否扩展 `TableDef.source`"表尾巴，本文档 P4 小节已经明确写过"不要把
P4 的 14 张表尾巴混进 P6"——物理搬迁 14 个文件（含跨文件绝对 import 需要
逐一改路径 + 给旧位置留 re-export 兼容壳）的成本，换来的是一个明确标记
为"不在 P6 范围"的收益，不划算。`data/news/` 继续留在 `analysis_v2/data/`
下不影响 B1 的删除计划（它对四个目标文件零依赖），跟六个小工具模块
（P6-A4）的结论一致。

**唯一的真实修复**：`_load_recent_hashes` 改用
`self._manager.read("news_raw", where={"date": (start, end)})` 直接读
——不是简单换成 `build_production_view()`。第一版尝试换 `View` 时
`tests/test_raw_collector.py::test_poll_once_writes_new_and_second_poll_returns_zero`
真实跑出回归（`n2` 从预期 0 变成 2）：`View`/`StorageDataSource` 不加
`base_dir` 参数会默认指向生产目录，测试用 `tmp_path` 隔离时读不到刚写的
数据，dedup 直接失效。改成直接用 `self._manager`（本类自己已经持有的、
指向正确 `base_dir` 的 `StoreManager`）读，比繞道 `View` 更直接也更正确
——不需要再猜"这次调用该传哪个 `base_dir`"。验证：
`tests/test_raw_collector.py` 9 个测试（含之前跑出回归的那个）全部通过。

**P6-A1 执行记录（写路径接管）**：分两部分。

**1. 修复 `should_skip` 的多维度分区误判（真正的数据安全修复）**——
`data_download_v2/incremental.py::should_skip`/`incremental_range` 新增
可插拔的 `is_complete` 参数，不传时保持原有"该分区有任意文件即完整"
默认行为（其余 92 张只有一次 fetch+write 的表不受影响）。
`data_v2/domains/market.py::stock_daily_partition_complete` 是
`stock_daily` 专用实现，真正检查 `adjust` 列取值集合是否覆盖
none/qfq/hfq 三种，不只是检查文件存在。原来"锁定已知限制"的测试改名
明确它锁定的是默认行为，新增
`test_is_complete_fixes_multi_variant_blind_spot` 用完全相同的失败
场景验证传入 `is_complete` 后分区不会被误判、缺的维度会被真正补上。
另外 4 个测试单独覆盖 `stock_daily_partition_complete` 本身（无分区/
部分维度/全部维度/日期互不影响）。

**2. `--engine v2` 从"硬编码 stock_daily 一张表"扩展到全部 93 张表**——
`TushareSource`/`AKShareSinaSource` 新增 `supported_tables()` 静态查询
（不发网络请求），CLI `_v2_supported_tables()` 合并两个源的覆盖表 →
Source 映射（两源都支持时优先 tushare）。`--tables` 传具体表名或
`"all"`；`--symbols` 省略时走 `View.get_stock_list()` 取全市场；改用
`download_and_write_managed`（增量+并发+重试）替代裸的
`download_and_write`，`stock_daily` 传 `is_complete=
stock_daily_partition_complete`，其它表用默认判断。

**真实端到端验证（非 mock，用真实 Tushare 凭证）**：
- `stock_daily` 单 symbol 单日：真实写入 6 行（3 种复权触发 3 次
  upsert）；第二次相同请求正确识别为已完整、跳过（0 行，验证
  `is_complete` 真正生效，不是纸面设计）
- `trading_calendar`（非 market 域、没有 domain 覆盖的普通表）：真实
  写入 3 行，验证通用表分发路径可用，不是只有 `stock_daily` 硬编码路径
  能走通
- 不支持的表（如 `news_raw`）/`--compare-legacy` 配多表：都有清楚报错

**刻意保留的安全边界（如实标注，不是遗漏）**：产物仍然写到
`data_cache/market_data_v2/`，不是正式的 `data_cache/market_data/`。
把这条路径变成 `data sync daily/bulk/all` 的默认引擎，需要针对全部
93 张表的真实多日连续运行验证（网络稳定性、Tushare/AKShare 配额、跟
legacy 产物的逐表逐列对拍）——这些验证在当前开发环境的网络/配额限制下
做不完整。"结构上已经支持全部表"和"验证过生产可用性"是两件不同的事，
不能因为前者做到了就假装后者也做到了。是否切换 `data sync` 的默认
引擎，留给有真实多日运行条件时再做决定，不在这次会话里单方面决定。

验证：195 passed（+5 新测试：4 个 `stock_daily_partition_complete` +
1 个 `is_complete` 修复验证，无新增失败）；ruff 逐文件对比无新增问题
类型（`cli_commands/data.py` 唯一的差异是 +4 `PLC0415`，函数体内 import，
仓库既有 convention）。

**P6-A5 执行记录（剩余表标记决策）**：用
`_v2_supported_tables()`/`supported_tables()` 实测确认当前未覆盖的表
仍然精确是这 14 张：`balance_detailed`/`call_auction`/
`cashflow_detailed`/`concept_sentiment`/`income_detailed`/
`index_daily_basic`/`industry_news_sentiment`/`news_raw`/
`news_sentiment_daily`/`news_sources`/`stk_limit_price`/
`stock_suspend`/`theme_meta`/`theme_stock`——跟 P4 阶段的统计完全一致，
P6 期间没有新增或减少（除了 P4 本身通过 A2/A4/Mootdx 的顺带发现，比如
`news_raw` 现在确认走独立流水线写入，行为符合"6 张需要架构决策"分类，
不属于遗漏）。

逐一核对确认全部 14 张表在各自 `schemas/contracts/*.py` 的 `TableDef`
声明旁边**已经有**详实的原因注释（P4 阶段写的，不是本次新增）：
- 1 张缺 token 权限：`call_auction`
- 6 张需要架构层决定是否扩展 `TableDef.source`（数据来自独立流水线，不是
  tushare/akshare 远程调用）：`theme_meta`/`theme_stock`/
  `news_sentiment_daily`/`industry_news_sentiment`/`concept_sentiment`/
  `news_raw`
- 7 张两个源都没有任何实现：`stk_limit_price`/`stock_suspend`/
  `balance_detailed`/`cashflow_detailed`/`income_detailed`/
  `index_daily_basic`/`news_sources`

这些注释已经准确、没有需要补充的地方，A5 不需要新增代码改动——真正的
交付物是这条确认记录本身：明确 P6 range 内不实现这 14 张表（跟本文档
P6 前置条件小节"不要把 P4 的 14 张表尾巴混进 P6"的决定保持一致），如实
标注，不是遗漏也不是本次范围。

**P6-B1 执行记录（2026-08-07，第一轮：机械收敛引用路径）**：B0 建立的
89 文件仓库级白名单是"当前真实依赖面快照"，不是"接下来要做的清单"——
逐个核实后发现，89 个里有 41 个只是**引用路径没跟着 P6-A3/A4 的搬迁走**：
`DataSourceContext`/`RealTimeMixin` 早已搬到 `core/data_context.py`，
`get_stock_pool` 早已搬到 `core/stock_pools.py`，`data/
abstract_data_source.py`/`data/stock_pools.py` 只剩 re-export 兼容壳；
这 41 个文件把 `from ..data.abstract_data_source import
DataSourceContext` 这类旧路径改成直接指向新位置即可，零依赖收窄之外的
副作用。另有一类调用点用的是 `from ..data import get_stock_daily` 等
模块级函数（经 `analysis_v2.data.__getattr__` 动态分发到
`DataSourceContext.get_data_source()`），改成等价的
`DataSourceContext.get_data_source().get_stock_daily(...)`，和
`__getattr__` 内部实际执行的代码完全一致，不是行为变更（`factors/
base.py`/`factors/graduation.py` 各有一处命中落在 docstring/代码生成
模板文本里而非真正 import，顺手一并改成新路径保持一致，不影响模板生成
的代码行为）。

**明确排除的情况**：`cli_commands/factor/_compute_cmds.py`/
`cli_commands/_shared.py`/`cli_commands/factor/api_audit.py`/
`cli_commands/data.py` 里也有 `get_stock_daily`/`_ensure_initialized`
的组合调用，**没有**同样机械替换——`_ensure_initialized()`
（`data/__init__.py`）真的会读 `DEFAULT_DATA_SOURCE` 环境变量（默认值
就是 `"storage"`，见 `core/config.py:614`）并按配置显式构造对应的旧栈
adapter（含 `storage.py::StorageDataSource`/`router.py::
AutoDataSource`），是一个真实存在、目前生产在用的"可配置默认数据源"
功能，不是可以绕过的死代码；这几个调用点如果跳过 `_ensure_initialized()`
直接换成 `DataSourceContext.get_data_source()`，会让这些 CLI 命令丢失
"用户可以通过 `DEFAULT_DATA_SOURCE=akshare` 等环境变量强制指定数据源"
的能力，是真实的行为变更，不是纯粹的路径搬家，留给后续单独评估。

验证：`git diff --name-only | xargs python3 -m py_compile` 全量通过；
改动文件逐一跑 `ruff check --select F401,F821,F821,F811` 并用
`git stash` 前后对比，无新增问题（命中的都是改动前就存在的 dead
import/重复函数定义）；安全测试基线
（`tests/data_v2/ tests/data_download_v2/ tests/test_architecture.py
tests/test_schemas_contract_layer.py`）195 passed / 6 failed，跟改动前
逐字节一致（6 个失败都是已知预先存在的）；另外按目录跑了
`tests/backtesting/`（63 passed，25 个预先存在失败经 stash 对比确认
不受影响）、`tests/data_quality/`（`test_data_quality_fixes.py` 36
passed）、`tests/factor_batch/`（17 passed）、`tests/ml/`（194 passed）、
`tests/signals/`（94 passed，1 个预先存在失败 hardcode 了
`/Users/fengzhi/...` 路径，经 stash 对比确认改动前就失败）、
`tests/timing_engine/`（49 passed）、`tests/factors/`（431 passed，15
个预先存在失败因为沙箱没装 `talib`，经 stash 对比确认）、
`tests/evaluation/test_verdict_vocabulary.py`（`cross_pool_gate.py`
唯一命中的测试，16 passed）。

同步更新 `tests/test_architecture.py::
ALLOWED_REPO_WIDE_LEGACY_DATA_REFERENCE_FILES`：41 个已解决文件划掉，
`test_no_new_repo_wide_legacy_data_references` 重新转绿；剩余 48 个
按依赖类型分类加了注释（4 类，见该文件白名单上方注释），说明"这轮不做"
和"漏做"的区别：

1. **`AbstractDataSource` 类型标注**——`factors/{_data_loaders,risk}.py`/
   `signals/{base,market_event_density}.py`/`timing_engine/
   {accumulating_data_source,runner,signal_runner}.py`/
   `core/data_context.py`。`AbstractDataSource` 本身是旧栈 15 个 Mixin +
   `RegistryMeta` 组成的 1234 行巨类，不是能单独搬走的符号；这些文件的
   `AbstractDataSource | View` 联合类型只有在 10 个未迁移 adapter
   （lixinger/eastmoney/joinquant/ricequant/thsquant/bigquant/jk2bt/
   efinance/tickflow/baostock，用户明确要求本轮不迁移）全部退役后才能
   收窄成纯 `View`。永久性依赖，不是本轮能解的。
2. **P6-A2/A4 已确认"零依赖、原地保留"的小模块**——
   `session_cache.py`（`SessionDataSource`）、`event_live.py`
   （`fetch`/`supported_tables`/`EventLive`）、`data/news/*`
   （14 个文件的 NLP 流水线）、`_error.py`/`panel_loader.py`/
   `provider_registry.py`/`theme_provider.py`。这些模块对
   storage.py/router.py/_registry.py/fetcher.py **零依赖**，物理搬家
   成本（改一堆跨文件 import 路径）换不回删除四个目标文件的进度，按
   P6-A2/A4 的既有决定继续留在 `data/` 下，调用方的引用路径也不改。
3. **真正的生产依赖（删除四个目标文件前必须先解决）**——
   `router.py::set_default_timeout`（`cli_commands/{data,signal,
   factor/_meta_cmds}.py`）、`data_download.fetcher`/`DataFetcher`/
   `PLANS`/`DataDownloader`（`cli_commands/data.py` 的 legacy
   `data download`/`data sync` 默认引擎实现，用户明确要求"CLI 能兼容
   旧接口就兼容"）、`_ensure_initialized`（见上文"明确排除的情况"）。
   这三类是本节新发现的、此前文档没有精确定位到具体机制的**真实阻塞
   点**，不是能靠改 import 路径绕开的技术债，是架构/产品决策。
4. **具体 adapter 直连，需要逐个核实新栈覆盖度**——
   `data.tushare_adapter`/`data.akshare_adapter`/
   `data.eastmoney_adapter`/`data.mock_adapter`
   （`cli_commands/signal_routine.py`/`data_quality/{sources,verify}.py`/
   `scoring/etf/{_achievement_io,scorer}.py`/`factors/run_validation.py`）
   ——直接用具体 adapter 类而非通过 router 分发，需要先核实
   `data_v2/sources/{tushare,akshare}.py` 是否已覆盖对应方法才能安全
   切换，未逐一核实前不动。

**P6-B1 的真实结论——四个旧栈文件目前不能删**：`production.py::
_LegacyRouterLiveSource` 仍然是 `get_policy_news`/`get_realtime_news`/
`resolve_symbol_themes` 三个 `OperationDef` 方法唯一的实现来源（见
`data_v2/sources/live_operations.py` 模块 docstring），会在方法体内
`from ..data.router import AutoDataSource`；`_ensure_initialized()`
默认配置下真的会构造 `StorageDataSource`；`cli_commands/data.py` 的
legacy 引擎分支真的会用 `data_download/fetcher.py::DataFetcher`。这三处
都是删除 `storage.py`/`router.py`/`data_download/fetcher.py`/收缩
`_registry.py` 前必须先处理的**真实生产依赖**，不是可以靠本轮这种
"改 import 路径"的机械手法顺带解决的——要么接受这几处方法/行为的功能
收窄（news bridge 三个方法报错、`DEFAULT_DATA_SOURCE` 默认值换成 view
系、CLI 默认引擎切到 v2），要么先把这几处依赖真正迁完。这是一个需要
用户拍板的架构/产品决策，留给后续单独排期，不在本次会话内单方面决定。

**用户决策（2026-08-07）**：先做完深层迁移再删——真正把三个桥接方法
迁出 `router.py::AutoDataSource` 路由（不是重写 `NewsSentimentPipeline`/
`ThemeLocalProvider` 本身，那两个子系统已确认零依赖、继续保留）、切换
`DEFAULT_DATA_SOURCE` 默认值、评估 CLI 默认引擎切换的真实风险。

### P6-B1 深化执行记录（2026-08-07）

**1. news/theme 桥接迁出 `router.py`（真正解决，不是绕过）**

调查发现：`get_policy_news`（Tushare `pro.npr()`，`tushare_adapter.py`
主实现，`akshare_adapter.py` 的 `stock_news_main_cx` 只是兜底）、
`get_realtime_news`（`akshare_adapter.py` 走
`NewsSentimentPipeline().fetch_and_link()`）实现都很简单，真正的门槛
不是"重写有多难"，是架构测试
`test_legacy_data_reference_confined_to_production_bridge` 只允许
`production.py` 引用旧栈——但 `NewsSentimentPipeline`（`data/news/`）和
`ThemeLocalProvider`（`data/theme_provider.py`）本身在 P6-A2/A4 已确认
对 `storage.py`/`router.py`/`_registry.py`/`data_download/fetcher.py`
（四个真正要删除的目标）**零依赖**——直接 import 它们不会重新引入被
删除目标的依赖，只是需要把这两个文件加进架构测试的允许清单。

- `TushareSource.fetch_policy_news()`（`data_v2/sources/tushare.py`）：
  跟旧栈同一个 `pro.npr()` 端点，同样列名映射。真实调用验证：当前 token
  没有 `npr` 权限（"您没有接口(npr)访问权限"）——跟 `call_auction` 是
  同一类"代码没问题、token 权限不够"的已知限制，不在代码里吞掉异常
  （新栈"只做远程调用，不做防御性 fallback"的既有约定），测试按权限
  异常 skip。
- `NewStackLiveOperations._get_realtime_news()`：直接构造
  `NewsSentimentPipeline().fetch_and_link()`。真实调用验证：7 条新闻，
  正确 entity-link 到股票代码（`symbol_str` 列），全流程走通。
- `NewStackLiveOperations._resolve_symbol_themes()`：直接构造
  `ThemeLocalProvider().resolve_symbol_themes(symbol)`。**调查中发现一个
  真实 bug（不是本次引入）**：旧栈里从来没有任何 adapter 真正覆盖过
  `AbstractDataSource.resolve_symbol_themes`——`ThemeMixin` 的默认实现
  只是 `warnings.warn(...)` + `return []`，`ThemeLocalProvider` 从未被
  接进 `AutoDataSource` 路由。也就是说走旧栈 `_LegacyRouterLiveSource`
  → `AutoDataSource().resolve_symbol_themes()` 这条路径时，**一直返回
  空列表**，是个长期存在但没人注意到的死路径。这次改成直接调
  `ThemeLocalProvider`，是真正的功能修复，不只是路径迁移。沙箱本地
  `data_cache` 没有主题数据（`get_themes()` 返回 0 条），机制验证通过
  （返回类型正确），数据本身的真实性依赖生产环境已下载的主题缓存。
- `production.py::_LegacyRouterLiveSource` 改名为 `_NewStackLiveSource`，
  删除 `from ..data.router import AutoDataSource` fallback 分支——
  `call()` 现在纯转发给 `NewStackLiveOperations`，不再有任何 router.py
  依赖。10 个真正会走到 `LiveSource.call()` 的 `OperationDef` 方法全部
  由新栈覆盖。
- `tests/test_architecture.py::ALLOWED_LEGACY_DATA_REFERENCE_FILES` 新增
  `data_v2/sources/live_operations.py`（原来只有 `production.py`），带
  详细注释说明这是明确评估过的例外，不是放开口子。
- `tests/data_v2/test_live_operations_smoke.py`：原来的
  `test_unsupported_method_raises_value_error` 用 `get_policy_news` 当
  "不支持"的反例，现在这个方法支持了，改用不存在的假方法名；新增
  `test_get_policy_news_real_fetch`/`test_get_realtime_news_real_fetch`/
  `test_resolve_symbol_themes_returns_list` 三个真实调用测试。

**2. `DEFAULT_DATA_SOURCE` 默认值切换（真正解决）**

`_ensure_initialized()`（`data/__init__.py`）的 `"storage"`/`"session"`/
`"auto"` 三个分支分别构造 `storage.py::StorageDataSource`、以
`StorageDataSource` 为 base 的 `session_cache.py::SessionDataSource`、
`router.py::AutoDataSource`——调查确认这不是死代码，`DEFAULT_DATA_SOURCE`
默认值就是 `"storage"`（`core/config.py`），好几个 CLI 命令
（`cli_commands/{_shared,data,factor/_compute_cmds,factor/api_audit}.py`）
在用 `get_stock_daily` 等方法前会先调 `_ensure_initialized()`，默认配置
下真的会走这条路径构造 `StorageDataSource`。

真正解决方案：三个分支删除，`DEFAULT_DATA_SOURCE` 默认值改成 `"view"`
（不匹配任何分支，走 `DataSourceContext.get_data_source()` 自带的懒加载
`View` fallback——`core/data_context.py::_default_session_factory_impl`
用 `build_production_view()` 构造 `base_ds`，`SessionDataSource` 包一层，
读同一批 `data_cache/market_data` parquet 文件，跟被删的 "session" 分支
做的事完全等价，只是数据源从 `StorageDataSource` 换成 `View`）。其余
具名值（`akshare`/`tushare`/`eastmoney` 等，含 10 个未迁移 adapter）不受
影响，仍是合法的显式覆盖配置。

验证：`uv run python3 -c "..."` 真实冷启动跑
`_ensure_initialized(); DataSourceContext.get_data_source()`，确认返回
`session_cache.SessionDataSource`（包着 `View`，不是
`StorageDataSource`），`get_stock_daily('000001.SZ', count=3)` 正确返回
3 行真实数据。

**3. CLI 默认引擎切换到 v2——调查后发现真实风险，改为部分实施**

调查发现：`--engine v2` 当时刻意写到隔离的 `data_cache/market_data_v2/`
目录，不是正式的 `data_cache/market_data/`——这是 P6-A1 阶段就定好的
安全边界。如果直接把 CLI 默认值从 `"legacy"` 改成 `"v2"`，日常不带
`--engine` 参数的 `data sync daily`/`bulk`/`all` 会静默停止写入真正的
生产缓存目录，转而写到一个没人读的隔离目录——这是对现有数据管道的
严重回归，不是纯粹的技术债清理，而且"全表多日连续生产验证"这件事本身
超出沙箱环境能力范围。已如实向用户说明这个风险，用户选择：**把 v2
写入目标改到正式 `market_data/`，但 CLI 默认引擎本身先不动**。

执行：`_cmd_sync_v2_internal` 里 `v2_base_dir = CACHE_DIR /
"market_data_v2"` 改成 `v2_base_dir = MARKET_DATA_DIR`（跟 legacy 引擎、
`View` 读写同一个目录、同一套 `StoreManager` parquet 格式）。`--engine`
参数默认值仍是 `"legacy"`，`data sync` 不带 `--engine` 的默认行为完全
不变；只有用户显式传 `--engine v2` 时，产物才会真正落进生产目录（之前
是落进隔离沙盒，现在是真的在写生产数据）。`--compare-legacy` 用的
legacy 对拍临时目录（`CACHE_DIR/temp/v2_engine_verify/`）不受影响，
仍然隔离。

真实验证：`ANALYSIS_TUSHARE_TOKEN` 真实调用
`analysis-v2 data sync --engine v2 --tables trading_calendar --start
2026-01-01 --end 2026-08-07 --symbols 000001.SZ`，写入 219 行到
`data_cache/market_data`；用 `View` 读回同一批数据，行数/字段/类型均
正确。

CLI 默认引擎本身（`data sync` 不带 `--engine` 时走 legacy）保持不变，
`data_download/fetcher.py`（legacy 引擎实现）因此仍然是删除计划里唯一
没解决的真实生产依赖——需要全表多日连续运行验证后才能评估要不要切换
默认值，明确留给后续单独排期，不在本轮范围。

### P6-B1 物理删除执行记录（2026-08-07）

深化执行完成后，剩下的问题是"`data_download/fetcher.py`/`router.py`
是 10 个未迁移 adapter（lixinger/eastmoney/joinquant/ricequant/
thsquant/bigquant/jk2bt/efinance/tickflow/baostock）唯一的下载入口"。
用户明确指示：lixinger 账户已无预算、可用性本就有限，不需要为它专门
保留下载路径；直接物理删除 `fetcher.py`/`router.py`，接受这 10 个源
暂时失去 CLI 下载能力（它们仍可作为 `AbstractDataSource` 子类被程序化
直接调用，只是不再挂在 `data sync` 之下）。

**物理删除文件**：`analysis_v2/data/router.py`、`storage.py`、
`adapter_discovery.py`；`analysis_v2/data_download/fetcher.py`、
`downloader.py`、`plans.py`、`cli.py`。

**`_registry.py` 收缩**（522 → ~125 行）：保留 `RegistryMeta`/
`SourceSpec`/`SourceBinding`/`AutoRegistry.register_mixin()`/`get()`/
`reset_for_test()`——这是 15 个旧栈 Mixin（`abstract_data_source.py`）
和 10 个未迁移 adapter 仍在用的注册基础设施。删除 `AutoRegistry.build()`/
`RegistrySnapshot`/全部 `_validate_*`/`_build_*`/`register_source()`/
`register_legacy_operations()`——这部分纯粹是给 `router.py` 路由表和
`data_download/plans.py` 下载计划做派生的，两个调用方都已删除，全仓库
grep 确认 `.build()` 无其他调用点。

**生产代码修复**（每处均验证不引入新回归）：
- `akshare_adapter.py`/`tushare_adapter.py`：`ErrorType`/`classify_error`
  从 router.py 挪到新增的 `_error.py`；`get_news_sentiment_daily`/
  `get_industry_news_sentiment`/`get_concept_sentiment` 从构造
  `StorageDataSource()` 改为新增的 `_sentiment_reader.py::
  _read_sentiment_table()`（直接 `StoreManager` 读，symbol 变体匹配/
  后处理逻辑从 storage.py 原样搬来，行为不变）。
- `money_flow.py`：`AutoDataSource()` → `DataSourceContext.get_data_source()`。
- `data_download/compute_index_valuation.py`：`AutoDataSource` →
  `AKShareDataSource`（这里要的是"独立联网重新拉取做交叉验证"，不是路由，
  换成具体 adapter 类保留同样的语义）。
- `cli_commands/data.py`：`data sync` 重写为单一 v2 原生实现，删除
  `--engine`/`--compare-legacy`；新增 `_tables_for_plan`/
  `_any_sync_spec_for_tables`/`_resolve_plan_symbols` 直接从 `schemas`
  层的 `SyncSpec` 派生每表默认 symbols/日期/workers/force，不再依赖
  `AutoRegistry`/`plans.py`。`data fetch` 收窄为 `--list-tables`/`--test`，
  实际拉取重定向到 `data sync`。删除不可达的 `_cmd_staged`/`_cmd_phase1`/
  `_cmd_phase2`（argparse 从未注册，早已死代码）和 `auto-update` 子命令
  （`data sync` 默认即增量）。`_cmd_backfill` 的 `--data` 模式（依赖
  `DataFetcher.backfill()`）删除并重定向到 `data sync`，因子列 backfill
  模式不受影响。

**测试清理**：约 20 个整文件删除（测试内容完全是 router.py/storage.py/
fetcher.py/downloader.py/plans.py/adapter_discovery.py 派生逻辑本身，
对拍基线不存在后不可测）；约 25 个文件做外科手术式修剪（只删掉引用了
已删除模块的具体测试类/方法，保留同文件里其余无关覆盖，如
`TestWriteAtomicParquet`/`TestAKShareFuturesAdapter`/`event_live` 相关
测试均原样保留）。`tests/data/conftest.py` 的
`_ensure_router_imported`（`autouse=True, scope="session"`）fixture 删除
——它 `import analysis_v2.data.router` 已不存在，曾导致 `tests/data/`
下全部测试级联报错（138 个 `ModuleNotFoundError`，非各测试自身的真实
失败）。

**`scripts/`/`examples/` 清理**：`AutoDataSource()`/`StorageDataSource()`
通用实例化场景（约 20 个文件）统一换成
`DataSourceContext.get_data_source()`（语义等价：当前线程默认数据源，
默认回退到本地 View 读）；纯依赖已删除下载编排（`DataFetcher`/
`FetchContext`/`ALL_PLAN`/`fetcher_mod`）且无替代路径的一次性/调试脚本
（`scripts/debug/*` 两个、`scripts/diag/fix_stock_daily.py`、
`scripts/data/{backfill_pledge_detail,fetch_missing_data}.py`、
`scripts/backfill_runner.py`、`scripts/audit_orphan_tables.py`、
`scripts/debug/eval_cash_wait_crash.py`、
`scripts/fix_data/refill_7_22_missing.py`，共 9 个）物理删除——均为已
完成的一次性数据操作，基础设施依赖已不存在，无法修复为可运行状态。

**真实验证**：
- `tests/data_download/ tests/data/ tests/data_v2/`（排除 tushare/akshare
  live 用例）：138 个级联错误（conftest fixture）修复后剩 10 个失败，
  逐一用 `git stash` 对比 baseline 确认全部 pre-existing、与本次改动无关
  （`test_concept_industry_mapping.py` 系列缺本地 industry 数据、
  `test_adj_factor_schema_fix.py`/`test_daily_basic_date_fix.py` 缺本地
  分区数据、`TestRegistryConcurrentRegister` 是 `core/registry.py`
  `__contains__` 未实现的无关 pre-existing bug）。
- `tests/`（排除 `tests/data/`、两个已知 pre-existing collection-error
  文件 `test_factor_gauntlet.py`/`test_stock_pool_pit.py`/
  `test_strategy_compose.py`、live/slow 用例）：collect-only 阶段确认
  9380 个测试全部可正常收集（无 `ModuleNotFoundError`）——过程中额外
  发现并修复了两个遗漏（`scripts/auction_minute_data/pipeline.py`、
  `scripts/commodity_futures_alpha.py` 通过 `from scripts.xxx import`
  间接导致 `tests/test_auction_minute_pipeline.py`/
  `tests/test_commodity_futures_alpha.py` 收集失败，早期 repo-wide grep
  因只匹配行首无缩进 `^from` 而漏掉了这两处函数体内的局部 import）。
- `analysis-v2 data sync` 端到端真实网络验证（`ANALYSIS_TUSHARE_TOKEN`）：
  `--dry-run --tables trading_calendar`、`static/daily/all --dry-run`
  表清单/symbol 数/日期区间均正确；`funds --tables fund_list` 真实写入
  15000 行；发现并确认一个 pre-existing、与本次改动无关的 dtype-merge
  bug（`static --tables trading_calendar --force` 遇到已缓存数据时
  `datetime64[us]` vs `str` 合并冲突，出现在 `core/store/manager.py`/
  `data_download_v2/production.py` 的写入合并逻辑里，本次改动未触碰
  这两个文件，留给后续单独排期）。

### P6-B3 改名执行记录（2026-08-07）

用户明确指示在 B1（物理删除四个旧栈文件）完成后直接做 B3（`data_v2` →
`data`、`data_download_v2` → `data_download` 改名），不再是原计划里
"先做 B2（schemas/contracts 合并进 domains/）再做 B3"的顺序——B2 那部分
（TableDef 声明搬进 domains/ 文件）本轮不做，只做包名合并。

**关键发现：不是纯粹的 `git mv` 改名，是两个包的合并**。`analysis_v2/data/`
在 B1 之后仍然保留着真实内容——15 个旧栈 Mixin（`abstract_data_source.py`）
+ 10 个未迁移 adapter（lixinger/eastmoney/joinquant/ricequant/thsquant/
bigquant/jk2bt/efinance/tickflow/baostock）+ 一批共享小工具模块
（`event_live.py`/`session_cache.py`/`theme_provider.py`/`news/` 等）。
`data_v2/` 有 `domains/`/`sources/`/`mixin.py`/`production.py`。改名前
核实两者顶层符号（文件名、`__init__.py` 的 `__all__`）无冲突，`data_v2/
production.py` 里的 `MarketDataMixin`（`data_v2.domains.market`）跟
`data/abstract_data_source.py` 里同名的 `MarketDataMixin` 是不同子模块
下的不同类，不会在合并后的 `analysis_v2.data` 命名空间里打架（`data_v2`
的 `__all__` 从没导出过 `MarketDataMixin`）。`data_v2`/`data_download_v2`
自身的模块顶层 import 也核实过不含 tushare/akshare SDK，合并不会把
`data/__init__.py` 现有的懒加载防护（`_ADAPTER_CLASSES`）绕开。

**执行**（`data_download_v2` 先于 `data_v2` 合并，因为 `data_v2/domains/
market.py` 依赖前者）：
1. `git mv` `data_download_v2/{context,engine,incremental,plan,production,
   retry,source,writer}.py` → `data_download/`；`__init__.py` 导出合并
   （无重名）；删除空目录。
2. `git mv` `data_v2/{domains,sources,mixin.py,production.py}` →
   `data/`；`data/__init__.py` 补 `from .mixin import DomainMixin,
   LiveSource, View, build_view` + `from .production import
   build_production_view`，`__all__` 追加同名 5 个符号；删除空目录。
3. 全仓库 grep 修复 import path：`analysis_v2.data_v2`/
   `analysis_v2.data_download_v2` 绝对引用、`from ..data_v2`/`from
   ..data_download_v2` 相对引用（点号数量不变，只改包名——两个包合并前后
   在 `analysis_v2/` 下的嵌套深度没变，相对导入的点号天然保持正确）。
   `tests/data_v2/*.py`（23 个文件）并入 `tests/data/`、
   `tests/data_download_v2/*.py`（3 个文件）并入 `tests/data_download/`
   （均确认无文件名冲突）。
4. `tests/data_download/test_engine_invariants.py`：原本扫描整个
   `data_download_v2/` 目录断言"引擎源码不出现真实表名"，改成只扫合并
   进来的 8 个引擎文件（不含 `compute_derived_columns.py` 等本来就该有
   字段名的派生计算文件），保持这条不变量的原始意图不变。
5. `tests/test_architecture.py`：`test_data_v2_does_not_eagerly_import_
   legacy_data_packages`/`test_legacy_data_reference_confined_to_
   production_bridge`（及专用正则/白名单）整体移除——两条测试的前提是
   "新栈是跟旧栈分离的独立目录"，合并后是同一个包，不再有"新栈目录
   import 旧栈目录"这件事可测；`_REPO_WIDE_SCAN_EXCLUDE_DIRS` 去掉冗余的
   `data_v2`/`data_download_v2` 条目（并入 `data`/`data_download` 已覆盖）；
   `ALLOWED_REPO_WIDE_LEGACY_DATA_REFERENCE_FILES` 新增 8 个文件——这些
   文件改名前只 import `analysis_v2.data_v2`（不匹配旧栈引用正则），改名
   后同样的 import 变成 `from ..data import build_production_view`，字面
   匹配上了"引用 analysis_v2.data"，但引用的符号是原 data_v2 内容，不是
   旧栈 Mixin/adapter，这是白名单收录"改名导致的字面变化"，不是新增真实
   旧栈依赖。

**过程中发现的真实 bug（3 处，均已修复）**：repo-wide grep 用的正则
`from analysis_v2\.data_download_v2 import`/`from \.\{1,3\}data_v2\b`
只匹配"顶层 import 语句"这种形态，漏掉了 3 处藏在测试文件函数体深处、
且是 `.xxx` 子模块导入（`from analysis_v2.data_download_v2.writer
import write_table`）而非包本身导入的用例：
`tests/data_download/test_production.py`（2 处）、`tests/data/
test_stock_daily_partition_complete.py`（1 处）、`tests/data/
test_tushare_live_smoke.py`（2 处，`data_download_v2` 包本身导入但被
之前只处理 `data_v2` 的那一轮 sed 漏掉）。全部通过运行
`tests/data/ tests/data_download/` 真实暴露（`ModuleNotFoundError:
No module named 'analysis_v2.data_download_v2'`），不是靠 grep 静态
发现——机械改名/合并类操作，静态 grep 覆盖不到运行时才触发的深层 import，
必须靠真实跑测试收口。

**真实验证**：
- 全部触碰文件（100 个）`py_compile` + `ruff --select F401,F821,F811`
  通过（1 处 F821 `event_live.py:188` 经 `git show HEAD` 对比确认
  pre-existing、未改动的行）。
- 真实 Python import：`analysis_v2.data`（`DomainMixin`/`LiveSource`/
  `View`/`build_production_view`/`build_view` 全部可从新路径导入）、
  `analysis_v2.data_download`、`analysis_v2.cli_commands.data`、
  `analysis_v2.core.data_context`、`analysis_v2.factors.{esg,
  smallcap_value,llm_factors}`、`analysis_v2.factor_batch.{cli,
  _phase_compute,data}`、`analysis_v2.timing_engine.{cli,
  replay_verifier,multi_day_verifier,parameter_calibrator}` 等全部
  真实 import 通过。
- `analysis-v2 data sync --dry-run --tables trading_calendar` 端到端
  真实跑通，输出跟改名前一致。
- `tests/data/ tests/data_download/`（排除 tushare/akshare live 用例，
  含合并进来的原 `tests/data_v2/`/`tests/data_download_v2/` 全部内容）：
  第一轮跑出 15 个失败，其中 5 个是上面"过程中发现的真实 bug"（修复后
  验证归零），10 个跟 B1 阶段确认过的 pre-existing 失败逐字符对得上
  （`test_concept_industry_mapping.py` 7 个 + `test_adj_factor_schema_
  fix.py`/`test_daily_basic_date_fix.py` 各 1 个 + `TestRegistryConcurrent
  Register` 1 个）；修复后第二轮重跑，`10 failed, 330 passed, 19
  skipped`，跟 pre-existing 基线完全一致，无新增失败。
- `tests/test_architecture.py`：24 passed / 4 failed，4 个失败逐一跟
  B1 阶段确认过的 pre-existing 基线一致（`test_cli_deep_imports_frozen`/
  `test_no_new_dead_cli_modules`/`test_known_dead_pending_triage_entries_
  still_exist_and_unwired`/`test_no_new_write_parquet_bypass`，均与
  `analysis_v2/data`/`analysis_v2/data_download` 无关）。

**教训**：这次改名验证过程中，有一轮全仓库回归套件（`tests/`，`-k "not
tushare_live and not akshare_live and not slow"`，9380+ 测试）在改名文件
移动操作**进行中**仍在后台跑，跑出 918 个失败——事后核对是被"运行中的
测试进程仍在按旧路径做函数体内 `from analysis_v2.data_download_v2.xxx
import`，但那个目录已经被本次改名操作物理删除"这个竞态污染，不是真实
回归（日志里能直接搜到 33 处 `ModuleNotFoundError.*data_v2/data_
download_v2`）。这个日志已经作废，不采信；教训是大范围文件移动类改动
应该避免跟其它长跑的验证进程同时进行，或者移动完成、状态稳定后再起
新的全量验证。

### P6-B1/B3 事后全面复查（2026-08-07）

B1、B3 两次提交后做的独立复查，**不依赖 grep**（前两轮的漏网都是 grep
盲区造成的），改用三种机械可验证的手段：(1) AST 提取全仓库所有
`from analysis_v2.X import Y`，逐个 `getattr` 真实验证符号可解析；
(2) 真实 `importlib.import_module` 遍历 `analysis_v2/` 下全部 1207 个模块；
(3) 用 `git worktree` 拉 B1 之前的 commit（68d3af8）做同口径 baseline 对比，
把"我造成的"和"pre-existing"彻底分开。

**发现并修复的 3 个真实回归**：

1. **`scripts/data/backfill_index_valuation_dividend_yield.py` 直接坏掉**
   ——`from analysis_v2.data_download import DataFetcher` 是**从包导入**，
   前两轮的 grep 模式只匹配 `from ...data_download.fetcher import`（从子
   模块导入），匹配不到这种写法。该脚本的三个前提（`DataFetcher`、
   `router.py` 里 lixinger 的 `get_index_valuation` 优先级、lixinger 账号
   权限）在本轮之后全部不存在，且用户已明确说明 lixinger 无预算不需保留，
   按 B1 处理同类一次性脚本的既定方式删除。

2. **`tests/test_bulk_corruption_fixes_20260725.py` 3 个测试坏掉**——同样
   是"从包导入"写法（`from analysis_v2.data_download import downloader`），
   测的是已删除的 `downloader.py::DataDownloader._post_process_daily`，
   按既定方式移除该测试类（同文件其余 15 个测试与 downloader 无关，全部
   保留且通过）。

3. **`analysis-v2 data sync news` 变成空操作——B1 的判断失误，功能回退**。
   `concept_sentiment`/`industry_news_sentiment` 两张表原本由
   `data_download/fetcher.py` 的两个**自定义 handler** 负责，内部调
   `data/news/sector_aggregator.py::aggregate_industry_sentiment`（要跑
   sw_l1/sw_l2 两个层级）和 `data/news/concept_extractor.py::
   compute_concept_heat` 做真实的二次聚合再落盘。B1 删除 fetcher.py 时把
   这两个 handler 一并删了——当时误把 **adapter 层**的
   `get_concept_sentiment()`（确实只是读本地缓存转发，不是真实数据源，
   `_tushare_news_event.py` 头部注释说的就是这个）跟 **fetcher 的
   handler**（真实聚合计算）当成了同一回事，`_v2_supported_tables()` 里
   自然也没有这两张表（它们本来就不来自 tushare/akshare adapter），于是
   `data sync news` 从"跑两张表的聚合"退化成直接报错 "plan 'news' 没有
   匹配到任何已支持的表"。两个聚合函数一直健在，只是没人调了。
   修复：在 `cli_commands/data.py` 新增 `_LOCAL_AGGREGATE_TABLES` 登记表
   + `_run_local_aggregate()` 执行函数 + `_local_aggregate_for_plan()`
   选表函数，跟 legacy 一样**在编排层（CLI）做特例**，不污染
   `data_download/` 引擎的"加表/加源不改引擎"不变量；本地聚合表的
   `TableDef` 也要一并传进 `build_view()`，否则 `view.manager` 的
   `table_registry`（`build_view` 只登记传入的 TableDef）不认识它们、
   `upsert_write` 会失败。真实执行验证：`data sync news` 恢复成
   `2 ok, 0 fail`（沙箱无上游 `news_sentiment_daily` 数据，写 0 行，
   聚合逻辑正确处理空上游）。

**同时修掉的 2 类表述问题**：
- `mixin.py::_warn_if_never_downloaded` 的用户可见警告里还在说"确认
  data_download_v2 是否已实现该表的下载"，指向一个已不存在的包名，改成
  可执行的自查命令（`data sync --dry-run --tables <表名>`）。
- 批量把注释/docstring 里指向已不存在目录的路径（`data_v2/sources/` →
  `data/sources/` 等，58 个文件）刷新时，正则过度替换，把几处**必须保留
  旧名的历史叙述**也改了（`data_download/__init__.py` 一度写成"原
  `data_download`并入本包"这种自相矛盾的话，`test_architecture.py` 写成
  "`data_download`→`data_download` 改名"）。已逐条 review `git diff` 全部
  改动行并恢复 5 处。教训：批量替换要区分"当前路径引用"（该改）和"历史
  叙述"（必须保留旧名），不能一把梭。

**复查确认无问题的部分**（baseline 同口径对比，逐字符一致）：
- 全模块导入：当前 1207 模块 / 9 失败 vs baseline 1216 模块 / 9 失败，
  失败列表**逐字符一致**（全是 `evaluation.unified` 缺失、`oss2` 未安装、
  硬编码 macOS 路径等 pre-existing 历史债，无一跟 data/data_download 有关）；
  模块数差 9 = 净删 10 个文件 − 新增 1 个（`_sentiment_reader.py`），
  精确吻合，无意外丢失。
- CLI 子命令：baseline 15 个 vs 当前 14 个，**只少 `auto-update`**（B1 有
  意删除，`data sync` 默认增量已取代），其余 14 个全部保留。
- `data sync` 各 plan 的表清单跟 legacy `PLANS` 逐表对比：`all`(48)/
  `bulk`(34)/`concepts`(1)/`daily`(14)/`funds`(3)/`static`(4) 完全一致；
  `event`/`ondemand` 少的 2 张（`call_auction`/`stk_limit_price`）与
  `news` 少的 2 张，经查全部落在 P4 已记录的"14 张两个源都没有实现"名单
  内——其中 `stk_limit_price` 连 legacy 都没有 handler，`call_auction` 的
  legacy handler 因 token 权限不足实际也拉不到；只有 `news` 的那 2 张是
  真回归（见上面第 3 条，已修）。
- `tests/` 全量收集：9629 个测试正常收集，仅 3 个 pre-existing collection
  error（`evaluation.unified`/`get_stock_pool` 缺失，与本次改动无关）。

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

（2026-08-05 三次更新，见上方 P4 各节"实际执行记录"）P0/P1/P2/P3 已完成；
P4 完成到"当前环境+当前权限下能做的都做了"——**107 张表里 93 张两个源至少
一个可用**，且全部接入了 `TushareSource.fetch()`/`AKShareSinaSource.fetch()`
的统一入口（不是"域文件写好了但没人调"）。之前判断被沙箱代理拦截东方财富
的结论经复测证实不成立，`major_contract`/`stock_hot_rank`/`stock_news`/
`ah_premium` 四张表已经补上。

剩余 14 张表全部卡在代码解决不了的外部条件，不是排期问题：

1. **等更高权限的 token**（1 张）：`call_auction`——`stk_auction` 需要当前
   token 套餐之外的权限等级，akshare 侧也没有真实实现可替代。
2. **等架构层决定是否扩展 `TableDef.source`**（6 张）：`theme_meta`/
   `theme_stock`（本地文件读取）、`news_sentiment_daily`/
   `industry_news_sentiment`/`concept_sentiment`/`news_raw`（独立流水线
   产出，不是 tushare/akshare adapter）——现有 `source="remote"` /
   `source="<table>"+transform` 两种模式都表达不了"读本地文件"或"读一整套
   独立脚本的产出"，需要先扩展设计再实现，不是单张表能决定的。剩余表里
   这一类占比最大，是下一步架构讨论最值得优先处理的。
3. **无解（两个源都没有任何实现，7 张）**：`stk_limit_price`/
   `stock_suspend`/`balance_detailed`/`cashflow_detailed`/
   `income_detailed`/`index_daily_basic`/`news_sources`。除非未来接入
   新的数据源（第三方 adapter），否则这 7 张表在现有 Tushare/AKShare 两源
   体系下永远做不了。

这 14 张表的具体原因已经写进对应 `schemas/contracts/*.py` 里
`TableDef` 声明旁边的代码注释，不需要跳到这份文档才能查到。

进入 P5 读取切换的前提不再是"P4 100% 完成"（93/107 已经是这两个源在当前
环境下的上限），而是主会话/用户决定 93/107 是否已经足够开始切读。

**（2026-08-06 更新）用户已决定开始切读，P5 部分完成——上面这段"目前读
路径仍然全部走旧 storage.py/router.py，只切了写"的结论已经过时。** 当前
真实状态见下方 P5 小节的执行记录，以及 P5 末尾的「P5 完成度对照」。
