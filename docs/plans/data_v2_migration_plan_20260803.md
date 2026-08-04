# data_v2 / data_download_v2 改造执行计划

> 日期：2026-08-03
> 配套设计：`docs/design/data_v2_and_data_download_v2_20260803.md`
> 状态：P0.1 已完成（2026-08-04），P0.2 起未开工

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

### P0.2 生成 107 张表的迁移清单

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

### P0.3 剥离 `data_download` 对 `data` 的反向依赖

`plans.py` 顶部有 `from ..data import abstract_data_source as _ads  # 触发 Mixin 注册`
这类副作用式 import。先把它改成显式调用，让依赖方向变干净，否则搬迁时会带出一串隐式初始化。

verify：`python -c "import analysis_v2.data_download.plans"` 不触发 adapter discovery
（现在 `data sync --help` 会打 `industry.flatten_fields` 警告，这一步之后应该消失）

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

---

## P2 垂直切一刀：market 域 + tushare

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
1. 删 schemas/（P0.1 后只剩 base.py）、data/contracts/、fetcher.py、
   router.py、storage.py 的自动化部分
2. data_v2 → data、data_download_v2 → data_download 改名
3. 删除 data_cache/market_data_v2，统一回 market_data（需按仓库红线征得同意）
```

改名放最后：迁移期间 import path 带 `_v2` 是明确的信号，改早了反而分不清哪份是活的。

---

## 各阶段产出与体量估计

| 阶段 | 新增代码 | 删除代码 | 可独立交付 |
|---|---:|---:|---|
| P0 | ~0（一次性脚本用完即删） | ~1500（手写 CacheTable） | 是 |
| P1 | ~900 | 0 | 是（骨架 + 假表） |
| P2 | ~800 | 0 | 是（market 双跑） |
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

## 立即可做的第一步

P0.1 的 diff 脚本。它不改任何代码，只产出一份报告：107 张表的手写 `CacheTable` 与
从 `TableDef` 派生的版本逐字段比对。

有差异 = 两份定义已经漂移，是潜在的现网 bug，值得先看。
零差异 = 直接删 1500 行，重复消除，且不依赖后面任何一步。
