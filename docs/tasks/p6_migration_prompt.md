# P6 收尾任务提示词（data_v2 迁移）

> 用途：交给一个全新会话执行 P6。这份文件假设执行者**没有**前面 P0–P5 的
> 对话上下文，所有必要事实都写在这里，但仍要求执行者自己去代码里核实，
> 不要只信这份文档。
> 生成于 2026-08-06，基于 commit `a6077d1` 之后的仓库状态。

---

## 0. 先做这件事：核实现状，不要信任这份文档的时效性

这份提示词里的每个数字都是 2026-08-06 用 grep 实测的。**开工前先重跑一遍**，
如果对不上，以你测到的为准，并在计划文档里更正——这个项目已经出现过至少
两次"凭印象估数字，实测差一个量级"的情况（见 `docs/plans/
data_v2_migration_plan_20260803.md` 里 P5 的"更正一处此前的错误估计"）。

```bash
# 第 1 步的依赖面
rg -c "schemas\.contracts" --type py

# 第 2 步的依赖面（两个不同量级的数字，都要看）
rg -c "AutoDataSource\(\)|StorageDataSource\(\)" --type py
rg -c "_registry import|AutoRegistry|from analysis_v2\.data\.storage import|from analysis_v2\.data\.router import" --type py

# 测试基线（先记下来，改完要对比）
uv run pytest tests/data_v2/ tests/data_download_v2/ tests/test_architecture.py -q --no-cov -k "not tushare_live and not akshare_live"
```

**已知测试基线（2026-08-06）**：185 passed / 4 failed。那 4 个失败
（`test_cli_deep_imports_frozen`、`test_no_new_dead_cli_modules`、
`test_known_dead_pending_triage_entries_still_exist_and_unwired`、
`test_no_new_write_parquet_bypass`）是 P5 之前就存在的，跟 data_v2 无关。
**不要试图在 P6 里顺手修它们**，但也不要让失败数量增加。

---

## 1. 当前状态（P5 结束时）

读路径已经切到 `data_v2`：

- `data_v2/production.py::build_production_view()` 是唯一生产装配入口，
  装配全部 107 张 `TableDef` + 全部 `OperationDef` + 11 个 `DomainMixin`
- 旧 `StorageDataSource` 上的 128 个 `get_*` 方法，128 个都能在 `View` 上
  解析（`tests/data_v2/test_production_view_coverage.py` 锁定这条不变量）
- `DataSourceContext` 的两级默认值兜底也指向 `View`
- 11 个真实入口已切（factor_batch ×3、attribution、factors/llm_factors、
  cli_commands/signal_routine、timing_engine ×4、cli_commands/news）

**P5 有意没做完的部分**（不是遗漏，是明确记录的范围决策，细节见迁移计划
「P5 完成度对照」）：

| 项 | 状态 |
|---|---|
| 逐 domain shadow compare | 部分：4 张有真实数据的表做了字段级对拍，不是全表 |
| 因子/回测 checksum | 部分：做了"路径一致性"（换数据源不改变结果），没做"数值正确性" |
| 删除 `router.py` fallback | 依赖已收敛到一个桥接类，`router.py` 本身没删 |

---

## 2. P6 四步，以及每步真正要动多少东西

### 第 4 步先说：已天然满足，不用做

计划里的"删除 `data_cache/market_data_v2`，统一回 `market_data`"——这个
目录在当前环境里**根本不存在**（`--engine v2` 的产物没保留）。先 `ls` 确认，
确认后直接在计划文档里标记为"无需执行"，不要为了凑步骤去创建再删除。

### 第 1 步：`TableDef` 声明搬进 `data_v2/domains/<domain>.py`

**依赖面：29 处 / 15 文件——小，可以直接做。**

- `data_v2/domains/*.py` 12 处（搬迁目标端）
- `tests/data_v2/*.py` 13 处（跟着改）
- `cli_commands/data.py` 2 处、`data/abstract_data_source.py` 1 处（旧栈，
  第 2 步会一起处理）

目标形态是"schema = mixin 在同一个文件"（见
`docs/design/data_v2_and_data_download_v2_20260803.md` §2.2.1）。

**但注意一个具体的循环依赖陷阱**：`schemas/` 目前是**零依赖契约层**
（`schemas/base.py` 头部注释写明了），而 `data_v2/domains/` 依赖
`core.store`。已知有一个真实调用方会踩坑：

```
analysis_v2/core/store/duckdb.py:53:    from analysis_v2.schemas import get_table_schema
```

`TableDef` 一旦搬进 `data_v2/domains/`，`get_table_schema` 就得从那里取，
于是变成 `core.store → data_v2.domains → core.store` 的循环。这是 P0.1
当初把 `contracts/` 挪出 `data/` 时费劲绕开的同一类问题。

**搬之前先解决这一处**（它现在是函数内的懒加载 import，所以运行时侥幸
没炸，但搬完就会真的成环）。先跑
`rg -n "from analysis_v2\.schemas import" analysis_v2/core/` 确认还有没有
别的同类调用方。

### 第 2 步：删 `_registry.py` / `fetcher.py` / `router.py` / `storage.py`

**这是整个 P6 的主体，必须单独排期，不要和第 1 步混在一个 PR 里。**

两个不同量级的数字，都要看：

- **直接构造 `AutoDataSource()`/`StorageDataSource()`：83 处 / 58 文件**
  - `data_v2/production.py` 7（桥接类 + docstring）
  - `analysis_v2/data/` 旧栈内部 15（跟着被删的文件消失）
  - **非旧栈生产代码只有 6 处 / 4 文件**（见下方"四个硬骨头"）
  - `data_download/fetcher.py` 1（legacy 下载器，一起删）
  - `tests/` 19、`scripts/` 28、`examples/` 4
- **引用 `data.storage`/`data.router`/`data._registry`/`AutoRegistry`：
  217 处 / 121 文件**——这才是真正的规模，以 `scripts/`（~60）、
  `tests/`（~30）为主，生产代码里 `data_quality/`（9 文件）、`ml/`（4）、
  `cli_commands/` 也在其中

**四个硬骨头**（P5 刻意保留在 `AutoDataSource` 上的，每个都需要真实替代
方案，不是改 import 就行——切了会造成功能回退，P5 已经验证过）：

| 位置 | 为什么不能简单切 | 需要什么 |
|---|---|---|
| `factors/esg.py` ×2 | ESG 评级没有本地表，是真实实时拉取 | 在 `data_v2/sources/live_operations.py` 加实现 |
| `factors/smallcap_value.py` ×2 | 用 `get_listing_date`/`get_security_name`/`get_paused`，`View` 上没有 | 这三个方法要么迁进 data_v2，要么改用别的数据来源 |
| `cli_commands/data.py::_cmd_refresh_symbols` | 命令目的就是从远端刷新股票列表，`get_stock_list` 在 `View` 上是 `NotImplementedError` 占位 | 实现真正的 `get_stock_list` |
| `data_download/compute_index_valuation.py::validate` | 拿本地结果跟"重新拉取的参考值"交叉验证，换成只读 View 会让对拍失去意义 | 保留一个独立的实时取数路径 |

**还有 3 个 `OperationDef` 只有旧栈实现**，不迁完 `router.py` 删不掉：
`get_interactive_qa`（两个 AKShare 接口拼接 + 改列名）、`get_policy_news`
（多层 fallback）、`get_realtime_news`（依赖 `NewsSentimentPipeline` 整套
子系统）。参考已经迁好的 4 个：`data_v2/sources/live_operations.py::
NewStackLiveOperations`。

**`scripts/` 怎么办**：`CLAUDE.md` 的 scripts 治理规范把脚本分成"临时调试
（用完即删）/ 一次性 / 长期可复用"三类。28 个构造点里大部分是历史遗留的
一次性脚本。**建议先分类再动手**，不要无脑把 60 个脚本全改一遍——很多
应该直接删。这个分类结论要写进计划文档，别口头决定。

### 第 3 步：改名 `data_v2` → `data`、`data_download_v2` → `data_download`

必须在第 2 步真正删干净之后（否则包名冲突）。改名本身机械，但会碰到上面
121 个文件的 import path。放最后是有意的：迁移期间 `_v2` 后缀是"哪份是活的"
的明确信号。

---

## 3. 这个项目踩过的坑（省你重踩一遍）

**① 静默返回空是这个代码库最常见的失败模式，比抛异常危险得多。**
P5 期间发现旧栈 `storage.py::_auto_generate_storage_readers()` 有个保护
名单 `_manual_methods` 不完整，导致 `get_stock_daily`/`get_valuation` 等
十几个**有真实手写实现**的方法在模块导入时被无条件 `setattr` 成恒返回空
DataFrame 的 stub——`StorageDataSource().get_stock_daily(...)` 无论本地有
没有数据永远返回空。这个 bug 现在**仍然存在**于旧栈里。

对 P6 的影响：
- 拿 `StorageDataSource` 当对拍基线时，先用
  `getattr(ds, "get_xxx").__qualname__` 确认它不是那个 lambda stub，
  否则会得到"legacy 空、新栈有数据"的伪·不一致
- 删除旧栈时不要"照抄行为"——有些行为本身就是 bug

**② `sync=()` 不等于"这张表不需要本地存储"。**
P5 当天我把 `get_stock_minute` 实现成读一个从来没有任何管道写过的目录，
导致 7 个日内因子静默返回 NaN。`sync=()` 只表示"没有批量下载计划"，
真正的语义由 `TableDef.access`（`local`/`live`/`live_cached`）表达。
架构测试 `test_intraday_scale_tables_are_not_local_only_access` 锁定了
这条，别绕过它。

**③ 沙箱环境的两个硬约束**：Tushare 账号有"最大 IP 数量 5 个"的配额，
连续真实调用很容易打满（表现为 `您的IP数量超限`，不是代码 bug）；
`pro.stk_mins()` 另有 1 次/小时的限频。全量 `pytest` 在这个环境里会稳定
撞到 `py_mini_racer` + akshare `demjson` 的线程竞争崩溃（SIGILL/SIGSEGV），
跑不完——用覆盖改动面的子集 + 跟基线对拍的方式验证。

**④ 仓库既有 lint convention**：`TID252`（相对导入）在仓库里有 900+ 处
既存实例，`PLC0415`（函数内 import）也大量存在。改动文件时**不要顺手
"修复"这些**，只保证不新增别的类型的错误。判断方法是跟改动前的基线逐文件
对比，不是看绝对数量。

---

## 4. 验收要求

每一步都要满足，不满足就不算做完：

1. **测试数量不倒退**：185 passed / 4 failed 是基线。新增测试可以，
   失败数增加不行。那 4 个既有失败不要顺手修。
2. **架构不变量测试必须绿**，特别是这几条（它们是专门为了挡住 P5/P6
   期间可能犯的错而写的）：
   - `test_data_v2_does_not_eagerly_import_legacy_data_packages`
   - `test_legacy_data_reference_confined_to_production_bridge`
   - `test_intraday_scale_tables_are_not_local_only_access`
   - `test_production_view_coverage.py` 的 128/128 覆盖率对拍
3. **ruff/mypy 跟改动前基线逐文件对比**，不新增错误（既存 convention 除外）
4. **每一步单独提交**，不要把第 1、2、3 步混在一个 commit 里
5. **如实记录**：做不到的、范围缩小的、发现估计错误的，全部写进
   `docs/plans/data_v2_migration_plan_20260803.md` 对应小节，用"实际执行
   记录"的既有格式。**不要把"没做"写成"已完成"，也不要把范围悄悄缩小**
   ——这份计划文档前面几个阶段的价值就在于它如实记录了每一次的偏差。

---

## 5. 明确不要做的事

1. **不要为了推进 P6 而删掉还有真实调用方的东西。** 四个硬骨头每个都要
   有替代方案再切，没有方案就如实标记为阻塞，不要硬切成功能回退。
2. **不要"照抄旧栈行为"到新栈。** 旧栈里有确认的 bug（见坑 ①），迁移时
   要判断哪些是行为、哪些是缺陷。
3. **不要把 P4 的 14 张表尾巴混进 P6。** 那 14 张表卡在外部条件（7 张两个
   源都没实现、6 张需要架构决策扩展 `TableDef.source`、1 张需要更高权限
   token），不是 P6 的工作。
4. **不要在没有真实数据的情况下声称做了"数值正确性验证"。** 当前 107 张
   表里只有个位数有真实本地数据，绝大多数是空的或 `synthetic_fixture`。
   能做的是路径一致性验证，这两件事不要混为一谈。
5. **不要跑全量 `pytest`**（见坑 ③），会崩，浪费时间。

---

## 6. 建议的执行顺序

```
1. 核实现状（第 0 节的四条命令）→ 数字对不上就先更正文档
2. 第 4 步：ls 确认 market_data_v2 不存在 → 标记为无需执行     [10 分钟]
3. 第 1 步：TableDef 搬迁（先确认没有 Layer 0 调用方）          [半天]
4. 第 2 步 - 准备：scripts/ 28 个构造点分类（删 / 改 / 留）      [半天]
5. 第 2 步 - 硬骨头：4 个生产调用点各自的替代方案               [1-2 天]
6. 第 2 步 - 补齐 3 个 OperationDef 的新栈实现                  [1 天]
7. 第 2 步 - 真正删除四个旧栈文件 + 修 121 个文件的 import      [2-3 天]
8. 第 3 步：改名                                                [半天]
```

第 4→5→6 这三块是真正的工作量，也是唯一有技术风险的部分。第 7 步之前
不要开始删任何文件。
