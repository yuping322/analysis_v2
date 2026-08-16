# data_quality 包重构任务提示词

> 用途：交给一个全新会话执行。假设执行者**没有**任何前置对话上下文，
> 所有必要事实都写在这里，但仍要求执行者自己去代码里核实，不要只信这份文档。
> 生成于 2026-08-16，基于 commit `cf2d6f6` 的仓库状态。
> 前置方案：`docs/plans/data_quality_refactor_plan_20260805.md`（545 行，已拆好 7 个 PR）、
> `docs/refactor_backlog_review_20260816.md`（R4）

---

## 0. 先做这件事：核实现状。这份方案写于 08-05，之后底层换过一次栈

```bash
# 1. 包体量（方案说 22 文件 / 6165 行，实测对不上）
wc -l analysis_v2/data_quality/*.py | sort -rn

# 2. 公开 API 数（方案说 65）
uv run python -c "import analysis_v2.data_quality as m; print(len(m.__all__))"

# 3. 关键：多源对拍现在到底从哪里拿数据源
sed -n 1,120p analysis_v2/data_quality/sources.py
sed -n 1,40p analysis_v2/data_quality/_new_stack_shim.py

# 4. 待删的 verify.py 还有没有消费者
grep -rn "data_quality.verify\|data_quality import verify" --include="*.py" analysis_v2/ tests/ scripts/

# 5. 测试基线
uv run pytest tests/data_quality/ -q --no-cov -p no:randomly
uv run pytest tests/data/ -q --no-cov -p no:randomly
uv run pytest tests/test_architecture.py -q --no-cov
```

### 方案与现状的三处偏差（2026-08-16 实测）

| 方案（2026-08-05）说 | 实测 |
|---|---|
| 22 文件 / 6,165 行 | **23 文件 / 6,316 行** |
| `__init__.py` 暴露 65 个 symbol | **61 个** |
| `verify.py` 314 行 | **241 行** |

### ⚠️ 方案预见不到的一件大事：旧栈 adapter 已于 2026-08-12 全部退役

方案写完之后，`data/` 层整个换了栈。`data/*_adapter.py` 现在只剩
`mock_adapter.py` 和 `newsnow_adapter.py`，akshare/tushare 改走
`data/sources/`（`fetch(table, start, end, symbols)`，表名是参数）。

后果是 `data_quality/sources.py::_discover_adapters()`（扫 `data/*_adapter.py`）
**再也发现不到行情源**，多源交叉对拍一度只剩 newsnow 一个源，功能实际失效。
补救措施是新增的 `_new_stack_shim.py`（122 行，2026-08-12），把新栈 Source
包成旧 adapter 的形状。

**这对本任务的直接影响**：

- 方案 §4.1 要抽的 `comparison_runner`（统一比对链路）、§4.3 要抽的
  `availability.check_sources`（统一探活），正好坐在这块**刚改过的代码**上。
  动手前必须先完整读一遍 `sources.py` + `_new_stack_shim.py`，
  确认方案里描述的调用链还成立。
- `_new_stack_shim.py` 是方案里没有的第 23 个文件，处置方式方案里没写。
  **它不是孤儿，是活的适配层，不要当死代码删掉。**

**已知测试基线（2026-08-16 实测）**：

| 范围 | 结果 |
|---|---|
| `tests/data_quality/` | **13 passed**（只有 `test_new_stack_shim.py` 一个文件） |
| `tests/data/` + `tests/data_quality/` | 7 failed / 304 passed / 18 skipped |
| `tests/test_architecture.py` | 27 passed / 0 failed |

---

## 1. 这个任务最大的风险：几乎没有测试

`data_quality/` 有 6,316 行代码，测试只有 **1 个文件 13 个用例**，
而且只覆盖 2026-08-12 新加的那层 shim。**核心的 22 个文件零测试覆盖。**

方案 §8 给每个 PR 定的验收都是"CLI 输出 diff = 0"（`data compare` diff = 0、
`data quality` 五维分数 diff < 0.01……）—— 这是**手工金标准对拍**，
它依赖两件事：本地有真实数据，以及你在改动前先把基线输出存下来了。

这个环境里 `data_cache/` 只有 `market_data/` 和 `temp/`，绝大多数表是空的。

**所以第 1 步不是重构，是先把安全网搭起来**（见第 2 节第 0 步）。
跳过这一步直接抽公共层，等于在没有回归保护的 6,000 行代码上做手术。

---

## 2. 要做什么

### 第 0 步 — 先建安全网（方案里没有这一步，但必须做）

两件事，做完才允许动生产代码：

1. **把改动前的 CLI 输出存成金标准**。对每条要碰的命令，用同一组参数跑一遍，
   输出存到 `data_cache/temp/` 下（**不要提交到仓库**）：

   ```bash
   analysis-v2 data quality --json      > /tmp/golden_quality.json
   analysis-v2 data inventory --json    > /tmp/golden_inventory.json
   analysis-v2 data validate --mode daily --json > /tmp/golden_validate.json
   analysis-v2 data compare <symbol> --json      > /tmp/golden_compare.json
   analysis-v2 data spot-check --json   > /tmp/golden_spotcheck.json
   analysis-v2 data source check --json > /tmp/golden_source_check.json
   ```

   跑不通的命令**如实记下来**（多半是缺数据），那条链路本次就不要重构 ——
   没有基线就没有验收，宁可缩范围也不要盲改。

2. **给要抽取的三个公共件写特征测试**（characterization test，
   即"锁住当前行为"而非"锁住正确行为"）：`comparison_runner` /
   `freshness` / `availability` 各自的输入输出契约。
   放 `tests/data_quality/`，用合成数据，不依赖 `data_cache/`。

### 第 1~4 步 — 抽公共件，消除重复（方案 §4，PR-1 ~ PR-4）

这是本任务的主体。三处重复实现（实测仍在）：

| 重复项 | 实现处数 | 位置 |
|---|---|---|
| fetch → compare → 汇总流水线 | **4 处** | `scoring_rules.score_accuracy`（L150-260）/ `validation.run_daily_validation`（L96-141）/ `compare.run_compare`（L103-155）/ `spot_check.spot_check_daily`（L45-130）|
| freshness 评分 | **3 处** | `scoring_rules.score_freshness` / `inventory._classify_health` + `_days_since` / `doctor._check_freshness`（经 subprocess）|
| source availability 检测 | **3 处** | `scoring_rules.score_availability` / `source_check.check_availability` / `validation.run_daily_validation`（L80-89）|

每处都自带一份评分表和 cutoff，**互不对齐** —— 这才是真正的危害：
同一个"这张表新不新鲜"的问题，三个入口能给三个答案。

按方案的 PR 顺序（行号以你实测为准，方案是 08-05 的）：

- **PR-1**：新增 `comparison_runner.py`，`compare.run_compare` /
  `spot_check.spot_check_daily` 改薄包装。不动 scoring/validation。
- **PR-2**：新增 `freshness.py` + `availability.py`，
  `scoring_rules.score_freshness` / `score_availability` /
  `source_check.check_availability` 改薄包装，`inventory._classify_health` 调 `get_freshness`。
- **PR-3**：`scoring_rules.score_accuracy` 接 `comparison_runner`。
- **PR-4**：`validation.run_daily_validation` 接 `comparison_runner`
  （保留 sections 数据结构以兼容 `write_spot_check_report`）。

PR-3 / PR-4 可并行。

### 第 5 步 — 孤儿代码处置（PR-5）

方案 §5 已逐个给了处置决定。**动手前每个都要重新 grep 确认仍是孤儿**
（方案是 08-05 的，期间换过栈）：

| 符号 | 方案的处置 |
|---|---|
| `verify.py` 整文件（`CacheSource:91` / `cross_validate_api:147` / `run_verify_data_quality:161`）| **删**。财务三表交叉验证已被 `compare.run_compare(method="finance_indicators")` 覆盖 |
| `coverage.report`（= `coverage_report`）| 删，合并入 `check_table` 的 `verbose=True` |
| `scan.print_report` | 合并进 `scan_table` 的 `verbose=True` |
| `scoring_utils.*`（75 行 3 个函数）| 合并入 `scoring_core.py` 顶部 |
| `source_check.py:4` 自引用 import | 删这一行（docstring 写错位） |
| `inventory.to_dataframe` | **用起来**：`run_inventory(output_format="df")` + CLI `--format df` |
| `adapter_audit.*` | **保留 + 接 CLI**：`analysis-v2 data adapter-audit`（跟 `audit.py` 不重叠：audit 看 schema 漂移，adapter_audit 看实现完整度）|

⚠️ **删 `verify.py` 容易漏的一步**：它唯一的引用点在
`tests/test_architecture.py:927` 的 `ALLOWED_READ_PARQUET_FILES` 白名单里。
删文件必须同步删那一行，否则架构测试会红。那份白名单只许缩小不许增长，
你这次是让它缩小，符合预期。

### 第 6~7 步 — 入口收敛 + 补 CLI（PR-6 / PR-7）

- **PR-6**：`__init__.py` 公开 API 从 **61**（方案说 65）收敛到 ~18。
  删之前 `grep -rn "from analysis_v2.data_quality import" analysis_v2/ tests/ scripts/`
  确认无外部依赖。
- **PR-7**：注册 `analysis-v2 data adapter-audit` 和 `data coverage` 两个新子命令。

---

## 3. 这个项目踩过的坑

**① 静默返回空 / 静默降级是这个代码库最常见的失败模式。**
`data_quality` 尤其危险 —— 它是"数据可信度"的闸门包，一个静默降级的
freshness 检查会让下游以为数据是新的。改完自检：有没有任何一处
"探活失败 → 当成可用"、"取不到数 → 当成 diff = 0"。
`_new_stack_shim.py` 的 docstring 里就记着一次真实事故：
adapter 退役后交叉对拍只剩 1 个源，**功能实际失效但没有任何报错**。

**② `sync=()` 不等于"这张表不需要本地存储"。** 表的访问语义由
`TableDef.access`（`local`/`live`/`live_cached`）表达。做 freshness /
availability 判断时不要拿"有没有同步计划"当"该不该有本地数据"。

**③ 不要跑全量 `pytest`。** 沙箱里全量跑会稳定撞到 `py_mini_racer` +
akshare `demjson` 的线程竞争崩溃（SIGILL/SIGSEGV）。用覆盖改动面的子集。

**④ 真实网络调用有配额。** Tushare 账号有"最大 IP 数量 5 个"的限制，
连续真实调用容易打满（表现为 `您的IP数量超限`，**不是代码 bug**）。
`data compare` / `data source check` 这类命令会真的打网络，
建议金标准只采一次，之后靠合成数据的特征测试迭代。

**⑤ 仓库既有 lint convention 不要顺手"修"。** `TID252`（相对导入）900+ 处、
`PLC0415`（函数内 import）大量存在。判断标准是跟改动前基线逐文件对比不新增。

**⑥ 没有真实数据就不要声称做了"数值正确性验证"。**
能做的是路径一致性验证（改前改后同一输入得同一输出），
这跟"分数算得对"是两件事，不要在记录里混为一谈。

---

## 4. 验收要求

1. **失败数不倒退**：`tests/data_quality/` 基线 13 passed；
   `tests/data/` + `tests/data_quality/` 基线 7 failed / 304 passed。
   新增测试可以（本任务**应该**大幅新增），失败数增加不行。
2. `tests/test_architecture.py` 保持 **27 passed / 0 failed**。
   删 `verify.py` 时记得同步缩小 `ALLOWED_READ_PARQUET_FILES`。
3. **每个 PR 都要跟第 0 步存的金标准对拍**，按方案 §8 的容差：
   分数类 diff < 0.01，结构化输出 diff = 0。
   金标准跑不出来的链路，**在记录里明确写"本次未验收"，不要假装通过**。
4. `ruff check analysis_v2/data_quality/` 0 error；
   `mypy analysis_v2/` 跟基线逐文件对比不新增。
5. **每个 PR 单独提交**，可独立 revert。
6. **如实记录**：把三处偏差（23 文件 / 61 exports / verify 241 行）和
   "旧栈退役"这件方案预见不到的事，更正写回
   `docs/plans/data_quality_refactor_plan_20260805.md`，并在文末追加
   "实际执行记录"。**不要把"没做"写成"已完成"，也不要把范围悄悄缩小。**

---

## 5. 明确不要做的事

1. **不要跳过第 0 步直接抽公共层。** 6,316 行代码 + 13 个测试，
   没有安全网的重构就是在赌。
2. **不要删 `_new_stack_shim.py`。** 它不在方案的 22 文件清单里，
   但它是活的适配层，删了多源对拍立刻失效（而且是静默失效）。
3. **不要顺手重写 `sources.py::_discover_adapters()`。**
   扫 `data/*_adapter.py` 的逻辑现在只能发现 `newsnow_adapter`，
   看着像死代码，但它和 `_new_stack_shim.py` 是一对，
   要动就是一次独立的设计决策，不属于本次"消除重复"的范围。
4. **不要把 `symbols.get_random_symbols` 上移到 `core/`。**
   方案 §5 明确把它列为"后续优化，本方案不动"。
5. **不要为了让 7 个既有失败变绿而改代码。** 它们在 `tests/data/`，
   多半是缺本地数据，跟本任务无关。
6. **不要在项目根目录创建文件**（CLAUDE.md 规定根目录写入需先征求用户同意）。
   金标准输出放 `/tmp` 或 `data_cache/temp/`，不要提交。

---

## 6. 建议执行顺序

```
0. 核实现状（第 0 节 5 组命令）+ 读 sources.py / _new_stack_shim.py  [半天]
   → 三处偏差和"旧栈退役"先更正写回方案文档
1. 第 0 步：采金标准 + 写三个公共件的特征测试                        [1 天]
   → 跑不通的命令如实记录，对应链路本次不重构
2. PR-1：抽 comparison_runner，compare / spot_check 改薄包装         [1 天]
3. PR-2：抽 freshness + availability，三处调用点改薄包装             [1 天]
4. PR-3 / PR-4：scoring_rules 与 validation 接 comparison_runner（可并行） [1 天]
5. PR-5：孤儿处置（含删 verify.py + 同步架构测试白名单）             [半天]
6. PR-6：__init__.py 从 61 收敛到 ~18                                [半天]
7. PR-7：补 data adapter-audit / data coverage 两个 CLI              [半天]
```

方案原估 ~6 工作日（4h/d），**加上第 0 步的安全网，实际按 7~8 天算**。
第 1 步是整个任务成败的关键；如果金标准大面积跑不出来，
正确的反应是**缩小重构范围到能验收的那几条链路**，而不是硬着头皮改完。
