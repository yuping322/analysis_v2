# 方案（详版）：因子计算内存治理 · 框架化简 · 成熟度提升 · ml 重构 · 下一步优先级

> **状态**: 活跃 | **类别**: 计划 | **更新**: 2026-07-04（v3，新增第二轮诊断，见文首）

---

# ⚠️ 第二轮诊断（2026-07-04 晚）：为什么修完还是爆

> 背景：main 已落地第一轮 P0 的多数项（缓存键补日期、内存准入、fast 组并发 ≤2、`_lazy` float32、删 backfill 整组一批特例、pipeline 拆分）。但 factor batch 仍然爆内存卡死。本节基于 origin/main（`976361d`）逐行复核，找到 3 个原因：**1 个没修到的最大头、1 个修复引入的新回归、1 个护栏形同虚设**。

## 诊断 1（最大头，没修到）：回填时启动即全区间预加载，chunk 只切了计算、没切数据

**代码**：`factor_batch/cli.py:210-221`（backfill 路径）：

```python
lb_start = start_date - lookback_days*2
total_days = (end_date - lb_start).days
session_ds = SessionDataSource(
    base_ds, config.symbols, config.end_date,
    max_daily_count=total_days + 100,     # ← 覆盖整个回填区间！
    lookback_start=lb_start,              # ← 从回填起点往前推！
)
```

**通俗解释**：`chunk_days` 只是把"加工"切成了 100 天一段，但"进货"没切——进程一启动，SessionDataSource 就把**全市场 × 整个回填区间**的日线、估值、指数、财务原表、宏观数据**并行地全部装进内存**（`session_cache.py:94-112`，5 路 preload 同时跑）。回填 3 年 ≈ 5,400 只 × ~2,700 行 × 12+ 列，仅数值就 ~1.4GB，加上 5,000 个小 DataFrame 的对象包装、symbol/date 字符串列、拆分时"大表 + 分片"双份同存（`_load_daily_fallback` 先一次查出巨表再 groupby 拆），deep memory 轻松 4-6GB+。**这一切发生在任何 chunk、任何内存护栏起作用之前。**之后每个 chunk 构面板、2 个组并发，全都压在这个基数上 → 交换区开始颠簸 → 表现为"卡死"（进程活着但每步都在等换页，直到 3600s 超时或 OOM-kill）。

**为什么日常增量跑不爆**：增量模式 `max_daily_count` 默认 400（`session_cache.py:74`），预加载被兜住了。**爆的是回填**——恰好是把 `max_daily_count` 放大到全区间的那条路径。

## 诊断 2（修复引入的新回归）：缓存键修对了，但缓存容量没同步改，钉死的面板从 1 份变 4 份

**代码**：`factors/base.py:1232-1245`（键已含日期/数据开关，✅ 正确性修复）+ `base.py:734`（`_MAX_PANEL_CTX_CACHE_SIZE = 4`，❌ 没改）。

**通俗解释**：修复前，键只有 symbols → 整个 run 只有 1 个（错误但只有 1 份的）面板常驻。修复后，**每个 chunk 一个新键** → FIFO 缓存现在会**钉死最近 4 个 chunk 的完整 PanelContext**——每个含 ~190 万行 × ~30 列的面板 DataFrame（~450MB）加各自的派生缓存。粗算 4 × (450MB + 派生) ≈ **2GB+ 被白白钉死**，而跨 chunk 复用率是零（旧 chunk 的键永远不会再被查）。第一轮方案里"cache size 4→1"和键修复是配套的，只落了一半。**一行改动（4→1）立省 ~1.5GB。**

## 诊断 3（护栏形同虚设）：只在派发前检查一次，阈值 1GB 太低，且管不到预加载

**代码**：`factor_batch/_phase_compute.py:41,183-193`。

三个问题：① 检查点在 fast 组**创建线程池前只跑一次**，之后所有组一次性 submit，运行中内存涨到天上也无人过问；② 阈值 `_MEMORY_MIN_AVAILABLE_MB = 1024`——单组峰值就 370MB-1GB+，等可用只剩 1GB 才降级，为时已晚且降级后照样在交换区里爬；③ 它在 pipeline 内部，而诊断 1 的预加载发生在 CLI 层、比它早几分钟——大象进屋之后才开始查门票。

## 立刻可用的止血办法（不改一行代码，今天就能跑）

**把回填在 shell 层按时间窗分段跑**，每段一个独立进程：

```bash
# 按半年一段跑 3 年回填；每段进程退出 = 内存完整还给操作系统
for range in "2023-01-01 2023-06-30" "2023-07-01 2023-12-31" \
             "2024-01-01 2024-06-30" "2024-07-01 2024-12-31" \
             "2025-01-01 2025-06-30" "2025-07-01 2025-12-31"; do
  set -- $range
  analysis-v2 factor-batch backfill --start $1 --end $2 \
      --chunk-days 40 --lookback-days 250   # workers 用默认 2 或配 1
done
```

原理：诊断 1 的预加载量由 CLI 的 start/end 决定，窗口切半年 → 预加载从"3 年全市场"缩到"半年 + lookback"；且**每段是独立进程，退出即把内存（包括碎片）整体还给 OS**，同时绕开诊断 2 的缓存钉死累积。这等于用 shell 手工实现了下面 F1 的最终形态，先解燃眉之急。

## 代码修复清单（按性价比排序）

| # | 修复 | 位置 | 做法 | 预期收益 | 工作量 |
|---|------|------|------|----------|:------:|
| F1 | **会话按时间窗重建（把 shell 分段固化进 CLI）** | `cli.py` backfill 路径 | 外层按 `window_months`（默认 6）循环：每窗构建只覆盖"窗 + lookback"的 SessionDataSource → `run(窗内 config)` → `session_ds.close()` + 释放；提供 `--isolate-windows` 用 spawn 子进程跑每窗（彻底归还内存） | 预加载基数从 O(全区间) 降到 O(窗)，回填内存与总区间长度**脱钩** | 1-2 天 |
| F2 | **`_MAX_PANEL_CTX_CACHE_SIZE` 4 → 1** | `factors/base.py:734` | 一行。键含日期后跨 chunk 零复用，缓存 >1 纯属钉尸 | 立省 ~1.5-2GB | 5 分钟 |
| F3 | **护栏移位 + 循环化** | `cli.py` + `_phase_compute.py` | ① CLI 预加载前按 `symbols × days × cols × 8B × 2` 估算，超过可用内存 60% 时自动启用 F1 分窗（或拒跑并提示）；② fast 组改为**逐组派发前**各查一次内存，不足则等待前组完成再派发；③ 阈值改为 `max(2×单组峰值估算, 4GB)` | 把"爆了才知道"变成"根本不让爆" | 1 天 |
| F4 | **预加载大表-分片双份同存修复** | `session_cache.py:_preload_daily` | groupby 拆分改为迭代消费 + 及早 `del df`；或直接跳到第一轮 P1-4 的"每 adjust 一张大表"方案（拆都不拆，切片即视图） | 启动峰值 -1× 全量数据 | 0.5 天（临时版）|
| F5 | **流式写盘**（第一轮 P1-1，仍未做） | `_phase_compute.py:286-360` | `accumulated` 仍在攒齐再写，按归档设计实施 | 单组常驻 = 1 个 sub-batch | 3-4 天 |

**验收**：3 年全市场回填在 16GB 机器上跑通，全程 RSS < 10GB，无交换区颠簸；`peak_memory_mb` 与窗口数无关（每窗峰值恒定）。

**"卡死"的定性**：不是死锁——是预加载 + 并发组把物理内存吃穿后进入 swap 颠簸，每个 pandas 操作都在等换页，日志停止滚动，直到 3600s 组超时或 OOM-killer 出手。F1-F3 落地后此现象应随内存峰值一起消失；若仍有挂起，再查 DuckDB 共享连接锁与 numba 首次编译锁（目前证据不指向它们）。

---
> 性质：只做方案，不改代码。所有结论均经源码逐行核实，附文件行号；每个修复项给出"改哪里、怎么改、为什么安全、怎么验收、预估工作量"。
> 配套阅读：`docs/design/architecture_cleanup_plan_20260702.md`、`docs/design/pipeline-perf-optimization-plan.md`（§9）、`docs/archive/pipeline-memory-streaming-write-design.md`、`docs/plans/alpha_engineering_roadmap_20260630.md`、`docs/plans/plan_20260702_freeze_baseline.md`

---

## 0. 一页摘要

| 议题 | 一句话结论 |
|------|-----------|
| 1. 爆内存 | 7 个因素**相乘**：文件组并发 ×2-4、攒齐再写、backfill 整组一批、PanelContext 派生缓存只进不出且全 float64、面板构建瞬时 3 份拷贝、SessionDataSource 全市场 5000+ 个小表常驻、内存碎片不还 OS。另发现 **1 个疑似正确性 bug**（面板缓存键不含日期，跨 chunk 可能复用过期数据，需优先验证） |
| 2. 框架化简 | 挖出 3 个死/近死模块（`phase2_cache` 零消费者、`panel_store` 仅自包再导出、`batch_compute.py` 1,279 行仅 1 个消费者）；缓存层 6→1；pipeline.py 按 phase 拆分；shim 到期清理 + tach 契约；产物/实验出包 |
| 3. 成熟度 | ~2.5/5。**新实证**：当前分支 `pytest tests/` 收集阶段即中断（一个测试 import 已被迁移删除的私有符号 `_shift`），说明"迁移完没跑全量测试"就合入了；功能性改动（面板缓存）藏在 `feat(evaluation): add PBO gate` 和 `dr` 这类无关/无意义提交里 |
| 4. ml 重构 | 69k 行四代并存，但**外部血缘极小**（真正的包外消费者只有 2 个 CLI 文件），重构安全。好消息：最担心的 `factor_preprocessor` "分叉"实测 diff 仅 21 行且基本是 docstring，合并是半天的事。v2/research 单目录 8,875 行一次性研究脚本可直接删 |
| 5. 下一步 | P0（本周）= 验证疑似正确性 bug + 内存止血 + 修坏掉的测试套件 + 修 CI 矩阵。P1 = 继续冻结评估基线主线。P2 = ml 去重与冻结。P3 = 框架化简。给出 4 周逐周验收表 |

体量参考：主包 1,026 个 py 文件 / 35.0 万行；测试 267 文件 / 8.8 万行、可收集 7,583 个用例；注册因子 1,293 个。

---

# 议题一：因子计算爆内存

## 1.0 先用通俗的话讲清楚

把一次全市场因子计算想象成一个**仓库作业**：

- **原料**：全市场 ~5,400 只股票的日线（价格、成交量等），存在磁盘的 parquet 里；
- **车间**：每个"文件组"（technical / financial / sentiment…共 12+ 组）是一条产线，把原料加工成因子值；
- **成品**：按日期写回磁盘的因子 parquet。

现在的问题是：

1. **原料搬进车间时复印了好几份**——数据源缓存里一份（还是拆成 5,000 多个小盒子装的，包装比货重）、拼装面板时中间又两三份；
2. **每条产线各自搬一份原料**，而且好几条产线**同时开工**（并发），原料占用直接乘以产线数；
3. **产线上的半成品从不清理**——算过的均线、MACD 等中间结果全部留在工作台上（PanelContext 缓存只进不出），而且用的是双倍宽度的纸（float64，最终入库其实只存单倍宽 float32）;
4. **成品要攒够一整批才入库**——一个 chunk 内所有因子算完才写盘，写完前全部堆在车间里；历史回填模式下更是"整组 200 个因子攒一批"；
5. **仓库管理员只做登记不拦人**——代码里有内存日志（`_log_memory`），但没有任何"超了就不让新产线开工"的准入控制；
6. 最后，Python 进程的特性是**借来的内存很难还给操作系统**（碎片化），所以哪怕逻辑上释放了，任务管理器里的占用也只涨不跌，多跑几个组就爆。

下面每一条都对应到具体代码。

## 1.1 根因逐条展开（附证据与量化）

### 根因 A：文件组并发 × 每组独立峰值（乘数 2-4×）

**代码**：`factor_batch/pipeline.py:673-717`。fast 文件组用 `ThreadPoolExecutor(max_workers=min(len(fast_items), config.workers))` 并行跑，每个组独立走 `_phase2_multi_date` → 独立构建面板、独立持有结果字典。

**通俗解释**：单条产线的峰值假设是 X，两条同时开工就是 2X。当年做性能优化时（`pipeline-perf-optimization-plan.md` §9.1）就把这条标为**最高风险**，并写明 4 条必须的缓解措施，其中第 3 条是"**添加内存守护：启动前估算内存占用，超出阈值拒绝并发**"——grep 全库确认这条**从未实现**，现状只有事后打日志的 `_log_memory()`（`pipeline.py:120`）。

**量化**：§9.1 当时估算单组峰值 ~370MB、3 组并发 >1.1GB——这还是在 SessionDataSource ~2GB 基数之上的增量，且当时的估算是 19 天数据；现在日常跑更长区间，单组峰值成比例放大。

### 根因 B：攒齐再写 + backfill"整组一批"特例

**代码**：`pipeline.py:771-844`。每个 chunk 内循环算 sub-batch，结果 `accumulated.update(res)` 全部攒进一个字典，**整个 chunk 算完才**调 `_write_multi_date_slices` 写盘。

更关键的是 `pipeline.py:743-744`：

```python
if backfill:
    factor_batch_size = len(fg_factors)   # 慢组一次算全部因子
```

**通俗解释**：正常模式好歹是 15 个因子一小批地算；但**历史回填**（恰恰是最容易爆内存的场景）下，financial 这类 ~200 个因子的慢组被这个特例改成"一批 = 全组"，分批降峰机制在最需要它的地方被整个绕开了。

**历史包袱**：`docs/archive/pipeline-memory-streaming-write-design.md` 已经把"边算边写"的方案完整设计好了（包括与 `_write_factors_merge` 的配合、崩溃恢复收益），但**归档了、没实施**。这不是没想到，是想到了没做。

### 根因 C：PanelContext 派生缓存只进不出、全 float64

**代码**：`factors/_panel_ctx.py`
- `_col_or_zeros(col, dtype=np.float64)`（:148）——基础列一律 float64；
- `_lazy()`（:312-318）——缓存字典 `self._cache` **没有任何逐出逻辑**；
- 全文件共 **41 处** `_lazy(` 调用点，且大多按参数展开（`ma_5 / ma_10 / ma_20 / ma_60 / ema_12 / rsi_6 / rsi_14 / boll_20 …`），实际缓存键远超 41 个。

**量化（通俗版）**：全市场 5,400 只股票 ×（回看 250 天 + chunk 100 天）≈ **190 万行**。每个 float64 派生数组 = 190 万 × 8 字节 ≈ **15MB**。一个技术面组跑下来缓存几十上百个键，**单个 PanelContext 轻松吃掉 1-2GB**。

**最讽刺的一点**：存储端早就是 float32 了——`factor_batch/panel_store.py:134,150` 和 `panel_utils.py:1650`（输出前 `astype(np.float32)`）。也就是说中间用双倍宽度纸打草稿，最后誊抄到单倍宽度纸上入库；草稿的"高精度"根本没有被保留下来，白白花了一倍内存。

### 根因 D（升级为疑似正确性 bug）：面板跨调用缓存的键不含日期

**代码**：`factors/base.py:1214-1252`

```python
cache_key = tuple(sorted(symbols))          # ← 键只有股票列表！
...
_MAX_PANEL_CTX_CACHE_SIZE = 4               # FIFO，无任何主动失效
```

grep 全库确认：**没有任何地方清空或失效这个缓存**（无 `.clear()`、无按日期失效）。

**这意味着两件事**：

1. **内存**：一次 run 里 symbols 固定 → 永远命中同一个 entry → 这个 PanelContext（连同根因 C 里越积越多的派生缓存）**全程存活到进程结束**，前面所有"算完释放"的努力对它无效。
2. **正确性（疑似，需验证）**：多 chunk 回填时，chunk 1 构建的面板只覆盖 chunk 1 的日期区间（`_build_shared_panel_ctx` 按 `end_date=chunk1_end, count=fetch_count` 取数，`base.py:1130-1133`）。chunk 2 再来取时命中缓存，**拿到的是只有 chunk 1 日期的旧面板**。同理，`include_financial` 等数据开关也不在键里——先来一个不带财务数据的组建了缓存，后来的财务因子组命中同一个 entry，财务列走 `_col_or_zeros` 的**填零回退**（`_panel_ctx.py:148-153`，只打一行 warning）。轻则该 chunk 因子值为空，重则被下游 `ffill()`（`pipeline.py:820-824`）用**过期值向前填充**悄悄掩盖。

**提交历史佐证**：这个缓存由提交 `e4749ce`（提交信息就俩字母 "dr"）引入、`8081782`（提交信息 "feat(evaluation): add PBO gate"，与 factors/base.py 毫无关系）修改——功能性改动藏在无关提交里，没有经过针对性 review，出这种键设计问题不意外。

**验证步骤（30 分钟，修复前必做）**：
1. 取 10 只股票，跑一次 `chunk_days=5`、总区间 15 个交易日的回填（强制产生 3 个 chunk）；
2. 再跑一次 `chunk_days=0`（不分块）作为对照；
3. 逐列对比两次输出的因子 parquet。若 chunk 版第 2、3 个 chunk 的日期段数值为空/等于 chunk 1 末值 → bug 实锤；
4. 同时构造"先跑 technical 组、再跑 financial 组"的顺序，检查 financial 因子是否全 0/NaN。

### 根因 E：面板构建过程中数据瞬时 3-4 份拷贝

**代码**：`factors/base.py:1130-1198`（`_build_shared_panel_ctx`）：

```
ds.get_stock_daily(...)      → 返回 per-symbol dict（第 1 份：SessionDataSource 缓存里的）
_standardize_daily × N       → parts 列表（第 2 份）
pd.concat(parts)             → 大面板（第 3 份；concat 期间 2、3 同时存活）
panel.sort_values(...)       → 排序返回新对象（第 4 份；sort 期间 3、4 同时存活）
```

**通俗解释**：把 5,000 个小盒子里的货倒进一个大箱子再重新码放，过程中同一批货最多有接近 3 份同时在车间里。这是**瞬时峰值**的主要来源之一——很多 OOM 恰好死在"日志显示正在构建面板"的时刻。

### 根因 F：SessionDataSource 全市场"逐 symbol 小表"缓存

**代码**：`data/session_cache.py:385-441`（`_preload_daily`）。按 `symbol × adjust` 拆成 5,000+ 个小 DataFrame 存 `self._daily[sym][adj]`，每个带独立 DatetimeIndex。

**通俗解释**：5,000 个小盒子，每个盒子自带一套包装（pandas 对象头、索引、列结构），**包装重量接近甚至超过货本身**（deep memory 远超数据量；档案文档估算此缓存 ~2GB）。且释放时机太晚：`_try_release_session_caches()` 要等到 post 阶段之后（`pipeline.py:364-367`），整个 Stage 2 全程压舱。释放函数本身要伸手进别人的私有属性逐层清理（`pipeline.py:70-99` 摸 `ds._ds._manager`），这是缓存层数失控的直接证据（详见议题二）。

### 根因 G（放大器）：gc.collect 撒胡椒面 ≠ 把内存还给操作系统

**代码**：pipeline.py 内 10+ 处 `gc.collect()`。

**通俗解释**：Python 的 `gc.collect()` 相当于"把车间里的废料归拢到废料区"，但**厂房（进程向 OS 借的内存页）并不因此退租**。长驻线程池里反复分配/释放大数组会造成 glibc arena 碎片化——废料区东一块西一块，新原料塞不进旧空隙，只能继续扩建厂房。这就是"日志显示每阶段都释放了、RSS 却只涨不跌"的原因。**根治手段只有一个：把重活放到子进程里干，干完整个进程退出，厂房整体退租。**

## 1.2 修复方案

总原则：**先验证（根因 D）、再测量、再止血、后结构化**。每一步用 `tests/golden` 数值对比保证因子结果不变；每一步独立合入、独立可回滚。

### P0 验证与止血（合计 2-3 天）

| # | 措施 | 改哪里 | 怎么改 | 为什么安全 | 工作量 |
|---|------|--------|--------|-----------|:------:|
| P0-0 | **验证根因 D 疑似 bug**（按 1.1-D 的 4 步 repro） | 不改代码 | 若实锤：短期修法是把 `start_date/end_date/count + 六个 include 开关`全部纳入 cache_key；这会让跨 chunk 缓存自然失效（每个 chunk 一个键 + FIFO=4 逐出旧的），同时修掉正确性和"全程存活"两个问题 | 键变严只会降低命中率，不会引入新错误路径 | 0.5-1 天 |
| P0-1 | **内存准入护栏** | `_phase2_individual` 派发循环（`pipeline.py:676` 附近） | 派发每个组前用 psutil 查系统可用内存，低于阈值（默认 25%）则不再并发派发、退化串行并打 warning；启动时按 `symbols × (lookback+chunk) × 预计列数 × 8B × workers` 打印预算估算 | 只影响调度节奏，不影响计算内容；这正是 §9.1 当年写明"必须"却没做的那条 | 0.5 天 |
| P0-2 | **fast 组并发默认 ≤2** | `pipeline.py:676`，`factor_batch/config.py:64` | `max_workers=min(len(fast_items), config.workers, 2)`；CLI help 注明"调大 = 用内存换时间" | 纯参数收紧 | 0.1 天 |
| P0-3 | **删 backfill 整组一批特例** | `pipeline.py:743-744` | 慢组同样按 `factor_batch_size` 分批；批间连续性靠既有的 chunk 内 ffill + 写入时 bfill（`_write_multi_date_slices` 的 backfill 分支）保持，行为等价 | 正常模式一直就是分批跑的，等于把慢组对齐到已验证的路径 | 0.5 天 |
| P0-4 | **建立内存基线** | 运维动作 | 固定样本（500 symbols × 1 年）跑一遍，把各 phase `_log_memory` 输出与 `BatchResult.peak_memory_mb` 存入 `docs/reference/memory_baseline_20260704.md` | 不改代码 | 0.5 天 |

**P0 验收**：全市场日常增量 `peak_memory_mb` 下降 ≥40%；因子 parquet 与改动前逐列 `allclose`；若 P0-0 实锤 bug，需另出数据修复通告（哪些历史回填批次受影响、是否需要重算）。

### P1 结构性降峰（1-2 周，按收益/风险排序）

| # | 措施 | 怎么改 | 预期收益 | 风险与对策 | 工作量 |
|---|------|--------|----------|-----------|:------:|
| P1-1 | **落地流式写盘** | 按 `docs/archive/pipeline-memory-streaming-write-design.md` 实施：sub-batch 算完立即经 `_write_factors_merge` 合并写盘，删除 `accumulated` 字典（`pipeline.py:771-844`） | 单组常驻内存 = 1 个 sub-batch（15 因子）而非全组（最大 200）；崩溃恢复顺带改善 | 同一日期文件写 N 次 → IO 变多。对策：设计文档已给出 merge-on-write 方案；先在慢组启用（收益最大），快组保持现状对比 | 3-4 天 |
| P1-2 | **float32 统一策略** | `_panel_ctx.py` 的 `_col_or_zeros` 默认 dtype 与 41 处 `_lazy` 派生量全部 float32；价格原始列如需精度可留 float64 白名单 | 面板 + 全部中间量内存**直接减半** | 中间舍入误差。对策：golden 对比设 rtol=1e-5；对累积型算子（cumsum 类，如 `panel_utils.py:1540` 已显式用 float64）保留白名单 | 2-3 天（大头是 golden 评审） |
| P1-3 | **PanelContext 派生缓存可清理** | 给 PanelContext 加 `clear_derived()`（保留 OHLCV 基础列引用，清 `self._cache`）；`compute_factors_batch` 每个 sub-batch 结束后调用 | 单 ctx 上限从"无界"变为"一个 sub-batch 所需" | 下个 sub-batch 若复用同一中间量需重算。numba 内核重算是秒级，用时间换内存合算 | 1 天 |
| P1-4 | **SessionDataSource 存储结构改造** | `_daily` 从 `dict[symbol][adj] → 小 DataFrame` 改为**每个 adjust 一张大表**（symbol 列用 category dtype，(symbol,date) 排序 + 索引定位），`get_daily(symbol)` 返回切片视图 | 消灭 5,000 个小表的对象开销与碎片，缓存本体预计 -50%+；顺带让根因 E 的"倒盒子"变成"大表上直接切" | 接口不变、实现换底。`get_daily` 调用方多，需要一轮回归 | 3-5 天 |
| P1-5 | **daily 缓存提前释放** | 面板构建完成后立即调已有的 `release_daily_caches()`（`session_cache.py:316`），而不是等到 post 之后 | Stage 2 中后段基数 -GB 级 | 需 grep 确认 post/cross 阶段不再回读 daily（cross 阶段读的是因子文件，不是行情） | 1 天 |

### P2 架构级（2-4 周，与议题二合并实施）

1. **单一数据平面**：每个 chunk 从 parquet 经 DuckDB **只投影所需列**、一次构建只读共享面板，所有文件组引用同一份（彻底解决根因 A/C/E/F 的"每组一份"）。这与议题二的"缓存层 6→1"是同一个工程。
2. **子进程隔离选项**：`analysis-v2 factor-batch --isolate-groups`，每个文件组在 spawn 子进程里跑，结束后 OS 整体回收内存——根治根因 G。历史大回填场景默认开启。
3. **内存回归测试**：`tests/perf/test_memory_smoke.py`——固定小样本跑 pipeline，断言 `BatchResult.peak_memory_mb < 阈值`（阈值 = P0-4 基线 × 1.2），进 CI 防回退。

### 1.3 不建议做的

- **不上 Dask/Ray/Polars**：瓶颈是自建缓存层叠加与拷贝，不是计算框架能力；换框架等于把 6 层缓存变 7 层。
- **不再加 gc.collect()**：已证明无效（根因 G），有效的是子进程隔离。
- **不做"全内存优化大重写"**：上表每项独立合入、独立回滚，任何一项失败不连累其他。

---

# 议题二：框架化简

## 2.0 边界先说清楚

**不化简的**：92 个 `factors/*.py` 因子文件、`panel_utils.py` 的 numba 内核、1,293 个注册因子。因子多是研究资产，不是负债。

**要化简的**：围绕因子的**执行框架、数据通道、包边界**——同一件事在框架里有几套做法、数据在几层缓存里转手、包里混进了多少不该在包里的东西。

**通俗判断标准**：新人问"我要算一批因子/加载一份行情，该调哪个入口？"——凡是这个问题有两个以上答案的地方，就是要化简的地方。

## 2.1 死代码与近死代码：直接删（收益最快，零风险）

本次调研 grep 全库消费者，结果比预想更好：

| 模块 | 行数 | 包内外消费者 | 处置 |
|------|-----:|------------|------|
| `factor_batch/phase2_cache.py` | 232 | **0 个**（除自身） | 直接删除 |
| `factor_batch/panel_store.py` | 228 | 仅 `factor_batch/__init__.py` 再导出，无实际调用方 | 确认无 CLI/脚本引用后删除或并入 `_pipeline_io` |
| `factors/batch_compute.py` | 1,279 | **仅 1 个**：`evaluation/statistics/factor_comparison/commercial_compare.py` | 见 2.2 |

**做法**：每个模块删除前跑一次 `grep -rn "<模块名>" analysis_v2 tests scripts --include='*.py'` 留档到 PR 描述里；删除后全量测试 + `analysis-v2 factor-batch` 冒烟。

## 2.2 因子执行引擎唯一化

**现状（通俗版）**：算一批因子有两条路——新引擎（`factor_batch/` + PanelContext 向量化，全市场一张面板上用 numba 内核算）和旧路（`batch_compute.py` 的 `compute_ma/compute_rsi/...` 逐股票 groupby，还自带一个小线程池 `_apply_per_symbol`）。两条路对同一个指标各有一份实现，改一处忘一处就会出现"同名因子两个入口算出不同值"。

**好消息**：旧路事实上已经死了 99%——唯一消费者是 `commercial_compare.py` 一个对比脚本。

**步骤**：
1. `commercial_compare.py` 改用 PanelContext 等价物（或确认该脚本本身已过期可删）；
2. `batch_compute.py` 文件头加 deprecated docstring + DeprecationWarning；
3. 一个迭代后删除文件（1,279 行 -1）；
4. 调试用的逐 symbol 路径保留 `--skip-batch`（`compute_factors_batch(skip_panel_ctx=True)`）这一个官方入口。

**验收**：`grep -rn "batch_compute" analysis_v2 --include='*.py' | grep -v tests` 归零。

## 2.3 数据缓存层收敛 6 → 1

**现状清单**（同一份行情/财务数据可能同时躺在其中几层）：

| 层 | 位置 | 缓存什么 |
|----|------|---------|
| SessionDataSource | `data/session_cache.py`（1,880 行） | 全市场日线/估值/财务/宏观，dict 结构 |
| StoreManager DataCache | `core/store/` | parquet 读取缓存 |
| fin_cache | `core/fin_cache.py`（10 个文件在用） | 财务数据全局缓存 |
| PanelContext 派生缓存 | `factors/_panel_ctx.py` | 指标中间量（议题一根因 C） |
| DuckDB 共享连接 | `factor_batch/duckdb_parquet.py` | DuckDB 侧 1GB memory_limit |
| ~~phase2_cache / panel_store~~ | — | 死代码（2.1 已处理） |

**失控的证据**：`pipeline.py:70-99` 的 `_try_release_session_caches()` 要 `getattr(ds, "_ds")` → `getattr(base_ds, "_manager")` 层层摸私有属性去清别人的缓存——当一个模块需要伸手进三层别人的口袋才能释放内存，说明缓存职责已经没有归属了。

**目标格局**：定义唯一的 `PanelLoader`（放 `data/` 层）：

```
PanelLoader.load(columns, symbols, date_range) -> DataFrame   # DuckDB 投影下推，只读所需列
PanelLoader.release()                                          # 唯一的释放入口
```

- 缓存策略（缓存什么、多大、何时失效）**只在这一处**；
- SessionDataSource 保留为 PanelLoader 的实现细节（结合议题一 P1-4 的大表化改造）；
- fin_cache / StoreManager DataCache 降级为无缓存纯 IO 或删除；
- PanelContext 只保留"派生指标缓存"职责，不再兼任数据加载（其 `_load_financial` 等 6 个 loader 移入 PanelLoader）。

**步骤与验收**：先立接口 + SessionDataSource 适配（不动调用方）→ 因子路径切换 → 删旧层。验收：`grep -rn "fin_cache\|clear_cache" analysis_v2/factor_batch` 归零；释放内存只需一个 `PanelLoader.release()` 调用。

**工作量**：1-2 周（与议题一 P1-4/P2-1 是同一批工作，不重复计）。

## 2.4 pipeline.py 瘦身（纯移动，不改行为）

1,979 行、40+ 函数，编排/计算/写盘/审计/回填五种职责混一个文件，phase 级单测无从下手。

**拆法**（按既有阶段边界，git mv 保历史）：

| 新文件 | 内容 | 目标行数 |
|--------|------|---------:|
| `pipeline.py`（保留） | `run()` + phase 调度 + `_PipelineCtx` | <400 |
| `_phase_compute.py` | `_phase2_individual` / `_phase2_multi_date` / `_phase_raw` | ~600 |
| `_phase_write.py` | `_write_*` / `_merge_results` / `_phase4_normalize_write` / `_phase6_backfill` | ~700 |
| `_audit.py` | `_write_audit_log` / `_detect_nan_columns` / `_log_memory` | ~150 |

每个 phase 函数收敛为纯函数签名（输入 ctx，返回统计 dataclass），这样议题一的每项改动才能配上 phase 级单测。

## 2.5 到期清理 + 防回退契约

- **shim 清理**：17 个带 DeprecationWarning 的文件（`factor_batch/_group_rolling.py`、`_panel_context.py`、`_data_loaders.py`、`cross_sectional.py`、`ml/v2/v3/v4/__init__.py`、顶层 `calibration.py` 等，完整清单见附录），多数注明"保留一个迭代"。列删除清单进本迭代收尾任务，删前各跑一次消费者 grep。
- **tach 落地**：`tach` 已在 dev-dependencies 却从未启用。把 CLAUDE.md 的分层图写成 `tach.toml`（core/data → indicators → factors/evaluation → backtesting/signals/timing → cli/ml/mining/scoring），进 CI。落地后删除三个内容重叠的手写架构测试（`test_architecture_cleanup.py` / `_comprehensive.py` / `_verification.py`，保留 `test_architecture.py` 中 tach 表达不了的语义断言）。
- **顺带修**：`factors/defense_panel_base.py:29-30` 默认参数硬编码了 `start_date="2025-09-01", end_date="2026-06-30"` 且从 factors 反向 import `evaluation.statistics.fast_batch_evaluator`——改为必传参数 + 数据加载走 PanelLoader。

## 2.6 包边界：产物与实验出包

| 问题 | 现状 | 处置 |
|------|------|------|
| `analysis_v2/output/` | **13MB 研究产物、39 个文件被 git 跟踪且在包内**（`output/research/{baseline,june,final,...}` 的 csv/json） | 迁 `data_cache/temp/reports/` 或删过期项；`.gitignore` 兜底；包内加 CI 检查禁止 csv/json/md 产物 |
| `analysis_v2/plugins/` | 16 个编号实验目录（01_time_series…10_meta_learning） | 有消费者的收编为正式模块；纯实验移仓库顶层 `experiments/`（不随包分发） |
| 测试双树 | 顶层 `tests/`（267 文件）与 `analysis_v2/tests/`、`ml/v2|v3` 包内 25 个 test 文件并存 | 统一到顶层 `tests/`；包内只留 conftest（逐个评估） |

## 2.7 顶层包合并（最后做）

22 个顶层子包 → ~15：`attribution`(64K)→`evaluation`；`failure_kb`→`evaluation` 或 docs；`integrations`(20K)→`data`。收益是认知负担不是性能，排在所有事之后。

---

# 议题三：代码成熟度评估与提升

## 3.1 本次新增的三个硬实证

1. **测试套件当前是坏的**：本分支 `pytest tests/ --collect-only` 收集出 7,583 个用例，但 `tests/indicators/kernels/test_group_rolling_fixes.py` 在收集阶段 `ImportError: cannot import name '_shift'`——kernels 迁移（cleanup plan P1）把私有符号改名/删除后**没有跑全量测试就合入**，而且这个错误会**中断整个 pytest 运行**（collection error 默认打断）。任何人现在跑 `pytest -v` 得到的不是红灯，是直接没法跑。
2. **功能性改动藏在无关提交里**：`factors/base.py` 的面板缓存（议题一根因 D）由提交 `e4749ce`（信息就俩字母 `dr`）引入、`8081782`（信息 `feat(evaluation): add PBO gate`）修改。近 15 条提交里有 **7 条重复的 "feat(evaluation): add PBO gate"**。后果：出问题无法 bisect，review 时看提交信息完全不知道 factors 层被动了。
3. **CI 配置失效**：`.github/workflows/ci.yml` 矩阵测 Python 3.8/3.9/3.10/3.11，而 `pyproject.toml` 要求 `>=3.10`——3.8/3.9 两个 job 必然失败或装不上包。结合第 1 条（坏测试合入了主线分支），说明 **CI 的红绿灯已经没人看了**，这是所有质量问题的总闸。

## 3.2 分维度评分（1-5，附证据）

| 维度 | 分 | 好的证据 | 扣分证据 |
|------|:--:|---------|---------|
| 架构治理 | **3.5** | 分层有文档有图；ADR/design docs 25+ 篇且带实施状态跟踪；shim + DeprecationWarning 退役纪律成型；cleanup plan 逐项打勾 | 契约靠手写测试，tach 装了没用；流式写盘设计归档未实施 |
| 测试 | **2.5** | 7,583 个用例、golden/contract/regression 分类齐全、hypothesis 已引入 | **套件当前收集即中断**；双测试树；pipeline 写盘路径无 phase 级单测；无内存/性能回归 |
| CI/CD | **1.5** | 有 CI、有 coverage 上传 | 矩阵版本失效；coverage 无门槛；坏测试能进主线 = 红绿灯失效 |
| 类型/静态 | **2.5** | ruff 统一；mypy 配置存在 | `[[overrides]] module="analysis_v2.*"` 把 `disallow_untyped_defs` 等全关——名义 strict 实际豁免 |
| 工程卫生 | **2** | scripts 治理规范、数据目录规范都写了 | 产物入包 13MB；实验目录入包；提交信息 `dr`/`er`/7 连重复；功能改动混在无关提交 |
| 可观测/运维 | **3** | phase 计时、peak_memory_mb、审计日志齐全 | 只记录不防御（无内存准入）；关键 warning（填零回退）淹没在日志里 |
| 领域正确性 | **3.5** | PIT 意识、FDR/DSR/PBO 闸门在建、EvalProtocol 冻结设计超出一般研究代码 | 根因 D 这类"缓存键少一维"问题正是此类代码库最致命的静默数据错误 |

**综合 ≈ 2.5**：架构自觉性（会写方案、会立规范）明显高于工程执行力（方案归档不实施、规范立了不执行、红灯亮了不看）。**这个 gap 本身就是最大的成熟度问题**——不缺认知，缺闭环。

## 3.3 提升路径：棘轮制（只紧不松），不搞运动

**通俗解释"棘轮"**：每项质量指标一旦达到某水平，就用 CI 把它锁死在那里，只允许变好不允许变差。不追求一步到位，追求**不回退**。

| 时间 | 动作 | 锁死方式 |
|------|------|---------|
| 立即（1 天内） | 修 `test_group_rolling_fixes.py` 的 import（或删该测试若 `_shift` 确已无等价物）；修 CI 矩阵为 3.10/3.11/3.12 | CI 必须全绿才能合 |
| 立即 | coverage 以当前实测值设 `fail_under` | 只升不降 |
| 1-2 周 | tach 契约进 CI（§2.5）；commitlint/pre-commit 强制 conventional commits（规范在 `db43a17` 已立，缺执行器）；产物出包 + 包内产物文件 CI 检查 | 违规 = CI 挂 |
| 1-2 月 | mypy 按模块棘轮：从 `core/`、`factor_batch/` 开始逐模块摘 override 豁免（每周 1-2 个模块，摘完的模块进 strict 名单锁死）；补 `factor_batch` 写盘路径 phase 级单测；内存冒烟进 CI | strict 名单只增不减 |
| 持续 | 所有 design doc 强制"实施状态"字段，季度盘点归档未实施项（本次流式写盘就是教训） | 文档模板 + 盘点例会 |

---

# 议题四：ml 包重构

## 4.0 现状（通俗版）

ml 包 69k 行，相当于主包的 1/5。它经历了 v2 → v3 → v4 → platform 四代，每代都是**整包复制再改**，旧代没删。好比一家店装修了四次，前三次的货架都还堆在店里，新店员分不清哪个货架是现役的。

方向其实**已经定了**：`ml/__init__.py` 明确写着 platform 是新主干、v2/v3/v4 全部 DEPRECATED。缺的不是决策，是**执行迁移和删除**。

## 4.1 关键调研结论（本次新增）

1. **外部血缘比想象的还小**：包外真正 import ml 的只有 2 个文件——`cli_commands/alpha_lab.py`（已经全用 platform，零迁移成本）和 `cli_commands/research.py`（用顶层遗留的 `ml/train_lightgbm.py` 一处）。**重构基本不会伤到包外任何人。**
2. **最担心的分叉其实很轻**：`v2/preprocessing/factor_preprocessor.py`（997 行）与 `platform/ml/preprocessing/factor_preprocessor.py`（989 行）实测 diff 仅 **21 行且基本是 docstring**——不是真分叉，是 vendored 拷贝 + 注释改写。合并半天可完成。
3. **完全相同的重复**：`v2/evaluation/metrics.py` ≡ `platform/evaluators/v2_metrics.py`（diff 为空，847 行 ×2）。
4. **v2 子模块行数分布**（决定 fate matrix 的依据）：

| v2 子模块 | 行数 | 判断 |
|-----------|-----:|------|
| research/ | **8,875** | 一次性研究脚本（策略对比、stable_strategy_search 等），产出已固化在报告里 → **删** |
| preprocessing/ | 3,139 | canonical 资产但 platform 已有拷贝 → **合并后删 v2 侧** |
| data/ | 2,931 | `pit_panel.py` 1,532 行是全库 PIT 面板的事实标准 → **迁 platform/data** |
| synthesis/ | 1,796 | 评估后决定迁或删 |
| rule_library/ | 1,562 | 同上 |
| validation/ | 1,516 | `walk_forward.py` 818 行被冻结基线计划点名复用 → **迁** |
| optimization/ | 1,326 | 与 `backtesting/portfolio` 职责重叠 → 对比后择一 |
| evaluation/ | 1,240 | metrics 全等重复 → **删 v2 侧** |
| data_download/ | 1,099 | 与顶层 `data_download/` 包职责重复 → **删** |
| live/ | 1,037 | 与 v3/live 平行实现（564/565 行 predictor）→ 择一迁，另一删 |
| family/ portfolio/ results/ tests/ | ~2,800 | tests 迁顶层；其余逐个评估 |

## 4.2 四阶段方案

**Phase 0 冻结与盘点（本周，0.5 天）**
1. v2/v3/v4 feature freeze：在各 `__init__.py` 的 DeprecationWarning 里写明"只修 bug，截止 2026-08 迭代删除"；
2. 把 4.1 的表格补全 v3/v4 侧（v3 重点：`factors/event_features.py` 647 行疑似 canonical；`pipelines/rolling_backtest.py` 666 行），产出正式 fate matrix 存 `docs/plans/`。

**Phase 1 消灭重复（1 周内，独立可做，收益立现）**
1. 删 `v2/evaluation/metrics.py`（847 行），v2 内部 import 改指 platform（内容全等，**零风险**）；
2. 合并 factor_preprocessor 的 21 行 docstring 差异到 platform 版，`v2/preprocessing/` 留一行 re-export shim；
3. `research.py` CLI 的 `train_lightgbm` 调用改指 platform 等价入口（若无等价物，把 `ml/train_lightgbm.py` 收编进 platform/ml）。

**Phase 2 资产迁移 + 消费者切换（2-4 周）**
1. 按 fate matrix `git mv` canonical 资产：`pit_panel` → `platform/data/`、`walk_forward` → `platform/evaluators/`（或 evaluation 包，与冻结基线计划协调——它点名要复用 `backtesting/walk_forward.py`，先确认两个 walk_forward 的关系，避免三份）；
2. v2/v3 全部入口变 shim；
3. 包内 25 个 test 文件迁 `tests/ml_platform/`（目录已存在）；
4. `v2/research/` 8,875 行直接删（git 历史可找回）。

**Phase 3 删代际（一个迭代 shim 缓冲后）**
- 删 `v2/`、`v3/`、`shared/`；`v4/`（3,934 行）按 fate matrix 结论并入 platform/scenarios 或删。
- **目标：ml 包 69k → ≤30k 行**，其中 platform 是唯一入口。

**防复发纪律（建议写 ADR）**：版本演进只允许发生在 platform 的组件/协议层（registry + protocols 就是为此设计的），**禁止再整包复制开 v5**。评估口径统一走 `evaluation/unified.py::UnifiedEvaluator`，ml 不自建评估器（`bridge_backtest.py` 桥接模式保留）。

---

# 议题五：下一步优先级

## 5.1 排序

| 优先级 | 事项 | 为什么排这里 | 工作量 |
|:------:|------|-------------|:------:|
| **P0** | ① 验证根因 D 疑似正确性 bug（1.1-D repro）② 修坏掉的测试套件（`_shift` import）③ 修 CI 矩阵 + coverage 底线 ④ 内存止血四件套（P0-1~4） | ①可能意味着**已产出的回填数据是错的**——比 OOM 严重一个量级，必须最先知道答案；②③是一切后续改动的"红绿灯"，不修则所有验收无从谈起；④解生产阻塞 | 3-4 天 |
| **P1** | 继续完成 `plan_20260702_freeze_baseline` Part A（EvalProtocol 冻结 + 锁定测试；PBO gate 已在收尾） | 仓库自己的战略判断是对的：先有可信的"真假判定"，再谈其他。这条主线不因本方案中断 | 进行中 |
| **P1.5** | 内存 P1 五件套（流式写盘、float32、缓存可清理、SessionDataSource 大表化、提前释放） | 让全市场全历史回填成为日常操作，直接支撑 P1 的大规模评估需求 | 1-2 周 |
| **P2** | ml Phase 0-1（冻结 + fate matrix + 删全等重复 + 合并 21 行分叉） | 血缘小、风险低、立减 ~10k 行；分叉虽轻但拖着会真分叉 | 1 周 |
| **P3** | 框架化简 §2.1-2.6（死代码删除、引擎唯一化、缓存层收敛、pipeline 拆分、shim 清理、产物出包） | 重要不紧急；其中缓存层收敛与内存 P2 是同一批工作 | 2-4 周 |
| **P4** | ml Phase 2-3、顶层包合并、mypy 棘轮推进 | 收尾与持续项 | 持续 |

## 5.2 为什么是这个顺序（三条原则）

1. **数据正确性 > 可用性 > 效率 > 整洁**。根因 D 若实锤，历史回填的部分因子值可能是错的——这会污染下游所有评估和回测结论，所以验证排在绝对第一；OOM（可用性）第二；重构（整洁）最后。
2. **先修红绿灯，再开车**。测试套件和 CI 是所有改动的验收工具，工具本身是坏的，任何"改完测试通过"的声明都无意义。
3. **每项工作合入即上锁**（棘轮）。清理完的地方立刻用 CI 锁住（tach、coverage、protocol freeze、内存冒烟），否则 git 历史已经证明会有第二轮、第三轮清理——本仓库的 cleanup plan 已经是第二轮了。

## 5.3 四周里程碑（逐周验收）

```
W1  P0 全部落地
    → 验收：根因 D 有结论（+ 若实锤：受影响数据批次清单与重算计划）
           pytest tests/ 可完整跑通、CI 三版本全绿
           全市场增量跑 peak_memory_mb ↓40%，内存基线报告入库
W2  流式写盘 + backfill 分批合入；EvalProtocol 冻结测试合入
    → 验收：financial 组单组峰值 ↓60%；改协议任意数值 = CI 挂
W3  float32 + golden 容差评审；ml Phase 0-1
    → 验收：中间量内存减半且 golden 通过（rtol 1e-5）
           ml 无同名双实现，v2/research 8,875 行删除
W4  SessionDataSource 大表化 + 提前释放；tach 进 CI；shim 到期清单执行；死代码三件删除
    → 验收：Stage 2 基数 ↓GB 级；分层违规 = CI 挂；phase2_cache/panel_store/batch_compute 出库
```

---

# 附录：证据索引

| # | 主题 | 位置 / 命令 |
|---|------|------------|
| 1 | 文件组并发无准入 | `factor_batch/pipeline.py:673-717`；对照 `docs/design/pipeline-perf-optimization-plan.md` §9.1 缓解措施第 3 条 |
| 2 | accumulated 攒齐再写 | `pipeline.py:771-844`；设计文档 `docs/archive/pipeline-memory-streaming-write-design.md`（未实施） |
| 3 | backfill 整组一批 | `pipeline.py:743-744` |
| 4 | PanelContext float64 + 无界缓存 | `factors/_panel_ctx.py:148`（dtype=float64）、`:312-318`（_lazy）；41 处 `_lazy(` 调用 |
| 5 | **面板缓存键缺日期（疑似 bug）** | `factors/base.py:1229`（`cache_key = tuple(sorted(symbols))`）、`:733`（size=4）；全库无失效调用；引入提交 `e4749ce`("dr")、修改提交 `8081782`("feat(evaluation): add PBO gate") |
| 6 | 面板构建 3-4 份拷贝 | `factors/base.py:1130-1198`（get_stock_daily dict → parts → concat → sort_values） |
| 7 | SessionDataSource 逐 symbol 小表 | `data/session_cache.py:385-441`；释放摸私有属性 `pipeline.py:70-99` |
| 8 | float32 仅在出口 | `factor_batch/panel_store.py:134,150`、`panel_utils.py:1650` |
| 9 | 死代码 | `phase2_cache.py`（0 消费者）、`panel_store.py`（仅 __init__ 再导出）、`batch_compute.py`（仅 `evaluation/statistics/factor_comparison/commercial_compare.py`） |
| 10 | 测试套件坏 | `pytest tests/ --collect-only` → `ImportError: cannot import name '_shift' from analysis_v2.indicators.kernels.group_rolling`（7,583 collected, 1 error, Interrupted） |
| 11 | CI 矩阵失效 | `.github/workflows/ci.yml`（3.8/3.9）vs `pyproject.toml` `requires-python>=3.10` |
| 12 | mypy 豁免 | `pyproject.toml:197-200` |
| 13 | 产物入包 | `analysis_v2/output/research/` 13MB、39 个 git tracked 文件 |
| 14 | ml 全等/轻分叉重复 | `diff v2/evaluation/metrics.py platform/evaluators/v2_metrics.py` = 空；factor_preprocessor diff = 21 行 |
| 15 | ml 外部血缘 | 仅 `cli_commands/alpha_lab.py`（已用 platform）、`cli_commands/research.py:2026`（train_lightgbm） |
| 16 | 硬编码日期 + 层内反向依赖 | `factors/defense_panel_base.py:29-30, 41-43` |
| 17 | shim 清单（17 文件） | `calibration.py`、`calibration_drift.py`、`thresholds.py`、`core/logging_config.py`、`core/store/parquet.py`、`factor_batch/{_cross_sectional_kernels,_data_loaders,_financial_ops,_group_rolling,_panel_context,_pipeline_io,cross_sectional}.py`、`ml/utils.py`、`ml/{v2,v3,v4}/__init__.py`、`timing_engine/cli.py` |
