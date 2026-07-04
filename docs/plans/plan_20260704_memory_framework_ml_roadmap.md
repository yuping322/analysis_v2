# 方案：因子计算内存治理 · 框架化简 · 成熟度提升 · ml 重构 · 下一步优先级

> **状态**: 活跃 | **类别**: 计划 | **更新**: 2026-07-04
> 范围：只做方案，不改代码。所有问题定位均经 grep/阅读源码核实，附文件行号。
> 配套阅读：`docs/design/architecture_cleanup_plan_20260702.md`、
> `docs/design/pipeline-perf-optimization-plan.md`（§9 内存风险）、
> `docs/archive/pipeline-memory-streaming-write-design.md`（未落地）、
> `docs/plans/alpha_engineering_roadmap_20260630.md`、`docs/plans/plan_20260702_freeze_baseline.md`

---

## 0. 一页摘要

| 议题 | 结论 |
|------|------|
| 1. 爆内存 | 不是单点 bug，是 **5 个乘数叠加**：文件组并发 × 攒齐再写 × PanelContext 无上限 float64 缓存 × 跨调用 ctx 缓存×4 × SessionDataSource 全市场逐 symbol 缓存。修复分 P0 止血（1-2 天）/ P1 结构降峰（1-2 周）/ P2 架构收敛 |
| 2. 框架化简 | 六件事：因子执行引擎唯一化、数据缓存层 6→1、pipeline.py 瘦身、shim 到期清理 + tach 契约、产物/实验目录出包、顶层包 22→~15。因子实现本身（92 个 factors/*.py、panel_utils 内核）**不动** |
| 3. 成熟度 | 综合 ~2.5/5："研究型代码库向平台过渡中"。架构自觉性高（ADR/design docs/shim 纪律），但 CI 矩阵配置失效、mypy 名义 strict 实际豁免、产物混入包内、提交历史噪声大。提升走"棘轮"路线，不搞运动式重写 |
| 4. ml 重构 | 69k 行 = platform(19k, 新主干) + v2(28k) + v3(15k) + v4(4k) + shared，四代并存已有明确 deprecation 声明但迁移未执行。方案：冻结 → 资产盘点（fate matrix）→ 抽取 canonical 资产入 platform → 删代际。目标 ≤ 30k 行 |
| 5. 下一步 | **P0 = 内存治理**（生产阻塞，因子算不出来一切下游都停）+ CI 矩阵修复（半天）。P1 = 完成已在进行的冻结评估基线（plan_20260702）。P2 = ml 收敛 Phase 0-1。P3 = 框架化简尾巴。顺序不建议反转 |

代码库体量参考：主包 1,026 个 py 文件 / 35 万行，tests 267 文件 / 8.8 万行，注册因子 1,293 个。

---

## 1. 议题一：因子计算爆内存

### 1.1 根因分析（按贡献大小排序，全部有代码证据）

内存峰值不是某一处泄漏，而是下面几项**相乘**的结果。docs/design/pipeline-perf-optimization-plan.md §9 当时就把"文件组并发"标为最高风险并列了 4 条必须的缓解措施，但其中"内存守护（启动前估算、超阈值拒绝并发）"**没有实现**——现状只有事后的 `_log_memory()` 记录。

#### 根因 A：文件组并发 × 每组独立峰值（乘数 2-4×）

`factor_batch/pipeline.py:676` 起，fast 文件组用 `ThreadPoolExecutor(max_workers=min(len(fast_items), config.workers))` 并行。每个组各自走 `_phase2_multi_date` → 各自构建 PanelContext、各自持有 `accumulated` 字典。§9.1 的估算（单组 ~370MB，3 组并发 >1.1GB）是在 SessionDataSource ~2GB 基数之上的**增量**。没有准入控制：组数多、机器内存小时必然击穿。

#### 根因 B：攒齐再写（`accumulated` 字典）+ backfill 整组一批

`pipeline.py:771-844`：每个 chunk 内所有 sub-batch 的结果 `accumulated.update(res)` 攒齐后才 `_write_multi_date_slices` 一次写盘。`docs/archive/pipeline-memory-streaming-write-design.md` 已把问题和"边算边写"方案写清楚，但**归档了没实施**。更糟的是 backfill 模式下 `pipeline.py:743-744`：

```python
if backfill:
    factor_batch_size = len(fg_factors)   # 慢组（如 financial ~200 因子）一次算全部
```

分批降峰机制在最需要它的慢组上被这个特例整个绕开了。

#### 根因 C：PanelContext 中间量缓存无上限、全 float64

`factors/_panel_ctx.py`：
- `_col_or_zeros(col, dtype=np.float64)`（:148）——基础列 float64；
- `_lazy()`（:312-318）——`ma/ema/macd/kdj/rsi/boll/atr/...` 每个派生量进 `self._cache`，**只进不出**。

量级：全市场 ~5,400 symbols × (lookback 250 + chunk 100) ≈ 190 万行，每个 float64 数组 ≈ 15MB。一个技术面因子组跑下来缓存几十个键，单个 PanelContext 轻松到 **GB 级**。而最终存储层（`factor_batch/panel_store.py:134,150`、`panel_utils.py:1650`）都已是 float32——中间算子用 float64 的精度在产出端根本没被保留。

#### 根因 D：FactorRegistry 跨调用缓存 4 个 PanelContext

`factors/base.py:730-733`：`_panel_ctx_cache`，`_MAX_PANEL_CTX_CACHE_SIZE = 4`。每个被缓存的 ctx 持有 panel DataFrame + 根因 C 的全部派生缓存。4 个 GB 级对象常驻，再叠加根因 A 的并发。

#### 根因 E：SessionDataSource 全市场逐 symbol DataFrame 字典

`data/session_cache.py:385-441`（`_preload_daily`）：按 symbol × adjust 拆成 5,000+ 个小 DataFrame 存 `self._daily[sym][adj]`，每个带独立 DatetimeIndex 和列结构。问题：
1. pandas 对象开销和内存碎片按 DataFrame 个数放大（deep memory 远超数据本身，档案文档估算此缓存 ~2GB）；
2. 之后构建 panel 时又 concat 一份，数据在内存里**至少两份**；
3. `_try_release_session_caches()` 要等到 post 阶段之后才调（`pipeline.py:364-367`），整个 Stage 2 全程压舱。

#### 根因 F（放大器）：线程池 + gc.collect 撒胡椒面 ≠ 归还 OS

pipeline 里 10+ 处 `gc.collect()`。CPython + glibc 下，长驻线程池里反复分配/释放大数组造成 arena 碎片化，RSS 只涨不跌——`gc.collect()` 回收了 Python 对象，OS 层面的内存并没有还回去。这是"每个阶段都释放了，总 RSS 还是爆"观感的直接来源。

### 1.2 修复方案

原则：**先测量、再止血、后结构化**。每一步都有独立验收标准，且用 `tests/golden` 数值对比保证因子结果不变。

#### P0 止血（1-2 天，纯参数/小改动，无行为风险）

| # | 措施 | 位置 | 预期收益 |
|---|------|------|----------|
| P0-1 | **内存准入护栏**：派发每个文件组前用 psutil 检查进程 RSS / 系统可用内存，超过阈值（如可用 <25%）就不再并发派发、退化为串行；启动时按 `symbols × dates × 预计列数 × 8B × workers` 打印预算估算 | `_phase2_individual` 派发循环 | 把 OOM 变成"变慢"，兜底 |
| P0-2 | fast 组并发默认 ≤ 2（当前默认跟随 `config.workers`），CLI 文档注明内存换时间的关系 | `pipeline.py:676` | 峰值 ÷(workers/2) |
| P0-3 | 删除 backfill 整组一批特例，慢组同样按 `factor_batch_size` 分批（批间 ffill 续算，行为等价） | `pipeline.py:743-744` | 慢组峰值 ÷(组因子数/15) |
| P0-4 | `_MAX_PANEL_CTX_CACHE_SIZE` 4 → 1 | `base.py:733` | 最多省 3 个 GB 级 ctx |
| P0-5 | 建立**内存基线**：固定样本（500 symbols × 1 年）跑一遍，记录各 phase 的 `_log_memory` 输出存入 `docs/reference/`，作为后续每项改动的对照 | 运维动作 | 后续改动可量化 |

验收：全市场日常增量跑 `peak_memory_mb`（`BatchResult` 已记录）下降 ≥40%，因子 parquet 与基线逐列 allclose。

#### P1 结构性降峰（1-2 周）

| # | 措施 | 说明 | 预期收益 |
|---|------|------|----------|
| P1-1 | **落地流式写盘**：实施 `docs/archive/pipeline-memory-streaming-write-design.md`——sub-batch 算完即写，合并用已有的 `_write_factors_merge` 路径，删掉 `accumulated` | 崩溃恢复也顺带改善（半成品可保留） | 单组常驻 = 1 个 sub-batch 而非全组 |
| P1-2 | **float32 统一策略**：`PanelContext._col_or_zeros` 及 `_lazy` 派生量全部 float32（价格列如需精度可保留 float64 白名单）。最终存储本来就是 float32，数值影响限于中间舍入 | 需要 golden 对比 + 容差评审（rtol 1e-6 级别） | 中间量内存直接 **减半** |
| P1-3 | **PanelContext 缓存逐出**：`_cache` 加按字节数的上限（如 512MB，LRU），或者更简单——`compute_factors_batch` 每个 sub-batch 结束后 `ctx.clear_derived()`（保留 OHLCV 基础列，派生量重算） | 派生量算得快（numba 内核），重算换内存合算 | 单 ctx 上限可控 |
| P1-4 | **SessionDataSource 存储结构改造**：`_daily` 从 `dict[symbol][adj] -> DataFrame` 改为每个 adjust 一张大表（symbol 列用 category），`get_daily` 用索引切片返回视图/浅拷贝 | 消灭 5,000 个小 DataFrame 的对象开销与碎片 | 缓存本体预计 -50% 以上 |
| P1-5 | daily 缓存**提前释放**：panel 构建完成即调 `release_daily_caches()`（现在有此接口但在流程里调用太晚） | 需梳理 post 阶段是否还回读 daily | Stage 2 中后段基数 -GB 级 |

#### P2 架构级（并入议题二的框架化简，2-4 周）

1. **单一数据平面**：每个 chunk 从 parquet 经 DuckDB **只投影所需列**构建一次只读 panel，所有文件组共享（现在每组自建自己的 panel/ctx）。这是根因 A/C/D/E 的总答案：数据在内存中只有一份。
2. **进程隔离选项**：`--isolate-groups` 把每个文件组放到子进程跑（spawn），结束后 OS 整体回收，根治根因 F 的碎片问题。对慢组/超大历史回填特别有效。
3. **内存回归测试**：`tests/perf/` 加冒烟用例——固定小样本跑 pipeline，断言 `BatchResult.peak_memory_mb < 阈值`，防止回退。

### 1.3 不建议做的

- 不建议上 Dask/Ray/Polars 全家桶：问题是自建缓存层叠加，不是计算框架能力不足；引入新框架只会把 6 层缓存变成 7 层。
- 不建议继续加 `gc.collect()`：已证明无效（根因 F）。

---

## 2. 议题二：框架化简（不动因子实现）

前提共识：`factors/*.py` 里 92 个因子文件、`panel_utils.py` 的 numba 内核、1,293 个注册因子——这些是**业务资产**，多不是问题，不化简。要化简的是围绕它们的**执行框架、数据通道、包边界**。architecture_cleanup_plan_20260702 的 P1-P5 已完成大半，以下是它没覆盖或没收尾的部分。

### 2.1 因子执行引擎唯一化（收益最大）

现状有**两代批量执行路径**并存：

| 路径 | 位置 | 状态 |
|------|------|------|
| 新引擎 | `factor_batch/` + `PanelContext` 向量化 | 主力，CLAUDE.md 认定 |
| 旧路径 | `factors/batch_compute.py`（1,279 行：`compute_ma/compute_rsi/...` 逐 symbol groupby + `_apply_per_symbol` 自带线程池） | 与 panel_utils 内核功能重复 |

做法：
1. `batch_compute.py` 文件头标注 internal/deprecated，指向 PanelContext 等价物；
2. 盘点其消费方（预计主要是旧 CLI 与 signals 的零散调用），逐个改到新引擎或确认走 `--skip-batch` 调试路径；
3. 一个迭代后删除重复的 `compute_*` 函数，只保留新引擎没有等价物的部分（如有）。

验收：`grep -rn "from analysis_v2.factors.batch_compute" analysis_v2 | grep -v tests` 归零。

### 2.2 数据缓存层收敛 6 → 1

现状同一份行情在这些层各有缓存/副本：`SessionDataSource`、`StoreManager DataCache`、`core/fin_cache`、`factor_batch/phase2_cache`、`factor_batch/panel_store`、`duckdb_parquet` 共享连接。`_try_release_session_caches()`（`pipeline.py:70-99`）要逐层摸 private 属性去清缓存，本身就是层数失控的证据。

做法：定义唯一的 `PanelLoader` 接口（`load(columns, symbols, date_range) -> DataFrame`，DuckDB 投影下推），缓存策略只在这一处；其余各层降级为无缓存的纯 IO 或直接删除。这与议题一 P2-1 是同一件事，做一次收两份钱。

### 2.3 pipeline.py 瘦身

1,979 行、40+ 函数、编排/计算/写盘/审计/回填混在一个文件。做法：按已有阶段边界拆为 `orchestrate.py`（run + phase 调度，目标 <400 行）/ `write.py`（`_write_*`、`_merge_*`、normalize）/ `audit.py`（审计与 NaN 检测）。每个 phase 收敛为纯函数签名（输入 ctx，返回产物路径 + 统计），phase 级单测才写得动。纯移动，不改行为。

### 2.4 到期清理 + 防回退契约

- 17 个文件带 DeprecationWarning shim、33 个文件含 shim/deprecated 标记，多数注明"保留一个迭代"。列清单、定删除日，本迭代末统一删。
- 分层契约用 **tach**（已在 dev-dependencies 里，未启用）落地：`core/data → indicators/factors/evaluation → backtesting/... → cli/ml/mining` 单向依赖写成配置，进 CI。落地后可删掉 `tests/test_architecture_cleanup.py`、`..._comprehensive.py`、`..._verification.py` 三个内容重叠的手写架构测试（保留 `test_architecture.py` 里 tach 覆盖不到的语义断言）。

### 2.5 包边界：产物与实验出包

- `analysis_v2/output/`：**13MB 研究产物、39 个文件被 git 跟踪且在包内**。迁至 `data_cache/temp/reports/`（历史产物）或直接删除过期项，`.gitignore` 兜底。包内不应有产物（evaluation 的同类问题主干已修，这里是漏网）。
- `analysis_v2/plugins/`：16 个编号实验目录（01_time_series … 10_meta_learning）。有消费者的收编为正式模块，纯实验的移到仓库顶层 `experiments/`（不随包分发）。
- 测试树合并：`analysis_v2/tests/` 与顶层 `tests/` 并存，`ml/v2/`、`ml/v3/` 里还有 25 个包内 test 文件。统一到顶层 `tests/`，包内不留测试（conftest 例外单独评估）。

### 2.6 顶层包合并（低优先级，做完上面再说）

22 个顶层子包偏多：`attribution`（64K）→ 并入 `evaluation`；`failure_kb` → 并入 `evaluation` 或降为 docs；`integrations`（20K）→ 并入 `data`。目标 ~15 个。此项收益是认知负担，不是内存/性能，排最后。

---

## 3. 议题三：代码成熟度评估与提升

### 3.1 分维度评分（1-5）

| 维度 | 分 | 证据 |
|------|:--:|------|
| 架构治理 | **3.5** | 分层清晰有文档、ADR/design docs 20+ 篇、cleanup plan 有实施状态跟踪、shim + DeprecationWarning 的退役纪律成型。扣分：契约靠手写测试，tach 未启用 |
| 测试 | **3** | 267 个测试文件 / 8.8 万行（约主包 25%），有 golden/contract/regression 分类。扣分：双测试树、包内测试、pipeline/写盘路径缺 phase 级单测、无内存/性能回归测试 |
| CI/CD | **2** | 有 CI，但**矩阵配置失效**：`ci.yml` 测 Python 3.8/3.9，而 `requires-python >= 3.10`——这两个 job 必然装包失败或测非目标版本，说明 CI 结果没被认真看。coverage 上传了但无门槛 |
| 类型/静态检查 | **2.5** | 名义 strict，实际 `[[tool.mypy.overrides]] module = "analysis_v2.*"` 把 `disallow_untyped_defs` 等全关了——主包基本处于"能过就行"。ruff 已统一 |
| 工程卫生 | **2** | 产物入包（13MB）、实验目录入包、提交历史近 10 条重复 "feat(evaluation): add PBO gate"（无法 bisect；db43a17 已立提交规范但未生效） |
| 可观测/运维 | **3** | phase 计时、peak_memory_mb、审计日志（TEMP_AUDIT_DIR）都有。扣分：内存只记录不防御（议题一） |
| 领域正确性护栏 | **3.5** | PIT 意识（pit_panel）、FDR/DSR/PBO 闸门在建、EvalProtocol 冻结 + 锁定测试的设计是超出一般研究代码的 |

**综合 ≈ 2.5-3：典型的"研究速度优先、正在补平台化欠账"阶段。** 架构自觉性明显高于工程执行力——方案文档质量很高，但落地常留尾巴（流式写盘设计归档未实施、tach 装了没用、提交规范立了没守）。

### 3.2 提升路径：棘轮制，不搞运动

原则：每项改进做成**只紧不松的棘轮**（ratchet），进 CI 就不许回退；不安排"质量专项月"。

1. **立即（半天）**：修 `ci.yml` 矩阵为 3.10/3.11/3.12；给 coverage 设当前值为底线（fail_under = 现值），此后只升不降。
2. **短期（1-2 周）**：tach 分层契约进 CI（§2.4）；commit 规范用 commitlint/pre-commit 强制（规范已有，缺执行器）；产物出包（§2.5）。
3. **中期（1-2 月）**：mypy 按模块棘轮——从 `core/`、`factor_batch/` 开始逐模块摘掉 override 豁免，每周 1-2 个模块；phase 级单测补 `factor_batch/write` 路径；内存回归冒烟（§1.2 P2-3）。
4. **持续**：设计文档加"实施状态"字段并在收尾时回填（cleanup plan 已这么做，推广到所有 design docs——避免再出现归档未实施的设计被遗忘）。

---

## 4. 议题四：ml 包重构

### 4.1 现状

69k 行，四代并存，方向其实已定（`ml/__init__.py` 明确声明 platform 为新主干、v2/v3/v4 DEPRECATED），**缺的是执行**：

| 子包 | 行数 | 状态 | 问题 |
|------|-----:|------|------|
| `platform/` | 19,283 | 新主干（组件化框架，README/ROADMAP 齐全） | 能力还没完全覆盖 v2/v3 |
| `v2/` | 28,397 | deprecated | 最大代际；`data/pit_panel.py`(1,532 行)、`validation/walk_forward.py`(818 行)、preprocessing 等**事实上的 canonical 资产还在这里**；混有 data_download/live/research 等异质职责；包内 test 文件 10+ |
| `v3/` | 15,169 | deprecated | 日度 ML 策略；live/predictor 与 v2 近乎平行实现（各 564/565 行） |
| `v4/` | 3,934 | deprecated | 最小，策略整合 |
| `shared/` | 667 | 待迁移即删 | downloader |
| 重复对 | — | — | `v2/evaluation/metrics.py` ≡ `platform/evaluators/v2_metrics.py`（diff 确认**完全相同**）；`v2/preprocessing/factor_preprocessor.py` 与 `platform/ml/preprocessing/factor_preprocessor.py`（997 vs 989 行，已分叉——最危险的一种重复：两边都在被"顺手修"） |

好消息：包外消费者只有 3 个文件（`cli_commands/alpha_lab.py`、`mine.py`、`research.py`），血缘面很小，重构是安全的。

### 4.2 重构方案（四阶段）

**Phase 0 冻结与盘点（本周可做）**
1. v2/v3/v4 宣布 feature freeze：只修 bug 不加功能（在各 `__init__.py` 的 DeprecationWarning 里注明截止迭代）。
2. 产出 **fate matrix**：v2/v3/v4 每个子模块标注 `迁移(platform)` / `原地引用(暂留)` / `删除(死代码)`，附包内外消费者清单。预判：
   - 迁移：`v2/data/pit_panel`、`v2/validation/walk_forward`、`v2/preprocessing`（与 platform 分叉版本三方合并）、`v3/factors/event_features`、`shared/downloader`；
   - 删除：`v2/research/`（一次性研究脚本，产出已在报告里）、`v2/data_download/`（与顶层 `data_download/` 重复职责）、各代 live/predictor 二选一后删另一个；
   - 暂留：`v4/` 整体评估（最新最小，可能部分并入 platform/scenarios）。

**Phase 1 消灭重复对（1 周内，独立可做）**
1. 删 `v2/evaluation/metrics.py`，v2 内部 import 改指 `platform/evaluators/v2_metrics`（内容全等，零风险）。
2. `factor_preprocessor` 三方 diff（v2 版 / platform 版 / 共同祖先），合并回 platform 单一版本，v2 侧留 re-export shim。这一步**优先级最高**——分叉每多活一周，合并成本涨一截。

**Phase 2 platform 补能力 + 切换消费者（2-4 周）**
1. 按 fate matrix 把 canonical 资产搬进 platform 对应子包（`data/`、`ml/`、`evaluators/`），保持 git mv 留历史。
2. 3 个 CLI 消费者切到 platform 入口；v2/v3 入口全部变 shim。
3. 包内 25 个 test 文件迁到顶层 `tests/ml_platform/`（已存在该目录）。

**Phase 3 删除代际（1 个迭代的 shim 缓冲后）**
- 删 `v2/`、`v3/`、`shared/`；`v4/` 按 Phase 0 结论处置。目标：ml 包 **69k → ≤30k 行**。

**纪律（防止 v5 再现）**：版本化只允许发生在**组件/协议层**（platform 的 registry + protocols 就是为此设计的），禁止再以"复制整包"方式开新代际——这条建议写进 `docs/adr/`。

### 4.3 与评估层的关系

`ml/bridge_backtest.py` 是合法桥接（cleanup plan 已核实），保留。`ml/alpha_lab/evaluation/full_evaluator.py` 类残留按 cleanup plan P3 的 TODO 处理，统一指向 `evaluation/unified.py::UnifiedEvaluator`——ml 重构不另起评估炉灶。

---

## 5. 议题五：下一步优先级

### 5.1 排序与理由

| 优先级 | 事项 | 理由 | 工作量 |
|:------:|------|------|:------:|
| **P0** | 内存治理 P0 项（§1.2：护栏、并发降级、backfill 分批、ctx 缓存 4→1、基线） | **生产阻塞**：因子算不出来，评估/回测/挖掘/ML 全部下游停摆。且都是小改动 | 1-2 天 |
| **P0** | 修 CI 矩阵 + coverage 底线（§3.2-1） | 半天的事，但它决定后面所有改动"绿灯"是否可信 | 0.5 天 |
| **P1** | 完成 `plan_20260702_freeze_baseline` 的 Part A（EvalProtocol v1.0 冻结 + 锁定测试；近期 7 条 PBO gate 提交说明已在做） | 仓库自己的战略判断（alpha_engineering_roadmap §0）是对的：**先建"判真假"的闸门，否则一切数字不可信**。这条主线不要被重构打断 | 进行中 |
| **P1.5** | 内存治理 P1 项（流式写盘、float32、SessionDataSource 改造） | 让全市场全历史回填成为日常可跑的操作，支撑 P1 的大规模评估 | 1-2 周 |
| **P2** | ml 收敛 Phase 0-1（冻结 + fate matrix + 消灭 factor_preprocessor 分叉） | 分叉重复是时间敏感的技术债；其余可从容 | 1 周 |
| **P3** | 框架化简 §2.1-2.5（引擎唯一化、缓存层收敛、pipeline 瘦身、shim 清理、产物出包） | 重要不紧急；其中缓存层收敛与内存 P2 合并实施 | 2-4 周 |
| **P4** | ml 收敛 Phase 2-3、顶层包合并、mypy 棘轮推进 | 收尾与持续项 | 持续 |

### 5.2 为什么是这个顺序

1. **内存问题排第一**不是因为它技术上最难，而是它卡住了唯一的生产资料（因子面板）。而它的 P0 修复恰好都是低风险小改动，性价比极高。
2. **评估冻结排在 ml 重构之前**：ml 重构的验收（"新旧路径产出一致"）本身依赖可信的评估闸门。顺序反了，重构完也不知道对不对。
3. **框架化简放 P3** 是因为它的主要收益（认知负担、维护成本）不随时间恶化——唯一的例外是 factor_preprocessor 分叉，所以把它单独提进 P2。
4. 所有清理类工作坚持**棘轮制**：每完成一项立即上 CI 防回退（tach、coverage、protocol freeze test），避免"清完又乱"的循环——这个循环在 git 历史里已经发生过一次（cleanup plan 是第二轮清理）。

### 5.3 建议的 4 周里程碑

```
W1  P0 全部落地（内存止血 + CI 修复），产出内存基线报告
    → 验收：全市场增量跑 peak_memory_mb ↓40%，CI 三版本全绿
W2  流式写盘 + backfill 分批合入；EvalProtocol 冻结测试合入
    → 验收：慢组（financial）单组峰值 ↓60%；改协议数值 = CI 挂
W3  float32 策略 + golden 容差评审；ml Phase 0-1（fate matrix + 去重复对）
    → 验收：中间量内存减半，因子数值 golden 通过；ml 无同名双实现
W4  SessionDataSource 改造 + daily 提前释放；tach 契约进 CI；shim 到期清单执行
    → 验收：Stage 2 基数 ↓GB 级；分层违规 = CI 挂
```

---

## 附：本方案核实过的关键代码位置

| 主题 | 位置 |
|------|------|
| 文件组并发 | `factor_batch/pipeline.py:673-717` |
| accumulated 攒齐再写 | `factor_batch/pipeline.py:771-844` |
| backfill 整组一批特例 | `factor_batch/pipeline.py:743-744` |
| PanelContext lazy 缓存/float64 | `factors/_panel_ctx.py:148,312-318` |
| ctx 跨调用缓存 ×4 | `factors/base.py:730-733` |
| SessionDataSource 逐 symbol 缓存 | `data/session_cache.py:385-441` |
| 缓存释放摸 private | `factor_batch/pipeline.py:70-99` |
| 旧批量路径 | `factors/batch_compute.py`（1,279 行） |
| ml 全等重复 | `ml/v2/evaluation/metrics.py` ≡ `ml/platform/evaluators/v2_metrics.py` |
| ml 分叉重复 | `ml/v2/preprocessing/factor_preprocessor.py` ≠ `ml/platform/ml/preprocessing/factor_preprocessor.py` |
| CI 矩阵失效 | `.github/workflows/ci.yml`（3.8/3.9） vs `pyproject.toml` `requires-python>=3.10` |
| mypy 豁免 | `pyproject.toml:197-200` |
| 产物入包 | `analysis_v2/output/research/`（13MB，39 个 tracked 文件） |
