# 数据 / 因子生命周期治理方案

> **状态**: 提案（未实施） | **类别**: 路线图 | **日期**: 2026-07-28
> **范围**: 每日数据例行、数据补写安全、**并发隔离**、因子/评估打回重跑、错误自愈、问题归因分流

---

## 0. 一句话方案

把「数据下载 / 因子计算 / 因子评估」三条链路统一到**同一个 Run 生命周期**上：

```
open_run → 写 staging（永不碰正式目录）→ gate（结构化体检）
                                          ├─ pass → promote（列级 coalesce 合入正式目录）
                                          └─ fail → quarantine（隔离 + 结构化原因）
                                                     ↓
                                            ledger.jsonl（可查、可打回、可续跑）
```

现有仓库已经有**大部分零件**（原子写、分区锁、写入质量门、审计 manifest、单例锁、后台任务），
缺的是**把零件串成状态机**，以及**三个真实缺陷**的修复。本方案不新造轮子，主要是收敛与串联。

---

## 1. 现状调研

### 1.1 已经有的基础设施（不要重做）

| 能力 | 位置 | 状态 |
|---|---|---|
| 原子 parquet 写（tmp + rename） | `core/store/parquet.py:27 write_atomic_parquet` / `AtomicWriter:334` | ✅ 可用 |
| 分区级文件锁 | `core/store/manager.py:170`（`FileLock` + `partition.lock_path`） | ✅ 可用 |
| 行级 upsert 合并（不是全量覆写） | `core/store/manager.py:146 upsert_write` | ✅ 可用，但见 §2.1 |
| 写入时数据质量门（12 项检查 + 严格模式） | `core/store/quality_gate.py` | ✅ 可用，检查项偏窄 |
| 统一写入网关 | `data_download/data_writer.py:44 write_aligned` | ✅ 可用 |
| sync 单例锁（防并发写坏） | `core/sync_lock.py:86 SyncSingleInstance`，`cli_commands/data.py:930` 已接 | ✅ 可用 |
| sync manifest（run 级审计） | `cli_commands/data.py:855 _write_sync_manifest` → `temp/audit/sync_*.json` | ✅ 可用 |
| 数据表体检 + 自动修复 | `cli_commands/data_audit.py`（`audit_partition` / `fix_partition` / `audit weekly`） | ✅ 可用 |
| RunContext（run_id / result.json / manifest 三件套） | `core/run_context.py:43` | ✅ 可用，只有部分命令接了 |
| 因子写入护栏（瘦身覆盖 / 小宇宙） | `factor_batch/_phase_write.py:62,455`（`_partial_*` 重定向） | ✅ 思路对，见 §2.2 |
| 因子跑后覆盖审计 | `factor_batch/_audit.py:55 _audit_coverage` | ✅ 可用，只写 warning |
| 单因子诊断（NaN 率 / 分布 / 依赖链） | `cli_commands/factor/_diagnose_cmds.py` | ✅ 可用，缺上游表维度 |
| 评估 gate 体系（quality_gate/fdr/regime/calendar/dsr/pbo） | `evaluation/gates/` + `evaluation/pipeline/config.py:213` | ✅ 可用 |
| 后台长任务（run/status/logs/cancel/wait） | `cli_commands/pipeline_cli.py` + `cli_commands/pipeline/` | ✅ 可用 |
| Agent 任务手册（7 本） | `docs/tasks/*.md`，错误手册 `error_recovery.md` | ✅ 人读版已完备 |
| 历史事故复盘 | `docs/design/data_bulk_corruption_postmortem_20260725.md` | ✅ 根因已定位 |

**结论：地基是够的。问题不在缺能力，在于没有统一的「状态」与「回退」语义。**

### 1.2 按你的 7 个关注点逐条对账

| # | 关注点 | 现状 | 缺口 |
|---|---|---|---|
| 1 | 每日例行下载是否稳定 | 有 plan/stage 编排、单例锁、多源回退+熔断（`data/router.py`）、manifest | ❌ 无调度器；❌ 失败 stage 不可续跑（只能整批重跑）；❌ 无"今天该到的数据到了没"的收敛判定 |
| 2 | 补数据不写坏原数据、可融合 | `upsert_write` 是行级 merge + PK 去重 + 原子写 + 锁 | ❌ **列级会被写坏**（§2.1）；❌ 行数护栏只覆盖 1 张表（§2.3） |
| 3 | 因子空值/效果差可打回重生成 | `_audit_coverage` 能发现；`factor diagnose` 能诊断 | ❌ 发现后只写 warning，**没有"打回"动作**；❌ 无重跑失败子集的入口 |
| 4 | 先写临时目录，最后合入正式目录 | 因子侧有 `_partial_*` 重定向；`compute_derived_columns.py:262` 有 staging→swap | ❌ 三处各写各的，语义不一致；❌ 数据下载链路**直接写正式目录**，无 staging |
| 5 | 评估不好可打回重跑 | gate 体系齐全，能判 pass/fail | ❌ fail 之后没有承接：无 quarantine、无重跑入口、无"上次为什么 fail"的可查记录 |
| 6 | 出错自愈，实在跑不出来要停 | `error_recovery.md` 写得很好（重试次数/退避/红线） | ❌ **纯人读文档，没有代码实现**；重试策略散落各处，agent 只能靠自觉 |
| 7 | 区分「数据问题 / 因子算错 / 因子本身就是弱」 | `factor diagnose` 给 NaN 率 + 因子→因子依赖链 | ❌ 依赖链**断在因子层，到不了上游表**；无法自动判定归因 |

---

## 2. 九个已确认的真实缺陷（带证据）

§2.1–2.3 是数据合并语义问题，§2.4–2.9 是并发问题。
建议无论方案是否全量落地都先修——它们造成的都是**静默错误**，事后无法归因。

### 2.1 P0：部分字段回写会静默清空已有列（关注点 2 的直接风险）

`core/store/manager.py:181-183`：

```python
for col in schema_def.schema:
    if col not in data.columns:
        data[col] = None          # ← 新数据缺的列，被显式填成 None
...
merged = pd.concat([existing, data], ignore_index=True)
merged = merged.drop_duplicates(subset=pk_cols_present, keep="last")   # ← 新行整行覆盖旧行
```

后果：任何只回补部分字段的写入（补一个财务字段、补一个衍生列、数据源部分响应），
只要 PK 命中已有行，**该行其余列全部被置 NULL**。行数不变，audit 也发现不了——
比 07-25 那次"行数暴跌"更隐蔽。

**修法**：`upsert_write` 增加 `merge_policy` 参数：
- `row_replace`（现语义，保留给确需整行替换的表）
- `column_coalesce`（**新默认**）：按 PK 外连接，新值非空才覆盖旧值

这个逻辑 `factor_batch/_phase_write.py:490-515` 已经手写过一遍，提到 store 层复用即可。

### 2.2 P1：因子 merge 失败时回退成"只写新数据"，静默丢列

`factor_batch/_phase_write.py:516-521`：

```python
except Exception as e:
    logger.error("[%s] Merge failed for %s: %s. Falling back to new data only.", ...)
```

merge 一旦抛异常（dtype 冲突、schema 漂移），就拿**只含本次新因子的 df** 覆盖整个组文件，
把该日期已有的上百列因子抹掉。上面的 `_partial_*` 护栏（列数 < 50% 才重定向）在
"merge 失败" 这条路径上是绕过的，因为 `write_df` 已经退化成新 df 但没重新过护栏。

**修法**：merge 失败 = 本次写入失败。走 quarantine，不落正式目录，不做静默降级。

### 2.3 P1：行数护栏只保护了一张表

07-25 事故后加的 70% 阈值在 `data_download/fetcher.py:751,791`，两处都在
`_fetch_stock_valuation`（`fetcher.py:721`）函数体内。全库有 **59 处** `write_aligned` /
`upsert_write` 调用点，其余全部无行数护栏。

**修法**：护栏下沉到写入层（`quality_gate.py`），阈值不硬编码 0.7，改为
"最近 N 个分区行数的中位数 × ratio"，基线存 `temp/audit/baselines.json`，
新表/冷启动自动跳过。这样一次覆盖全部 59 个写入点。

### 2.4 P0：`write_atomic_parquet` 的临时文件名是固定的，多进程直接踩踏

`core/store/parquet.py:59`：

```python
tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")   # ← 固定名，无 pid/uuid
```

两个进程同时写同一个 target，**写的是同一个 `.tmp` 文件**：内容交错，然后各自
`os.replace` 把半成品搬成正式文件。原子性只保证"不会读到写了一半的文件"，
完全不保证"不会读到两个进程混起来的文件"。

这是**全库唯一的底层写函数**（数据层、因子层、staging 都过它），
所以它是并发问题里影响面最大的一条。

**修法**：`tmp_path = target.with_suffix(f".{os.getpid()}.{uuid4().hex[:8]}.tmp")`。
一行，零风险，收益最高。

### 2.5 P0：因子写入只有线程锁，没有跨进程锁（正是"同时启多个因子计算"的场景）

`factor_batch/_pipeline_helpers.py:27`：

```python
_write_locks: dict[str, threading.Lock] = OrderedDict()   # ← 进程内锁
```

而 `_write_factors_merge`（`_phase_write.py:470`）是典型的 **read-modify-write**：
读已有 parquet → merge 已有列 → 写回。两个 `factor compute` 进程：

```
P1 读 factors_technical.parquet（120 列）
P2 读 factors_technical.parquet（120 列）
P1 写回（120 + 自己新算的 5 列 = 125）
P2 写回（120 + 自己新算的 3 列 = 123）   ← P1 那 5 列永久丢失
```

对比：数据层的 `upsert_write` 是有跨进程 `FileLock` 的（`manager.py:174`）。
**所以现状是「数据层有跨进程锁，因子层没有」**——而因子层恰恰是最容易被并发启动的。

配套问题：`_partial_write_path`（`_phase_write.py:55`）用**秒级时间戳**命名，
两个进程同一秒被重定向就撞同名，又退回 §2.4 的踩踏场景。

**修法**：`get_write_lock` 换成跨进程 `FileLock`（锁路径 `<target>.lock`），
partial 文件名加 pid。

### 2.6 P1：`FileLock.release()` 删除锁文件，破坏互斥

`core/lock.py:96-99`：

```python
self._lock_file.close()
self.lock_path.unlink(missing_ok=True)      # ← 删掉锁文件
```

竞态序列：

```
P2 open(lockfile) → 拿到 inode X，flock 失败，close（重试循环）
P1 release：unlock + close + unlink(X)
P3 open(lockfile) → 创建新 inode Y，flock(Y) 成功  ← P3 认为自己持锁
P2 下一轮 open(lockfile) → 拿到 inode Y？不一定：若 P2 复用已打开的 X，flock(X) 成功
                                              ← P2 也认为自己持锁
```

只要"unlink 后新建"和"旧 inode 上的 flock"同时存在，互斥就不成立。
这条在低竞争下几乎不发生，一旦并发上来（多因子进程 + sync）就会偶发。

**修法**：锁文件常驻，release 只 `flock(LOCK_UN)` + close，**不 unlink**。
一个空文件的成本可以忽略；孤儿锁文件由 `run gc` 统一清理。

### 2.7 P1：因子计算会触发数据落盘，且完全绕过所有护栏

`data/event_live.py:67`：

```python
df.to_parquet(target / "data.parquet", index=False)   # 裸写
```

不走 `write_atomic_parquet`（无原子性）、不走 `quality_gate`（无体检）、
不走 `FileLock`（无互斥）。而它的调用方是 **因子**：
`factors/defense_event.py:20`、`factors/etf_timing/_data_loader.py:326`。

也就是你说的"因子计算反过来导致数据拉取"——N 个因子进程并发跑，
就有 N 个进程在裸写同一个 `date=X/data.parquet`。

**修法**：见 §3.9 的「写者收敛」——因子计算侧一律 `write_cache=False`，
拉到的数据只进内存/session cache，落盘只能由 sync 域做。

### 2.8 P1：读路径无隔离，长跑因子计算会读到"时间上撕裂"的面板

`StoreManager.read()`（`manager.py:423`）不取锁。`os.replace` 保证单文件读是原子的，
但一次因子计算要跨几百个日期分区读，而 sync 正在从前往后推进分区：

```
factor compute 读 2026-01-01 ~ 2026-07-28
  读到 2026-05-xx 时，sync 刚好 promote 了 2026-06 ~ 07 的修正数据
  → 前半段是旧值，后半段是新值 → 算出来的因子无声地错
```

不报错、不 NaN、审计也发现不了——比崩溃危险得多。

叠加 `StoreManager` 的**进程内读缓存**（`_make_cache_key` / `_invalidate_cache`，
`manager.py:660-687`）跨进程不失效：进程 A 缓存了某分区，进程 B 更新它，
A 继续拿旧数据算完整个 run。

**修法**：见 §3.9 的「快照读」。

### 2.9 P1：并发放大限流 → 部分响应 → 触发 §2.1 的列清空

Tushare / akshare 配额是**跨进程共享的全局资源**，但熔断器状态在 `router` 里是
**进程内**的（各熔各的）。多进程并发拉取 → 限流 → 部分响应 →
§2.1 的"部分字段回写清空已有列"被触发的概率被并发数放大。

07-25 的事故里 sync 就是被 Tushare 限流卡死在 Stage 3。

**修法**：§3.9 的「拉取收敛」——只有 sync 域允许发网络请求，从源头消除多进程竞配额。

---

## 3. 总体方案：统一 Run 生命周期

### 3.1 核心抽象（新增 `core/lifecycle/`）

```python
with open_run(domain="data", command="sync daily", params={...}) as run:
    # run.staging: Path，本次 run 的独占目录，绝不是正式目录
    write_staged(run, "stock_daily", df, partition="2026-07-28")
    report = gate(run)                    # 结构化体检，见 3.3
    if report.ok:
        promote(run)                      # 列级 coalesce 合入正式目录（原子 + 锁）
    else:
        quarantine(run, report)           # 整个 staging 移到 quarantine/，写明原因
# 退出时无条件 ledger.append(record)
```

四个动词 `open / gate / promote / quarantine` 对数据、因子、评估**三条链路语义完全一致**，
这是整套方案的收敛点。

### 3.2 目录布局（不新增顶层目录，落在现有 `data_cache/temp/` 下）

```
data_cache/
├── market_data/            # 正式（只能被 promote 写）
├── factors/                # 正式（只能被 promote 写）
└── temp/
    ├── staging/<run_id>/   # 本次 run 的产出，gate 前的一切都在这
    ├── quarantine/<run_id>/# 被打回的产出 + reject_reason.json（保留 N 天供排查）
    └── audit/
        ├── ledger.jsonl    # 全局 run 台账（唯一真相源）
        └── baselines.json  # 各表/各因子的行数、覆盖率基线
```

`_partial_*`（因子）与 `compute_derived_columns` 的 staging-swap 两套私有机制统一迁到这里。

### 3.3 Gate：三条链路各自的体检项

| 链路 | 复用 | 新增检查项 | 判定 |
|---|---|---|---|
| **数据** | `core/store/quality_gate.py` 12 项 | 行数 vs 基线中位数；分区是否该有却没有；schema 漂移（`data_audit._check_schema` 提上来）；关键列空值率 | CRITICAL → 打回 |
| **因子** | `factor_batch/_audit.py::_audit_coverage` | 每因子：NaN 率、覆盖股票数、常数列（std=0）、全零日、与前一日完全克隆（`factor_cache._find_clone_dates` 已有）、极端值比例 | 超阈值因子进 `rejected_factors`，**只打回这些因子，不打回整个 run** |
| **评估** | `evaluation/gates/`（6 个已启用 gate） | 无需新增 | fail → 不写 champion，写 quarantine 附完整 gate 报告 |

**关键设计**：因子 gate 的打回粒度是**单个因子 × 单个日期**，不是整批。
否则 500 个因子里坏 3 个就要重跑全部，实际上不可运维。

### 3.4 Ledger：唯一的 run 台账

`temp/audit/ledger.jsonl`，一行一 run：

```json
{"run_id":"data-sync_daily_20260728_031500","domain":"data","command":"sync daily",
 "params":{"start":"2026-07-28","end":"2026-07-28"},
 "status":"quarantined","gate":{"critical":2,"warning":5},
 "failed_units":[{"table":"stock_valuation","partition":"2026-07-28","reason":"row_count 14 < baseline 3868"}],
 "staging":"...","started_at":"...","finished_at":"...","attempt":1,"needs_human":false}
```

`failed_units` 是打回重跑的关键：**记录失败的最小单元**（表×分区 / 因子×日期），
重跑时只跑这些单元，不重跑整批。

现有 `_write_sync_manifest` 产出的 `sync_*.json` 保留（人读详版），
ledger 是机器读的索引层，两者不冲突。

### 3.5 CLI：把状态机暴露出来

```bash
analysis-v2 run ls [--status quarantined] [--domain factor] [--since 7d]
analysis-v2 run show <run_id>              # gate 报告 + failed_units + 建议动作
analysis-v2 run rerun <run_id>             # 只重跑 failed_units（打回重跑的正式入口）
analysis-v2 run promote <run_id> --force   # 人工确认后放行（需显式 --force）
analysis-v2 run gc --older-than 14d        # 清理 staging/quarantine
```

这同时是 **agent 的抓手**：agent 跑完任何任务，`run ls --status quarantined` 就知道
有没有需要处理的东西，`run show` 拿到结构化原因，`run rerun` 执行打回重跑——
不需要 agent 自己解析 stdout 猜发生了什么。

### 3.6 自愈：把 `error_recovery.md` 变成可执行代码

新增 `core/lifecycle/recovery.py`，把手册里的表落成数据：

```python
RECOVERY_POLICY = {
    "network_timeout":   Policy(max_retry=3, backoff=[5,15,45], action=RETRY),
    "source_unavailable":Policy(max_retry=2, action=FALLBACK_SOURCE),
    "oom":               Policy(max_retry=1, action=NARROW_SCOPE),   # 池/日期范围减半
    "partial_response":  Policy(max_retry=2, action=RETRY_UNIT),     # 只重拉该单元
    "invalid_argument":  Policy(max_retry=0, action=STOP),
    "third_party_trace": Policy(max_retry=0, action=STOP_AND_REPORT),
    "quota_exhausted":   Policy(max_retry=0, action=STOP_AND_REPORT),
}
```

**"实在跑不出来"的定义（关注点 6 后半句）**：同一 `failed_unit` 连续 3 个 attempt
仍失败 → ledger 标 `needs_human=true` + 停止自动重试 + 在 `run ls` 里置顶。
这是唯一的终止条件，避免 agent 无限重试烧配额。

红线（不自愈，直接停）沿用 `error_recovery.md` 第五节：动 `market_data/`、动 `.env`、
动 `core/config.py`、危险 git 操作、配额耗尽。

### 3.7 归因分流：`analysis-v2 factor triage <name>`（关注点 7）

现在 `factor diagnose` 的依赖链断在因子层（`_diagnose_cmds.py:115 _dependency_chain`
只递归 factor→factor）。补一条 **factor → 上游表** 的映射（从 `FactorRegistry` 的
`required_tables` / 表达式里的字段名反查 `core/schemas` 得到），然后按顺序判定：

```
1. 上游表：分区缺失 / 行数低于基线 / gate CRITICAL ?
   → 判定 DATA_GAP        → 建议：analysis-v2 data sync ... --tables X --start ... （给出具体命令）
2. 因子面板：NaN 率 > 阈值 / 常数列 / 克隆日 / 覆盖率 < 80% ?
   → 判定 COMPUTE_BAD     → 建议：analysis-v2 run rerun <factor_run_id>
3. 数据健康 + 面板健康，但 IC/IR 不达标 ?
   → 判定 FACTOR_WEAK     → **明确告知"这不是错误，是因子本身弱，不要重跑"**
```

第 3 条是刻意设计的：`error_recovery.md` 第四节已经强调"IC 不显著不是错误，
不要反复换股票池硬挤显著性"，但那是给人看的。把它变成 CLI 的结构化输出
（`{"verdict": "FACTOR_WEAK", "retry_recommended": false}`），agent 才不会瞎重试。

### 3.8 每日例行编排（关注点 1）

> ⛔ **本节已作废（2026-07-28）**：`analysis-v2 daily` 编排器**不建**。
>
> 编排不写进代码——五个块之间全是判断（体检没过还要不要往下算因子？），
> 固化成代码等于每次判断变化都要改代码。改为
> **[`docs/tasks/daily_routine.md`](../tasks/daily_routine.md)**，
> 由 agent 每次按当天实际情况组装；块本身都是现成 CLI，不需要新代码。
>
> 判据见 `docs/research/code_config_doc_boundary_20260728.md` §3.4。
> 下面的原设计保留作为**块清单与闸门顺序的参考**，但不作为实施目标。

原设计（作废，仅供参考）：

```
Stage 1  data sync daily          → gate → promote
Stage 2  data audit（当日分区）    → 有 CRITICAL 则停在这，不往下算因子
Stage 3  factor compute（增量日）  → gate → promote（坏因子进 quarantine，好因子照常合入）
Stage 4  factor eval（当日增量）    → gate
Stage 5  日报（含 quarantine 摘要 + needs_human 列表）
```

- 复用已有 `SyncSingleInstance` 保证单实例
- 每个 Stage 一条 ledger 记录；`analysis-v2 daily --resume` 从第一个未成功的 Stage 继续
- Stage 2 是**闸门**：数据没体检通过就不算因子，避免坏数据污染因子层（这是 07-25 事故的教训）
- 调度器本身不进仓库（cron / launchd / GitHub Actions 由使用方决定），
  仓库只提供幂等的 `analysis-v2 daily`

### 3.9 并发与隔离模型

并发问题的大头不是靠加锁解决的，是靠**收敛入口**解决的。两条收敛 + 两层兜底：

#### 收敛一：写者收敛（正式目录只有一个写入者）

```
正式目录 market_data/ 与 factors/  ←  只能被 promote() 写
其他一切写入        →  只能写 temp/staging/<run_id>/
```

好处：N 个并发 run 各写各的 staging，**天然无冲突**，锁只需要在 promote
那几秒钟存在。这比"给每个写入点加锁"简单一个数量级。

落地靠架构测试冻结（`tests/test_architecture.py`）：
除 `core/lifecycle/promote.py` 外，禁止任何模块写 `market_data/` 与 `factors/`
（覆盖 `write_aligned` / `upsert_write` / `to_parquet` / `write_atomic_parquet` 四个入口）。
这条测试会立刻抓住 §2.7 的 `event_live._write_to_cache`。

#### 收敛二：拉取收敛（只有一个进程能发网络请求）

```
data sync 域   →  允许发网络请求，允许 promote 到 market_data
factor / eval  →  只读本地；缺数据 = 失败并报 DATA_GAP，不自己去拉
```

因子计算按需拉的场景（`event_live`）改为 `write_cache=False`：
拉到的数据只进内存 / session cache，**不落盘**。

这一条同时解决 §2.7（因子污染数据）和 §2.9（多进程竞配额），
并且让 §3.7 的 `factor triage` 判定成立——因子跑不出来就是 `DATA_GAP`，
指向一条明确的 sync 命令，而不是自己偷偷拉一份质量不明的数据蒙混过去。

#### 兜底一：分层锁（`core/lifecycle/locks.py`）

| 层 | 粒度 | 实现 | 持有时长 |
|---|---|---|---|
| L1 资源锁 | `market_data/<table>/<partition>`、`factors/<date>/<group>` | 跨进程 `FileLock` | promote 期间，秒级 |
| L2 域锁 | `data sync`（拉取域，全局单例） | 现有 `SyncSingleInstance` | 整个 sync |
| L3 范围锁 | `factor compute` 的 (日期范围 × 因子组) | FileLock + 范围登记表 | 整个 compute |

规则：
- **任何跨进程 read-modify-write 必须持 L1**（这条修掉 §2.5 的因子丢列）
- L3 是**范围重叠才互斥**：两个 factor compute 跑不同日期段 / 不同因子组 → 放行并发；
  重叠 → 后来者等待或直接拒绝并提示。不做"一把大锁串行化"，那会让并发能力归零。
- 锁文件写 `pid + 心跳时间戳`；`SyncSingleInstance._is_process_alive`（`sync_lock.py:38`）
  提取复用做 stale 检测，进程被 `kill -9` 后由 `run gc` 自动回收。

#### 兜底二：快照读（解决 §2.8 的撕裂读）

run 开始时固定一个 `data_version`（各相关表分区的 mtime 快照 / 最近一次 promote 的
ledger 游标），写进 ledger，整个 run 读同一版本：

- promote **只追加新分区、不原地改已有分区**（重跑修正走新 run_id + 显式 supersede），
  长跑的因子计算就天然看到一致视图
- `data_version` 落 ledger 后，**结果可复现**：同样的 run_id 能查到当时读的是哪一版数据
- 进程内读缓存（§2.8 后半）加 `data_version` 做 key，跨 run 自动失效

---

## 4. 关注点 → 方案映射（自检表）

| 关注点 | 由哪部分覆盖 |
|---|---|
| 1 每日例行稳定 | **`docs/tasks/daily_routine.md`**（编排归文档，§3.8 的 `daily` 命令已作废）+ 各块自身幂等 |
| 2 补数据不写坏、可融合 | §2.1 `column_coalesce`（P0）；§2.3 行数护栏下沉；§3.1 promote 走原子写+锁 |
| 3 因子空值/效果差可打回 | §3.3 因子 gate（因子×日期粒度）；§3.5 `run rerun` |
| 4 先临时目录再合入正式 | §3.2 staging 布局；§3.1 promote/quarantine；三套私有机制收编 |
| 5 评估不好可打回重跑 | §3.3 评估 gate 接 quarantine；§3.5 `run show` / `run rerun` |
| 6 自愈 + 实在跑不出来 | 单步重试在代码（P2-10）；**跨步骤重试与"何时停手"归 `daily_routine.md` + `error_recovery.md`** |
| 7 数据问题 vs 因子弱 | `factor diagnose` 出证据（P2-12）+ **判定规则写 `error_recovery.md` §四**（判定引擎已砍，见 §5） |
| 8 多因子进程并发互相写坏 | §2.4 tmp 命名、§2.5 跨进程锁、§2.6 锁文件、§3.9 写者收敛 + L1/L3 锁 |
| 9 因子计算反过来拉数据污染 | §2.7 裸写、§3.9 拉取收敛（因子侧 `write_cache=False`）+ 架构测试冻结 |
| 10 并发下读到撕裂的数据 | §2.8、§3.9 快照读 + promote 只追加 |

---

## 5. 分阶段落地

> **前置：三层职责边界**（2026-07-28 补充）
>
> P1/P2 的每一步都要先切开「不变量 / 策略 / 判断」再落地，否则策略参数会像
> 现在一样继续渗进代码（`fetcher.py` 的单表 `0.7`、`_THIN_OVERWRITE_RATIO`、
> P0 新增的 3 个行数护栏常量都是前车之鉴）。
>
> - **代码**只放不变量：机制、事务结构、check 函数本身、重试执行机
> - **配置**放策略：所有阈值、重试次数、gate 启用集、stage 顺序、保留天数
> - **docs/tasks** 放判断：分诊、归因解释、红线；且**随代码增长而收缩**
>
> 完整判据、现状审计、逐条归位与 docs/tasks 收缩清单见
> `docs/research/code_config_doc_boundary_20260728.md`。
> 该文档 §5 给出了下面每一步的三层拆分，**实施前先读**。

### P0（先止血，独立可交付，~2 天）

| 步骤 | 验证 |
|---|---|
| 1. `write_atomic_parquet` 的 tmp 名加 pid + uuid | 并发测试：2 进程同时写同一 target，断言两次结果都是完整合法 parquet |
| 2. `upsert_write` 加 `merge_policy="column_coalesce"` 并设为默认 | 测试：写入只含部分列的 df，断言已有列值不变 |
| 3. 因子 merge 失败不再降级为"只写新数据" | 测试：注入 merge 异常，断言正式文件未被改动 |
| 4. `get_write_lock` 换跨进程 `FileLock`；partial 文件名加 pid | 并发测试：2 进程各写 3 个新因子到同一组文件，断言 6 个因子全部保留 |
| 5. `FileLock.release()` 不再 unlink 锁文件 | 压力测试：N 进程抢同一把锁 M 轮，断言临界区计数器无重入 |
| 6. 行数护栏下沉到 `quality_gate.py` + `baselines.json` | 测试：14 行 vs 基线 5500 → CRITICAL；新表冷启动 → 跳过 |
| 7. `event_live` 因子侧调用改 `write_cache=False` | 测试：跑一次 defense_event 因子，断言 `market_data/daily/` mtime 无变化 |

P0 七条互相独立，做完即使不做后续也是净收益。第 1、4、5 三条是并发止血，
建议**优先于**列合并那几条——并发损坏是随机的、事后无法归因的，比部分字段回写更难查。

### P0.5（清债与止血，~1 天，**已完成**）

> 2026-07-28 新增并执行。详细结果见
> `docs/research/code_config_doc_boundary_20260728.md` §6。

| 步骤 | 结果 |
|---|---|
| A. 死代码处置 | 精确重查（原"6 个模块 2311 行"的估算方法噪音较大）后：**8 个模块**——`pipeline_cli`（拆分：砍掉 `run` 编排子命令，接线查询 5 个子命令）、`backtest_trace`、`schema_cmds`、`signal_dt`（新发现） 4 个接线；`pool.py`（新发现，与 `data pool` 完全重复）删除；`_weekly_cmds`/`report_commands`/`market_report` 3 个转为白名单待裁决（与已注册命令有实质性概念重叠，需先对比输出）|
| B. 零死代码机械看守 | `tests/test_architecture.py::test_no_new_dead_cli_modules` + 反向测试防白名单腐化。已验证：临时移除 `dt` 域会被抓出 |
| ~~C. 删 `fetcher.py` 单表 `0.7`~~ | **撤回**：重新核实后发现不是重复实现，是写入前硬跳过 vs merge 后软告警两层不同粒度的防线，都该留。见 boundary 文档 §7 |

### P1（生命周期骨架，~1 周）

> 按 C1/C4 重切：`run` 命令集缩小；接入必须一次接完两条链，不留半死代码。

| 步骤 | 验证 |
|---|---|
| 4. `core/lifecycle/`：`open_run/gate/promote/quarantine` + ledger | 单测：pass 路径落正式目录，fail 路径正式目录零改动 |
| 5. `core/lifecycle/locks.py` L1/L3 分层锁 + stale 回收 | 并发测试：范围不重叠的两个 compute 并行跑通；重叠的第二个被拒 |
| 6. 架构测试冻结写者收敛（只有 promote 能写正式目录） | `pytest tests/test_architecture.py` 抓出所有旁路写入点 |
| 7. `data sync` **与** `factor compute` 一次性接入 staging | 端到端两条链都跑通；**不允许只接一条**（C4：接一半 = 另一半是死代码） |
| 8. `analysis-v2 run ls/show/rerun`（**缩小**） | `run rerun` 只重跑 failed_units。~~`promote --force`/`gc`~~ 低频运维先手工，有真实需求再加 |

### P2（健壮性与归因，~1 周）

> 按 C1/C2 重切：**砍掉** `daily` 编排器与 `triage` 判定引擎；`recovery` 缩小为单步重试。

| 步骤 | 验证 |
|---|---|
| 9. 快照读（`data_version` 落 ledger + 读缓存按版本失效） | 长跑 compute 期间并发 promote，断言两次读到的面板一致 |
| 10. 单步网络重试退避（**缩小**，不是通用重试引擎） | 单测：退避序列正确、超次数抛出。跨步骤重试归 `daily_routine.md` |
| 11. factor → 上游表依赖映射 | 抽样 20 个因子，人工核对映射正确 |
| 12. `factor diagnose` **增加上游表健康度字段**（不是新建 triage 判定引擎） | 输出含上游分区缺失/行数异常；**判定规则写进 `error_recovery.md`**，由 agent 读证据下结论 |
| 13. 健壮性契约落地：`exceptions.py` 加 remediation 字段 | 关键异常带可执行的修复命令；见 boundary 文档 §2.1 |
| 14. 更新 `docs/tasks/*.md` + `AGENTS.md` | 主要是**删除**临时纪律（见 boundary §4 收缩清单） |

### 已砍掉的原步骤（记录理由，避免以后有人又捡回来）

| 原步骤 | 砍掉理由 |
|---|---|
| `analysis-v2 daily` 编排 + `--resume` | C1：编排不进代码。改 `docs/tasks/daily_routine.md` |
| `factor triage` 三段判定引擎 | C1+C2：判定是判断不是执行；判定阈值正是"人说不清"的那类。改为代码给证据、文档给规则 |
| `recovery.py` 通用重试引擎 + 策略表 | C1：跨步骤重试是编排。只保留单步内的网络重试 |
| `run promote --force` / `run gc` | C4：低频运维，没有确定需求前不写，避免又一个没人用的命令 |

---

## 6. 其他潜在问题（本次调研附带发现，未列入主方案）

按"会不会造成静默错误"排序。前三条建议一并处理，后面的记录备查。

| # | 问题 | 位置 / 证据 | 影响 |
|---|---|---|---|
| O1 | **交易日历用的是 `bdate_range`（工作日）而非 A 股交易日历** | `data_download/fetcher.py:302` | 节假日被判"缺分区"→ 假告警刷屏，久了就没人看告警了；调休上班的周末反被漏掉。行数基线、`daily` 的收敛判定全建在这上面，必须先修 |
| O2 | **`.tmp` 与锁文件的孤儿残留** | `write_atomic_parquet` 的 finally 在 `SIGKILL` 下不执行 | 磁盘慢慢被吃；孤儿锁文件在 §2.6 修完（不 unlink）后会常驻，需 `run gc` 兜底 |
| O3 | **promote 本身不是事务的** | 一次 run 写 N 个分区，promote 到第 M 个时崩溃 | 前 M 个已进正式目录、后面没有，正式目录处于中间态。修法：promote 幂等 + ledger 记录已完成单元，`rerun` 从断点续 |
| O4 | **`_partial_*` 文件只有隔离没有闭环** | `_phase_write.py:49` | 生成后永不回收、也没有"转正"的路径。它其实是 quarantine 的雏形，接入 §3.1 后应统一由 `run promote/gc` 管理 |
| O5 | **`data sync` 的单例锁是全局一把** | `sync_lock.py` 固定 `LOCK_PATH` | `sync daily` 与 `sync bulk` 无法并行，一个 6 小时的 bulk 会挡住当天的小补数。staging 落地后可放宽为表级锁 |
| O6 | **时区混用** | manifest 用 `datetime.now(timezone.utc)`（`data.py:936`），分区日期用本地交易日 | 跨日边界（UTC 16:00 = 北京次日 00:00）的 run 会被归到错误的日期，影响"今天数据到齐没"的判定 |
| O7 | **无全局并发上限（背压）** | 每个 compute 进程各开 `ThreadPoolExecutor(workers=4+)`（`_phase_compute.py:251`） | 进程数 × 每进程线程数无上限，叠加 AGENTS.md 已记录的 OOM 风险。L3 范围锁能限住写冲突，但限不住资源总量，需要一个全局并发配额 |
| O8 | **熔断器状态是进程内的** | `data/router.py` | 多进程各熔各的，一个源已经挂了，其他进程还在继续撞。收敛到 sync 单进程后此问题自然消失（§3.9 收敛二） |
| O9 | **`data audit` 是事后扫描，不是准入检查** | `cli_commands/data_audit.py` | 检查逻辑本身很好，但跑在数据已经落盘之后。§3.3 把它提前到 promote 前即可，不需要重写 |

---

## 7. 刻意不做的事

- **不引入 Airflow / Prefect / Dagster**。当前是单机单人研究框架，编排复杂度不足以支撑
  外部调度器的运维成本；`analysis-v2 daily --resume` + cron 足够。
- **不做数据版本控制（DVC / lakeFS）**。quarantine 保留 N 天已覆盖"回滚上一版"的实际需求。
- **不重写 `data_audit.py` / `quality_gate.py`**。检查逻辑复用，只是把调用时机
  从"事后扫描"提前到"promote 前"。
- **不给因子 gate 做自动调参**。阈值写在 config 里，由人设定；自动放宽阈值等于自欺。
- **不动 `scripts/` 那 46 个绕过设施的脚本**（AGENTS.md §Scripts 现状分析已记录）。
  那是独立的治理议题，混进来会让本方案无法收敛。

---

## 8. 风险

| 风险 | 影响 | 缓解 |
|---|---|---|
| 全链接入 lifecycle 的改造面大 | 高 | P0/P1/P2 分层，每层独立可交付；P1 先只接 `data sync` 一条链验证再铺开 |
| 「拉取收敛」后，因子侧原本能自己拉的场景会变成失败 | 高 | 这是**有意的行为变更**：静默拉一份质量不明的数据比失败更糟。失败时给出明确的 sync 命令（§3.7 `DATA_GAP`）。需先盘点 `event_live` 的实际调用方与依赖表 |
| L3 范围锁判定过粗 → 本可并发的任务被串行化 | 中 | 范围用 (日期区间 × 因子组) 二元组判重叠，不用文件级；先观测拒绝率再调粒度 |
| `column_coalesce` 改默认语义，可能影响确需整行替换的表 | 中 | 表级 opt-out：schema 里声明 `merge_policy`；先跑一轮对比新旧结果差异 |
| 快照读要求 promote「只追加不改已有分区」，与现有修正数据流程冲突 | 中 | 修正走新 run_id + 显式 supersede，旧版本保留在 quarantine 供比对；这也顺带给了回滚能力 |
| staging 双写导致磁盘占用翻倍，并发 N 个 run 则是 N 倍 | 中 | promote 后立即删 staging；`run gc` 定期清；大表用 hardlink；run 启动前预检可用空间 |
| 行数基线在长假 / 停牌潮下误报 | 中 | 基线用中位数而非均值；gate 报 CRITICAL 但提供 `--force` 放行；先修 O1 的交易日历 |

---

## 9. 待确认

1. **P0 是否立即实施**？七条止血修复独立于整套方案，建议先做，
   其中并发三条（tmp 命名 / 因子跨进程锁 / 锁文件不 unlink）优先级最高。
2. **落地范围**：只做 P0，还是 P0+P1，还是全量三阶段？
3. **「拉取收敛」能否接受**——因子计算侧不再允许自己拉数据落盘（§3.9 收敛二）。
   这是行为变更，需要先确认 `event_live` 那几个因子的实际使用方式。
4. **`column_coalesce` 设为全局默认**是否可接受，还是先按表白名单灰度？
5. **并发场景的真实形态**：多个因子计算是同一台机器多进程、还是多机共享存储？
   多机会让 `flock` 失效（NFS 上不可靠），需要换方案（如 DuckDB / SQLite 做锁表）。
6. 每日例行的**调度载体**（cron / GitHub Actions / 手动触发）——影响 `daily` 命令的
   日志与通知设计。
