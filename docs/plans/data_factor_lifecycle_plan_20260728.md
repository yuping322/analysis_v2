# 数据 / 因子生命周期治理方案

> **状态**: 提案（未实施） | **类别**: 路线图 | **日期**: 2026-07-28
> **范围**: 每日数据例行、数据补写安全、因子生成与打回、评估打回、错误自愈、问题归因分流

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

## 2. 三个已确认的真实缺陷（带证据）

这三条是 §1.2 里最硬的部分，建议无论方案是否全量落地都先修。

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

新增 `analysis-v2 daily`，一条命令串起全链，**幂等 + 可断点续跑**：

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

---

## 4. 关注点 → 方案映射（自检表）

| 关注点 | 由哪部分覆盖 |
|---|---|
| 1 每日例行稳定 | §3.8 `daily` 编排 + `--resume` + Stage 2 闸门；§3.6 重试策略 |
| 2 补数据不写坏、可融合 | §2.1 `column_coalesce`（P0）；§2.3 行数护栏下沉；§3.1 promote 走原子写+锁 |
| 3 因子空值/效果差可打回 | §3.3 因子 gate（因子×日期粒度）；§3.5 `run rerun` |
| 4 先临时目录再合入正式 | §3.2 staging 布局；§3.1 promote/quarantine；三套私有机制收编 |
| 5 评估不好可打回重跑 | §3.3 评估 gate 接 quarantine；§3.5 `run show` / `run rerun` |
| 6 自愈 + 实在跑不出来 | §3.6 `recovery.py` + `needs_human` 终止条件 |
| 7 数据问题 vs 因子弱 | §3.7 `factor triage` 三段判定 + `retry_recommended` 字段 |

---

## 5. 分阶段落地

### P0（先止血，独立可交付，~2 天）

| 步骤 | 验证 |
|---|---|
| 1. `upsert_write` 加 `merge_policy="column_coalesce"` 并设为默认 | 测试：写入只含部分列的 df，断言已有列值不变 |
| 2. 因子 merge 失败不再降级为"只写新数据" | 测试：注入 merge 异常，断言正式文件未被改动 |
| 3. 行数护栏下沉到 `quality_gate.py` + `baselines.json` | 测试：14 行 vs 基线 5500 → CRITICAL；新表冷启动 → 跳过 |

P0 三条互相独立，做完即使不做后续也是净收益。

### P1（生命周期骨架，~1 周）

| 步骤 | 验证 |
|---|---|
| 4. `core/lifecycle/`：`open_run/gate/promote/quarantine` + ledger | 单测：pass 路径落正式目录，fail 路径正式目录零改动 |
| 5. `data sync` 接入 staging（写 staging → gate → promote） | 端到端：模拟部分响应，断言正式目录未被污染且 ledger 有 quarantine 记录 |
| 6. `factor compute` 接入，因子级打回粒度 | 端到端：3 个坏因子被打回，其余正常合入 |
| 7. `analysis-v2 run ls/show/rerun/promote/gc` | `run rerun` 只重跑 failed_units（对比 ledger attempt 计数） |

### P2（自愈与归因，~1 周）

| 步骤 | 验证 |
|---|---|
| 8. `core/lifecycle/recovery.py` + `needs_human` 终止 | 单测：连续 3 次失败后停止重试并置位 |
| 9. factor → 上游表依赖映射 | 抽样 20 个因子，人工核对映射正确 |
| 10. `analysis-v2 factor triage` 三段判定 | 构造三种场景，断言 verdict 与 `retry_recommended` |
| 11. `analysis-v2 daily` 编排 + `--resume` | 中断在 Stage 3，`--resume` 从 Stage 3 继续，前两 Stage 不重跑 |
| 12. 更新 `docs/tasks/*.md` + `AGENTS.md`，指向新 CLI | agent 跑一遍全链，不需要人工解释 |

---

## 6. 刻意不做的事

- **不引入 Airflow / Prefect / Dagster**。当前是单机单人研究框架，编排复杂度不足以支撑
  外部调度器的运维成本；`analysis-v2 daily --resume` + cron 足够。
- **不做数据版本控制（DVC / lakeFS）**。quarantine 保留 N 天已覆盖"回滚上一版"的实际需求。
- **不重写 `data_audit.py` / `quality_gate.py`**。检查逻辑复用，只是把调用时机
  从"事后扫描"提前到"promote 前"。
- **不给因子 gate 做自动调参**。阈值写在 config 里，由人设定；自动放宽阈值等于自欺。
- **不动 `scripts/` 那 46 个绕过设施的脚本**（AGENTS.md §Scripts 现状分析已记录）。
  那是独立的治理议题，混进来会让本方案无法收敛。

---

## 7. 风险

| 风险 | 影响 | 缓解 |
|---|---|---|
| `column_coalesce` 改默认语义，可能影响确需整行替换的表 | 中 | 表级 opt-out：schema 里声明 `merge_policy`；先跑一轮对比新旧结果差异 |
| staging 双写导致磁盘占用翻倍 | 中 | promote 后立即删 staging；`run gc` 定期清；大表用 hardlink 而非 copy |
| 行数基线在长假 / 停牌潮下误报 | 中 | 基线用中位数而非均值；gate 报 CRITICAL 但提供 `--force` 放行；节假日走交易日历跳过 |
| 全链接入 lifecycle 的改造面大 | 高 | P0/P1/P2 分层，每层独立可交付；P1 先只接 `data sync` 一条链验证再铺开 |

---

## 8. 待确认

1. **P0 是否立即实施**？三条止血修复独立于整套方案，建议先做。
2. **落地范围**：只做 P0，还是 P0+P1，还是全量三阶段？
3. **`column_coalesce` 设为全局默认**是否可接受，还是先按表白名单灰度？
4. 每日例行的**调度载体**（cron / GitHub Actions / 手动触发）——影响 `daily` 命令的
   日志与通知设计。
