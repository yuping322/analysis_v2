# Task: 每日例行（Daily Routine）
> **状态**: 活跃 | **类别**: 任务手册 | **更新**: 2026-07-28
>
> 公共约定（输出路径 / 后台任务 / 退出码 / **并发红线**）见 [`_common.md`](_common.md)。

## 设计前提：这里没有 `analysis-v2 daily` 命令，也不会有

例行流程是**五个独立的块**，块与块之间全是判断：数据体检没过还要不要往下算因子？
只有 3 个因子坏了要不要整批停？今天数据源挂了要不要跳过评估？

把这些判断固化成代码，等于每次判断变化都要改代码——所以**编排留在这份文档里，
由 agent 每次按当天实际情况组装**。块本身都是现成 CLI，不需要新代码。

> 判据见 `docs/research/code_config_doc_boundary_20260728.md` §3.4：
> 代码只放"业务上本来就是一步"的块（中间状态不可见、必须原子）。
> 多块串联是编排，归这里。

## 触发条件

- "跑一下今天的例行" / "每日流程" / "daily"
- "更新数据然后算因子" / "走一遍完整流程"
- 定时触发（cron / launchd / GitHub Actions 调用 agent）

## 可用的块

每个块都是独立可跑、可单独重跑的。**不要假设必须按顺序全跑完**。

| # | 块 | 命令 | 前置条件 | 典型耗时 |
|---|---|---|---|---|
| B1 | 数据同步 | `analysis-v2 data sync daily` | `.env` 有 token；无其他 sync 在跑 | 30min–6h |
| B2 | 数据体检 | `analysis-v2 data freshness`<br>`analysis-v2 data qa inventory` | B1 完成（或跳过 B1 只看现状） | <1min |
| B3 | 因子计算 | `analysis-v2 factor factor-batch --start-date <起> --end-date <止>` | B2 通过；**无其他因子计算在跑** | 10min–2h |
| B4 | 因子评估 | `analysis-v2 eval run --factor <名> --start <起> --end <止>` | B3 完成 | 1–20min |
| B5 | 报告 | 见 [`report.md`](report.md)（无统一入口，按需组合） | 视报告类型 | <5min |

## 组装原则（agent 按这些判断，不要机械跑完五步）

### 1. B2 是闸门

**数据体检没过就不要往下算因子。** 这是 2026-07-25 事故的教训——
坏数据算出来的因子会污染因子层，而因子层重建成本远高于重拉数据。

体检不过的判断依据：
- `data freshness` 显示关键表（`stock_daily` / `stock_valuation`）没更新到目标日
- `data qa inventory` 报告异常
- 当日质量门告警：`tail -20 data_cache/temp/audit/quality_gate/$(date +%F).jsonl`

不过 → **停下，先修数据**，走 [`data_sync.md`](data_sync.md) 的失败处理。
不要"先算着看看"。

### 2. 失败不要整批重跑

B1 单表失败 → 用 `--tables <表名>` 单独补那张表，不要整批重来（烧 API 配额）。
B3 部分因子失败 → 看 `_partial_*` 隔离文件与 `BatchResult.warnings`，
只重算失败的因子/日期。

### 3. 串行，不要并行

见 [`_common.md`](_common.md) §一。B1 和 B3 都不能与自己或对方并行。
起跑前确认：

```bash
ps aux | grep -E "analysis-v2 (data|factor|eval)" | grep -v grep
```

### 4. 长任务后台跑，但要能查

B1/B3 加 `--background --timeout <秒>`，用 `analysis-v2 pipeline status --run-id <id>`
查进度（见 `_common.md` §三）。**后台任务提交后不要立刻假设它成功了**。

### 5. 增量优先

日常例行只需要增量：B1 默认走增量（已存在分区不重写）；
B3 用 `--start-date`/`--end-date` 限定到新增的几天，不要全量重算。
只有在数据被修正过、或发现历史数据有问题时才回算历史。

## 一个典型的顺利日（供参考，不是模板）

```bash
# 1. 先看要做什么
analysis-v2 data sync --dry-run

# 2. 同步（后台，因为可能几小时）
analysis-v2 data sync daily --background --timeout 7200

# 3. 等完成后体检 —— 这是闸门
analysis-v2 data freshness
analysis-v2 data qa inventory
tail -20 data_cache/temp/audit/quality_gate/$(date +%F).jsonl

# 4. 体检通过才算因子（只算新增日期）
analysis-v2 factor factor-batch --start-date <上次结束日> --end-date <今天>

# 5. 关注的因子看一眼 IC
analysis-v2 eval run --factor <因子名> --start <起> --end <止> --quick
```

**这不是脚本，不要照抄执行。** 每一步都要看上一步的实际输出再决定下一步。

## 常见的"不顺利日"分支

| 情况 | 怎么办 |
|---|---|
| B1 被限流卡死（进程在但无新分区产出） | 杀掉，看 manifest 确认进度，用 `--tables` 补未完成的表。见 `data_sync.md` |
| B1 完成但某几天缺数据 | 节假日属正常，跳过；否则用 `--start`/`--end` 单独补 |
| B2 发现某表行数骤降 | **停**。这是数据源部分响应，走 `data_sync.md` 的失败处理，不要往下算 |
| B3 报 `_partial_` 隔离文件 | 说明合并失败，真实文件未被破坏。看 warnings 定位原因，修完只重算受影响的因子 |
| B4 IC 不显著 | **这不是错误**。先用 `factor diagnose` 分流是数据问题还是因子本身弱，见 `error_recovery.md` §四 |
| 任何步骤报错 | 先读 [`error_recovery.md`](error_recovery.md)，不要凭直觉重试 |

## 调度载体

仓库**不提供**调度器。用 cron / launchd / GitHub Actions 定时唤起 agent 并让它读本文件即可。
每个块本身是幂等的（B1 增量跳过、B3 有 `--force` 才重算），中断后重跑安全。

## 参考

- 各块的详细手册：[`data_sync.md`](data_sync.md)、[`factor_eval.md`](factor_eval.md)、[`report.md`](report.md)
- 错误处理：[`error_recovery.md`](error_recovery.md)
- 为什么没有 `daily` 命令：`docs/research/code_config_doc_boundary_20260728.md` §3.4
- 数据事故复盘（B2 为什么是闸门）：`docs/design/data_bulk_corruption_postmortem_20260725.md`
