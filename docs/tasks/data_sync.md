# Task: 数据同步 (Data Sync)
> **状态**: 活跃 | **类别**: 任务手册 | **更新**: 2026-07-28
>
> 公共约定（输出路径 / 后台任务 / 退出码 / **并发红线**）见 [`_common.md`](_common.md)。

## 触发条件

- "更新数据" / "同步数据" / "拉一下今天的数据"
- "补一下财务数据" / "同步行情"
- "data sync" / "data sync daily / bulk / all"

## 前置检查

- [ ] `.env` 已配置（`ANALYSIS_TUSHARE_TOKEN` 等）
- [ ] 数据源可用：`analysis-v2 data meta list-sources`
- [ ] 磁盘 ≥5GB：`df -h data_cache/`
- [ ] **没有别的 sync 或因子计算在跑**（见 `_common.md` §一）

## 主流程

### 场景 A：预览下载计划（推荐先跑）

```bash
analysis-v2 data sync --dry-run
```

输出今天要更新的表 + 预计耗时。**跑前先看这个**。

### 场景 B/C/D：按计划同步

```bash
analysis-v2 data sync daily
analysis-v2 data sync bulk
analysis-v2 data sync all
```

`daily` = 行情 + 指数 + ETF；`bulk` = 财务 + 宏观；`all` = 全部（默认）。
其他可用计划：`event` `funds` `news` `static` `ondemand` `concepts`

### 场景 E：后台长任务

```bash
analysis-v2 data sync all --background --timeout 7200
```

返回 `task_id`，但**目前没有查询它的 CLI**——看日志与产物目录，见 `_common.md` §三。

### 场景 F：补全某个日期 / 某张表

```bash
analysis-v2 data sync daily --start 2026-05-13 --end 2026-05-13 --tables block_trade
```

> 参数是 `--start` / `--end` / `--tables`（复数，逗号分隔）。
> **不是** `--start-date` / `--end-date` / `--table`——旧版手册这里是错的。

其他参数：`--symbols`（逗号分隔代码）、`--workers`、
`--force`（强制重拉历史、跳过增量判断——**慎用**，会重写已存在分区）。

可用表名：`analysis-v2 data meta list-providers`

### 场景 G：因子缓存缺失列回填

```bash
analysis-v2 data backfill --dry-run
analysis-v2 data backfill --factors <因子列表>
```

注意：`data backfill` 补的是 **`data_cache/factors/` 的 parquet 缺失列**，
不是行情表。补行情表用场景 F 的 `--tables`。

## 预期输出

- **数据**：`data_cache/market_data/<table>/`，分区级 upsert 合并（不是整片覆盖）
- **manifest**：`data_cache/temp/audit/sync_<plan>_<ts>.json`，含各表成败与耗时
- 退出码见 `_common.md` §二

## 失败处理

通用错误走 [`error_recovery.md`](error_recovery.md)。以下是同步特有的：

### Token 未配置 / 失效

```
ConfigError: ANALYSIS_TUSHARE_TOKEN not set
```

提示用户检查 `.env`，**不要自己改**（密钥文件）。

### 数据源全部不可用

`AutoDataSource` 已内置多源回退 + 熔断。全失败时跑
`analysis-v2 data meta list-sources` 看状态，提示用户检查网络 / API 配额，
**不要整批重试**（烧配额）。

### 单表失败

看 stderr 里的表名。通常是节假日 / 公告延迟，隔天跑会自动补。
**不要**为一张表整批重跑——用场景 F 单独补。

### 被 Tushare 限流卡住

已知问题：长时间 bulk sync 会在中途被限流卡死（2026-07-25 事故即如此）。
表现是进程还在但长时间无新分区产出。处理：

1. 看 manifest 确认已完成到哪个 stage
2. 杀掉进程，用 `--tables` 只补未完成的表
3. **不要**直接整批重跑

### 磁盘满

清理 `data_cache/temp/` 旧 run。**不要**清理 `data_cache/market_data/`（重建成本极高）。

## 同步后校验

```bash
analysis-v2 data freshness
analysis-v2 data qa inventory
analysis-v2 data qa scan
```

**行数异常是最需要盯的信号**：某个分区行数远低于历史水平（如 5500 → 14），
说明数据源返回了部分响应。

> ⏳ **临时纪律** — 失效条件：ledger + `analysis-v2 run ls --status quarantined` 落地后，
> 改为看 quarantine 列表，不再需要人工翻 `data qa inventory`。
>
> 现状：写入层已有行数护栏（`core/store/quality_gate.py::enforce_row_count_guard`，
> 覆盖全部 `upsert_write` 调用点，命中会打 WARNING 日志 + 写审计 JSONL）。
> 但**默认宽松模式不拦截写入**，也还没有集中的"哪些 run 被打回"视图，
> 所以仍建议同步后人工扫一眼：
>
> ```bash
> analysis-v2 data qa inventory
> tail -20 data_cache/temp/audit/quality_gate/$(date +%F).jsonl   # 当日质量门告警
> ```
>
> 需要护栏**硬拦截**时设 `ANALYSIS_DATA_QUALITY_STRICT=1`（CRITICAL 拒绝写入）。

## 下一步建议

| 同步了什么 | 下一步 |
|---|---|
| 行情 | [`factor_eval.md`](factor_eval.md) 看因子 IC |
| 财务 | `analysis-v2 factor pool ...` 重算财务因子 |
| 发现缺表 | 看 `data_cache/temp/audit/` 最近的 manifest 找原因 |

## 参考

- 主命令：`analysis_v2/cli_commands/data.py`（`_cmd_sync_internal`）
- 下载编排：`analysis_v2/data_download/downloader.py`、`plans.py`
- 数据源路由 / 多源回退 / 熔断：`analysis_v2/data/router.py`
- 写入网关：`analysis_v2/data_download/data_writer.py::write_aligned`
- 写入质量门：`analysis_v2/core/store/quality_gate.py`
- 事故复盘：`docs/design/data_bulk_corruption_postmortem_20260725.md`
- 治理方案：`docs/plans/data_factor_lifecycle_plan_20260728.md`
