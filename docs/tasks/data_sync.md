# Task: 数据同步 (Data Sync)
> **状态**: 活跃 | **类别**: 任务手册 | **更新**: 2026-07-02

## 触发条件

用户用 Claude Code 说以下任何一种：
- "更新数据" / "同步数据"
- "拉一下今天的数据"
- "补一下财务数据"
- "同步行情"
- "data sync"
- "data sync daily / bulk / all"

## 前置检查

- [ ] `.env` 已配置（`ANALYSIS_TUSHARE_TOKEN` 等）
- [ ] 数据源可用（`analysis-v2 data meta list-sources`）
- [ ] 网络正常
- [ ] 磁盘空间充足（`df -h data_cache/`，预留 ≥5GB）

## 主流程（按用户场景分支）

### 场景 A：预览下载计划（推荐先跑）

```bash
analysis-v2 data sync --dry-run
```

输出：今天要更新的表 + 行数 + 预计耗时。**跑前先看这个**。

### 场景 B：同步每日数据（行情 + 指数 + ETF）

```bash
analysis-v2 data sync daily
```

### 场景 C：同步批量数据（财务 + 宏观）

```bash
analysis-v2 data sync bulk
```

### 场景 D：同步全部（默认 = daily + bulk）

```bash
analysis-v2 data sync all
```

### 场景 E：后台长任务

```bash
analysis-v2 data sync all --background --timeout 7200
# 返回 task_id，查询：
# 注意: task 域不存在，同步进度查看 data cache 目录
```

### 场景 F：补全某个日期 / 某张表

```bash
analysis-v2 data sync daily --start-date 2026-05-13 --end-date 2026-05-13 --table block_trade
```

支持的 `--table`：参见 `analysis-v2 data meta list-providers`。

### 场景 G：因子数据回填（缺失列补齐）

```bash
# 找出缺失列
analysis-v2 data backfill --dry-run

# 实际回填
analysis-v2 data backfill --factors <因子列表>
```

## 预期输出

### stdout
- 数据源拉取进度
- 各表新增行数 / 覆盖日期范围
- 失败重试次数（如果有）

### 输出文件
写到 `data_cache/market_data/`（稳定数据层）：
- `<table>.parquet` — 覆盖式写入（自动 dedup）
- `_sync_log.jsonl` — 同步日志（追加）

### 退出码
- 0 = 全部成功
- 1 = 数据源全部不可用（Critical）
- 2 = 部分表失败（成功的表已写入）

## 失败处理（按错误类型）

### Token 未配置 / 失效

```
ConfigError: ANALYSIS_TUSHARE_TOKEN not set
```

**修复**：
- 提示用户检查 `.env`
- **不要**自己改 `.env`（密钥文件，敏感）

### 数据源全部不可用（网络 / API）
- 自动尝试多源回退（`AutoDataSource`）
- 若全部失败：跑 `analysis-v2 data meta list-sources` 看可用源
- 提示用户检查网络 / API 配额

### 单表失败（如财务某张表）
- 看 stderr 中的具体表名
- 通常是节假日 / 公司公告延迟
- **不要**整批重试，会浪费 API 配额
- 隔天跑会自动补

### 磁盘满
- 清理 `data_cache/temp/` 旧 run
- 不要清理 `data_cache/market_data/`（稳定数据，重建成本高）

### 数据完整性校验

```bash
# 校验刚同步的数据
analysis-v2 data qa validate --mode daily
```

## 下一步建议

同步成功后：

1. **数据质量校验**：`analysis-v2 data qa scan --mode daily`
2. **若同步了行情** → 走 `docs/tasks/factor_eval.md` 看因子 IC
3. **若同步了财务** → 跑 `analysis-v2 factor compute` 重算财务因子
4. **若发现缺表** → 看 `data_cache/audit/sync_audit.jsonl` 找原因

## 权限要求

- `Bash(analysis-v2 data *)`（v2 broad 已含）
- 写 `data_cache/market_data/`（稳定数据层）
- 写 `data_cache/audit/`（同步日志）
- **不要**删 `data_cache/market_data/`（不可重建成本高）

## 参考

- 主命令：`analysis_v2/cli_commands/data.py:1377` (sync)
- 数据源路由：`analysis_v2/data/router.py`
- 多源回退：`analysis_v2/data/router.py`（AutoDataSource）
- 熔断逻辑：`analysis_v2/data/router.py`（内置熔断）
- 数据字典：`docs/数据源字段血缘完整文档.md`
- v2 计划：`docs/task_automation_plan_20260701.md`
