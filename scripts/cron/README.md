# scripts/cron/ — 数据同步例行任务

正式 cron 包装脚本，调用 `analysis-v2 data sync <plan>` 完成所有数据同步。
本目录下的脚本**不直接 import akshare/tushare**，所有数据获取走统一 CLI。

## 调度时间表

| 脚本 | cron 表达式（Asia/Shanghai） | 调用 | 说明 |
|---|---|---|---|
| `daily_sync.sh`   | `0 18 * * 1-5`     | `analysis-v2 data sync daily`   | 每交易日 18:00 拉日线/估值/指数/基金净值/北向等 |
| `bulk_sync.sh`    | `0 19 1 * *`       | `analysis-v2 data sync bulk`    | 每月 1 号 19:00 拉财务/宏观/股东/事件等大批量数据 |
| `event_sync.sh`   | `30 18 * * 1-5`    | `analysis-v2 data sync event`   | 每交易日 18:30 拉 14 张事件表（涨跌停/龙虎榜/大宗/新闻情绪/分析师一致预期等） |
| `funds_sync.sh`   | `0 19 1 */3 *`     | `sync funds → news → concepts → static` | 季度初 1 号串行同步低频元数据 |
| `weekly_audit.sh` | `0 2 * * 0`        | `data audit --fix + audit weekly` | 周日 02:00 跑全表审计 + 生成 weekly gap report |

## 安装到 crontab

```bash
# 在项目根目录下生成 crontab 配置
cat > /tmp/analysis_v2.cron <<'EOF'
CRON_TZ=Asia/Shanghai
SHELL=/bin/bash
PATH=/usr/local/bin:/usr/bin:/bin:/opt/homebrew/bin
ANALYSIS_SYNC_WEBHOOK_URL=https://hooks.example.com/analysis
ANALYSIS_SYNC_WEBHOOK_LEVEL=fail

0  18 * * 1-5   /Users/fengzhi/Downloads/git2/analysis_v2/scripts/cron/daily_sync.sh
0  19 1 * *     /Users/fengzhi/Downloads/git2/analysis_v2/scripts/cron/bulk_sync.sh
30 18 * * 1-5   /Users/fengzhi/Downloads/git2/analysis_v2/scripts/cron/event_sync.sh
0  19 1 */3 *   /Users/fengzhi/Downloads/git2/analysis_v2/scripts/cron/funds_sync.sh
0  2  * * 0     /Users/fengzhi/Downloads/git2/analysis_v2/scripts/cron/weekly_audit.sh
EOF

crontab /tmp/analysis_v2.cron
crontab -l  # 验证
```

## 手动测试

```bash
# 走 dry-run（不实际下载）
bash scripts/cron/daily_sync.sh --dry-run
bash scripts/cron/event_sync.sh --dry-run
bash scripts/cron/weekly_audit.sh   # weekly audit 支持 dry-run via sync 方式
```

## 设施说明

### sync manifest

每次 `analysis-v2 data sync <plan>` 完成后自动写：

```
data_cache/temp/audit/sync_<plan>_<YYYYMMDD>_<HHMMSS>_<uid>.json
```

字段：

- `run_id` — 唯一标识
- `plan` / `started_at` / `finished_at` / `duration_sec`
- `exit_code` / `ok` / `fail`
- `params` — dry_run/symbols/start/end/workers
- `git_sha` — 当前仓库 HEAD
- `stages` — 各 stage 详情
- `post_process` — daily plan 特有的 index_valuation / derived_columns 后处理
- `webhook` — {sent, reason/status}

### weekly gap report

每周日 `weekly_audit.sh` 跑完 `audit --fix` 后自动生成：

```
data_cache/temp/audit/weekly_gap_<monday_date>.md
```

报告内容：

1. 上周各 plan sync 次数 / 失败次数 / 总耗时 / 平均耗时
2. 工作日应有但缺失 daily/event sync 的日期
3. 失败 sync run 的明细（plan/时间/失败表/sample error）
4. 上周 audit_log.jsonl 中 issue 分布（按 check + severity 聚合）

### webhook 上报

通过 `.env` 设置：

```
ANALYSIS_SYNC_WEBHOOK_URL=https://your-webhook/endpoint
ANALYSIS_SYNC_WEBHOOK_LEVEL=fail    # fail | always | never
```

- `fail`（默认）：仅 sync 失败时 POST
- `always`：每次都 POST
- `never`：禁用
- 不设置 URL = 完全静默

POST body 格式：

```json
{
  "event": "analysis_v2.data.sync",
  "level": "fail",
  "payload": {
    "plan": "daily",
    "ok": 17,
    "fail": 0,
    "duration_sec": 1530.5,
    "exit_code": 0
  }
}
```

实现使用 stdlib `urllib.request`，不引入 `requests` 依赖。两处发送：

1. CLI 层（`data.py._cmd_sync_internal`）— 单次 sync 完成时
2. cron 包装层（`_common.sh::cron_send_webhook_fail`）— 包装脚本整体失败时

## 与历史的兼容

已删除的旧脚本：

- `consensus_snapshot_daily.py` → 已合入 `EVENT_PLAN` 的 `consensus_snapshot` stage
- `news_sentiment_daily.py` → 已合入 `EVENT_PLAN` 的 `news_sentiment` stage

不再独立 `import akshare` 直接拉，统一走 `AutoDataSource` 路由。
