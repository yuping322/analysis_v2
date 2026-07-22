#!/usr/bin/env bash
# scripts/cron/event_sync.sh — 事件驱动数据同步 cron 包装
#
# crontab: 30 18 * * 1-5 /path/to/scripts/cron/event_sync.sh
#
# 调用 analysis-v2 data sync event。每天盘后 18:30 拉当日事件数据：
# 涨跌停池、集合竞价、龙虎榜、大宗交易、新闻情绪聚合、分析师一致预期等。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "$SCRIPT_DIR/_common.sh"

cron_log "starting analysis-v2 data sync event"
analysis-v2 data sync event "$@"
exit_code=$?

if [[ $exit_code -eq 0 ]]; then
    cron_log "sync event succeeded (exit_code=$exit_code)"
else
    cron_fail "sync event FAILED (exit_code=$exit_code)"
    cron_send_webhook_fail "plan=event exit_code=$exit_code"
fi

exit $exit_code
