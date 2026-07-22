#!/usr/bin/env bash
# scripts/cron/daily_sync.sh — 每日数据同步 cron 包装
#
# crontab: 0 18 * * 1-5 /path/to/scripts/cron/daily_sync.sh
#
# 调用 analysis-v2 data sync daily（CLI 内部已自动写 sync manifest 和 webhook）
# 本脚本只做包装：日志、退出码传播、--dry-run 透传。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "$SCRIPT_DIR/_common.sh"

cron_log "starting analysis-v2 data sync daily"
analysis-v2 data sync daily "$@"
exit_code=$?

if [[ $exit_code -eq 0 ]]; then
    cron_log "sync daily succeeded (exit_code=$exit_code)"
else
    cron_fail "sync daily FAILED (exit_code=$exit_code)"
    cron_send_webhook_fail "plan=daily exit_code=$exit_code"
fi

exit $exit_code
