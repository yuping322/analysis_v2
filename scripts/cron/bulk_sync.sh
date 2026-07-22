#!/usr/bin/env bash
# scripts/cron/bulk_sync.sh — 月度数据同步 cron 包装
#
# crontab: 0 19 1 * * /path/to/scripts/cron/bulk_sync.sh
#
# 调用 analysis-v2 data sync bulk。bulk 比较慢，通常跑 1 小时以上。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "$SCRIPT_DIR/_common.sh"

cron_log "starting analysis-v2 data sync bulk"
analysis-v2 data sync bulk "$@"
exit_code=$?

if [[ $exit_code -eq 0 ]]; then
    cron_log "sync bulk succeeded (exit_code=$exit_code)"
else
    cron_fail "sync bulk FAILED (exit_code=$exit_code)"
    cron_send_webhook_fail "plan=bulk exit_code=$exit_code"
fi

exit $exit_code
