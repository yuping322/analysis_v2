#!/usr/bin/env bash
# scripts/cron/funds_sync.sh — 季频低频数据同步 cron 包装
#
# crontab: 0 19 1 */3 * /path/to/scripts/cron/funds_sync.sh
#
# 串行调用 funds + news + concepts + static 四个低频 plan。
# 任一 plan 失败仍继续后面的 plan，最后综合退出码。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "$SCRIPT_DIR/_common.sh"

exit_code=0

for plan in funds news concepts static; do
    cron_log "starting analysis-v2 data sync $plan"
    analysis-v2 data sync "$plan" "$@"
    plan_exit=$?
    if [[ $plan_exit -eq 0 ]]; then
        cron_log "sync $plan succeeded"
    else
        cron_fail "sync $plan failed (exit_code=$plan_exit)"
        cron_send_webhook_fail "plan=$plan exit_code=$plan_exit"
        # 综合退出码：1 = 部分失败；2 = 全部失败
        if [[ $exit_code -eq 0 ]]; then
            exit_code=1
        fi
    fi
done

if [[ $exit_code -eq 0 ]]; then
    cron_log "all low-frequency syncs succeeded"
else
    cron_fail "low-frequency syncs have failures (final exit_code=$exit_code)"
fi

export ANALYSIS_V2_EXIT_CODE=$exit_code
exit $exit_code
