#!/usr/bin/env bash
# scripts/cron/weekly_audit.sh — 周度数据审计 cron 包装
#
# crontab: 0 2 * * 0 /path/to/scripts/cron/weekly_audit.sh
#
# 两步：
#   1. analysis-v2 data audit --fix         # schema/重命名/类型修复
#   2. analysis-v2 data audit weekly       # 聚合过去 7 天 sync + audit 日志

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "$SCRIPT_DIR/_common.sh"

cron_log "step 1/2: analysis-v2 data audit --fix (full scan, autofix)"
analysis-v2 data audit --fix
audit_exit=$?
# audit --fix 在某些历史分区上可能由于 parquet 重复列名等 pre-existing 问题抛错，
# 这里不阻断 weekly gap report 生成，只在日志中记录。
if [[ $audit_exit -ne 0 && $audit_exit -ne 2 ]]; then
    cron_fail "audit --fix failed unexpectedly (exit_code=$audit_exit); continuing weekly gap report"
    cron_send_webhook_fail "step=audit_fix exit_code=$audit_exit"
else
    cron_log "audit --fix done (exit_code=$audit_exit, 0=clean, 2=has unresolved)"
fi

cron_log "step 2/2: analysis-v2 data audit weekly"
analysis-v2 data audit weekly
weekly_exit=$?
if [[ $weekly_exit -ne 0 && $weekly_exit -ne 2 ]]; then
    cron_fail "audit weekly failed unexpectedly (exit_code=$weekly_exit)"
    cron_send_webhook_fail "step=audit_weekly exit_code=$weekly_exit"
    exit $weekly_exit
fi
cron_log "audit weekly done (exit_code=$weekly_exit, 0=no gap, 2=gaps found)"

# 综合：weekly 报告里有缺口返回 2，cron 视为部分需要关注
exit $weekly_exit
