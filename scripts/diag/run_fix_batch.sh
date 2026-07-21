#!/bin/bash
# 后台启动 factor_batch 修复单个 category，logs 写到 logs/factor_batch/
# 用法: run_fix_batch.sh <category> <start-date> <end-date> [workers]
set -e
CATEGORY="$1"
START="$2"
END="$3"
WORKERS="${4:-3}"
TS=$(date +%Y%m%d_%H%M%S)
LOG_DIR="/Users/fengzhi/Downloads/git2/analysis_v2/logs/factor_batch"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/fix_${CATEGORY}_${START}_${END}_${TS}.log"
echo "=== Start: cat=$CATEGORY $START..$END workers=$WORKERS at $(date) ===" > "$LOG"

cd /Users/fengzhi/Downloads/git2/analysis_v2
.venv/bin/python3 -u -m analysis_v2.factor_batch \
    --start-date "$START" \
    --end-date "$END" \
    --categories "$CATEGORY" \
    --pool SMALL \
    --workers "$WORKERS" \
    >> "$LOG" 2>&1
RC=$?
echo "=== Done: rc=$RC at $(date) ===" >> "$LOG"
exit $RC
