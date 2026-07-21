#!/bin/bash
# 用 fix_empty_factors.py 后台修复一组空 factor 文件
# 用法: run_fix_empty_bg.sh <category> <start> <end> <pool>
set -e
CATEGORY="$1"
START="$2"
END="$3"
POOL="${4:-SMALL}"
TS=$(date +%Y%m%d_%H%M%S)
LOG_DIR="/Users/fengzhi/Downloads/git2/analysis_v2/logs/factor_batch"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/fix_empty_${CATEGORY}_${START}_${END}_${TS}.log"
cd /Users/fengzhi/Downloads/git2/analysis_v2
.venv/bin/python3 -u scripts/diag/fix_empty_factors.py \
    --categories "$CATEGORY" \
    --start "$START" \
    --end "$END" \
    --pool "$POOL" \
    >> "$LOG" 2>&1
echo "=== rc=$? at $(date) ===" >> "$LOG"
