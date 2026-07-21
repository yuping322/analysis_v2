#!/bin/bash
# 串行执行多个 category 修复任务，每个任务等上一个完成
# 用法: master_fix_runner.sh <start_date> <end_date> <category1> [category2] [category3] ...
set -e
START="$1"
END="$2"
shift 2
CATS=("$@")
WORKERS="${WORKERS:-3}"

cd /Users/fengzhi/Downloads/git2/analysis_v2
TS=$(date +%Y%m%d_%H%M%S)
LOG_DIR="/Users/fengzhi/Downloads/git2/analysis_v2/logs/factor_batch"
mkdir -p "$LOG_DIR"
MASTER_LOG="$LOG_DIR/master_fix_${START}_${END}_${TS}.log"

echo "=== Master fix runner started at $(date) ===" > "$MASTER_LOG"
echo "Range: $START .. $END" >> "$MASTER_LOG"
echo "Categories: ${CATS[*]}" >> "$MASTER_LOG"
echo "Workers: $WORKERS" >> "$MASTER_LOG"

for cat in "${CATS[@]}"; do
    echo "" >> "$MASTER_LOG"
    echo "--- [$cat] starting at $(date +%H:%M:%S) ---" >> "$MASTER_LOG"
    START_T=$(date +%s)
    if .venv/bin/python3 -u -m analysis_v2.factor_batch \
        --start-date "$START" \
        --end-date "$END" \
        --categories "$cat" \
        --pool SMALL \
        --workers "$WORKERS" \
        >> "$MASTER_LOG" 2>&1; then
        END_T=$(date +%s)
        DURATION=$((END_T - START_T))
        echo "--- [$cat] OK in ${DURATION}s at $(date +%H:%M:%S) ---" >> "$MASTER_LOG"
    else
        END_T=$(date +%s)
        DURATION=$((END_T - START_T))
        echo "--- [$cat] FAILED in ${DURATION}s at $(date +%H:%M:%S) ---" >> "$MASTER_LOG"
        echo "Continuing to next category despite failure..." >> "$MASTER_LOG"
    fi
done

echo "" >> "$MASTER_LOG"
echo "=== Master fix runner DONE at $(date) ===" >> "$MASTER_LOG"
