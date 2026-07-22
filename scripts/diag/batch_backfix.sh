#!/bin/bash
# 在后台启动因子批量计算。支持多 categories 并行，每个 category 独立进程。
# 用法: batch_backfix.sh <start> <end> <cat1> [cat2] ...
set -e
START="$1"
END="$2"
shift 2
CATS=("$@")
TS=$(date +%Y%m%d_%H%M%S)
LOG_DIR="/Users/fengzhi/Downloads/git2/analysis_v2/logs/factor_batch"
mkdir -p "$LOG_DIR"

cd /Users/fengzhi/Downloads/git2/analysis_v2

echo "=== Batch fix $START .. $END categories: ${CATS[*]} ==="

for cat in "${CATS[@]}"; do
    LOG="$LOG_DIR/fix_${cat}_${START}_${END}_${TS}.log"
    echo "  Launching $cat -> $LOG"
    setsid nohup bash -c "
        .venv/bin/python3 -u -m analysis_v2.factor_batch \
            --start-date '$START' \
            --end-date '$END' \
            --categories '$cat' \
            --pool SMALL \
            --workers 2 >> '$LOG' 2>&1
        echo rc=\$? >> '$LOG'
    " < /dev/null > /dev/null 2>&1 &
    sleep 1  # stagger launches to avoid thundering herd
done

echo "All launched."
