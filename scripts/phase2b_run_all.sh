#!/bin/bash
# Phase 2b: 并行运行所有 7 年回填
# 每个 nohup 进程独立运行，互不干扰
set -e

BASE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="$BASE_DIR/logs/factor_batch"
mkdir -p "$LOG_DIR"

RUN_SCRIPT="scripts/phase2b_backfill_fix.py"
CHUNK_DAYS=25
FACTOR_BATCH=10
WORKERS=1

echo "Starting Phase 2b parallel backfill for all years 2017-2023 at $(date)"
echo "  chunk_days=$CHUNK_DAYS, factor_batch_size=$FACTOR_BATCH, workers=$WORKERS"
echo "  Logs: $LOG_DIR/"
echo ""

YEARS=(2017 2018 2019 2020 2021 2022 2023)
PIDS=()

for YEAR in "${YEARS[@]}"; do
    LOGFILE="$LOG_DIR/phase2b_${YEAR}_$(date +%Y%m%d_%H%M%S).log"
    echo "Starting year $YEAR → log: $LOGFILE"
    cd "$BASE_DIR"
    nohup uv run python3 "$RUN_SCRIPT" \
        --year "$YEAR" \
        --chunk-days "$CHUNK_DAYS" \
        --factor-batch-size "$FACTOR_BATCH" \
        --workers "$WORKERS" \
        --window-months 12 \
        > "$LOGFILE" 2>&1 &
    PIDS+=($!)
    echo "  PID=$!"
    sleep 5  # Stagger starts to avoid simultaneous initialization
done

echo ""
echo "All years started at $(date):"
for i in "${!YEARS[@]}"; do
    echo "  ${YEARS[$i]}: PID=${PIDS[$i]}"
done

echo ""
echo "To monitor:"
echo "  tail -f $LOG_DIR/phase2b_{year}_*.log"
echo ""
echo "To check all:"
echo "  ps --pid $(IFS=,; echo "${PIDS[*]}")"
