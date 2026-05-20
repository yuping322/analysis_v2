#!/bin/bash
# 用法: ./scripts/run_backfill.sh <start_date> <end_date>
# 示例: ./scripts/run_backfill.sh 2024-01-01 2024-12-31
#       ./scripts/run_backfill.sh 2025-07-23 2025-11-28

set -euo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate

START="${1:?Usage: $0 <start_date> <end_date>}"
END="${2:?Usage: $0 <start_date> <end_date>}"
LOG="logs/backfill_${START}_${END}_$(date +%Y%m%d_%H%M%S).log"

echo "Starting backfill $START → $END at $(date)" | tee -a "$LOG"
analysis-v2 factor-batch --start-date "$START" --end-date "$END" >> "$LOG" 2>&1
echo "Finished at $(date)" | tee -a "$LOG"
