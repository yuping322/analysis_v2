#!/bin/bash
cd /Users/fengzhi/Downloads/git2/analysis_v2
source .venv/bin/activate
LOG="logs/backfill_2024_v3_$(date +%Y%m%d_%H%M%S).log"
echo "Starting 2024 backfill at $(date)" >> "$LOG"
analysis-v2 factor compute backfill --mode batch --start 2024-01-01 --end 2024-12-31 >> "$LOG" 2>&1
echo "Finished at $(date)" >> "$LOG"
