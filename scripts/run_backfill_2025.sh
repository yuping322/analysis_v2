#!/bin/bash
cd /Users/fengzhi/Downloads/git2/analysis_v2
source .venv/bin/activate
LOG="logs/backfill_2025_v3_$(date +%Y%m%d_%H%M%S).log"
echo "Starting 2025 aug-nov backfill at $(date)" >> "$LOG"
analysis-v2 factor compute backfill --mode batch --start 2025-07-23 --end 2025-11-28 >> "$LOG" 2>&1
echo "Finished at $(date)" >> "$LOG"
