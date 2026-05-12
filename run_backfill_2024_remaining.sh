#!/bin/bash
cd /Users/fengzhi/Downloads/git2/analysis_v2
source .venv/bin/activate
LOG="logs/backfill_2024_remaining_$(date +%Y%m%d_%H%M%S).log"

echo "Starting 2024 remaining backfill (month by month) at $(date)" | tee -a "$LOG"

# Jul-Dec 2024, sequentially
for pair in "2024-07-01 2024-07-31" "2024-08-01 2024-08-31" "2024-09-01 2024-09-30" "2024-10-01 2024-10-31" "2024-11-01 2024-11-30" "2024-12-01 2024-12-31"; do
    start=$(echo $pair | cut -d' ' -f1)
    end=$(echo $pair | cut -d' ' -f2)
    echo "--- Processing $start to $end ---" | tee -a "$LOG"
    analysis-v2 factor compute backfill --mode batch --start "$start" --end "$end" >> "$LOG" 2>&1
    ret=$?
    echo "--- Done $start to $end (exit=$ret) at $(date) ---" | tee -a "$LOG"
done

echo "All remaining 2024 backfill completed at $(date)" | tee -a "$LOG"
