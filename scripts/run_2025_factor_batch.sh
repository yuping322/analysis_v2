#!/bin/bash
cd /Users/fengzhi/Downloads/git2/analysis_v2
source .venv/bin/activate

SYMBOLS=$(cat data_cache/temp/symbols_aa_2024.txt | tr '\n' ',' | sed 's/,$//')

nohup uv run analysis-v2 factor-batch \
  --symbols "$SYMBOLS" \
  --start-date 2025-01-01 \
  --end-date 2025-12-31 \
  > logs/factor_batch/2025_rerun.log 2>&1 &

echo "PID: $!"
