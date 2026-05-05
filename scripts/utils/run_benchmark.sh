#!/bin/bash
LABEL=$1
YEARS=$2
shift 2
SYMBOLS="$@"

LOG="/Users/fengzhi/Downloads/git2/analysis_v2/benchmark_results/${LABEL}.log"
TIMEFILE="/Users/fengzhi/Downloads/git2/analysis_v2/benchmark_results/${LABEL}.time"
START=$(date +%s)

{
echo "============================================"
echo "Benchmark: $LABEL"
echo "Years: $YEARS, Stocks: $#"
echo "Start: $(date)"
echo "============================================"
} > "$LOG"

cd /Users/fengzhi/Downloads/git2/analysis_v2 && \
  python -m analysis_v2.data_fetch.cli \
    --backfill --years "$YEARS" --force \
    --symbols $SYMBOLS \
    >> "$LOG" 2>&1

END=$(date +%s)
DURATION=$((END - START))
echo "" >> "$LOG"
echo "============================================" >> "$LOG"
echo "End: $(date)" >> "$LOG"
echo "Duration: ${DURATION}s" >> "$LOG"
echo "============================================" >> "$LOG"
echo "${DURATION}" > "$TIMEFILE"
