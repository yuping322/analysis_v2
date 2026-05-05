#!/bin/bash
# Run benchmarks in 3 waves (by stock count) for cache sharing
PROJECT="/Users/fengzhi/Downloads/git2/analysis_v2"
RESULT_DIR="$PROJECT/benchmark_results"

mkdir -p "$RESULT_DIR"

# Stock lists
SYM5="000001.SZ 000002.SZ 600000.SH 600016.SH 600019.SH"
SYM10="000001 000002 000063 000100 000157 000166 000301 000333 000338 000408"
SYM50="000001 000002 000063 000100 000157 000166 000301 000333 000338 000408 000425 000538 000568 000596 000617 000625 000630 000651 000661 000708 000725 000768 000776 000792 000807 000858 000876 000895 000938 000963 000975 000977 000983 000999 001391 001979 002001 002027 002028 002049 002142 002179 002230 002236 002241 002252 002304 002311 002352 002371"

run_combo() {
    local label=$1 years=$2; shift 2
    local log="$RESULT_DIR/${label}.log"
    local timefile="$RESULT_DIR/${label}.time"
    local start=$(date +%s)

    {
        echo "============================================"
        echo "Benchmark: $label"
        echo "Years: $years"
        echo "Start: $(date)"
        echo "============================================"
    } > "$log"

    cd "$PROJECT" && python -m analysis_v2.data_fetch.cli \
        --backfill --years "$years" \
        --symbols "$@" \
        >> "$log" 2>&1

    local end=$(date +%s)
    local duration=$((end - start))
    echo "" >> "$log"
    echo "============================================" >> "$log"
    echo "End: $(date)" >> "$log"
    echo "Duration: ${duration}s" >> "$log"
    echo "============================================" >> "$log"
    echo "${duration}" > "$timefile"
    echo "[$label] Done in ${duration}s"
}

echo "=== WAVE 1: 5 stocks (1yr, 3yr, 5yr) ==="
run_combo "sym5_y1" 1 $SYM5 &
run_combo "sym5_y3" 3 $SYM5 &
run_combo "sym5_y5" 5 $SYM5 &
wait
echo "Wave 1 complete"

echo "=== WAVE 2: 10 stocks (1yr, 3yr, 5yr) ==="
run_combo "sym10_y1" 1 $SYM10 &
run_combo "sym10_y3" 3 $SYM10 &
run_combo "sym10_y5" 5 $SYM10 &
wait
echo "Wave 2 complete"

echo "=== WAVE 3: 50 stocks (1yr, 3yr, 5yr) ==="
run_combo "sym50_y1" 1 $SYM50 &
run_combo "sym50_y3" 3 $SYM50 &
run_combo "sym50_y5" 5 $SYM50 &
wait
echo "Wave 3 complete"

echo ""
echo "============================================"
echo "ALL BENCHMARKS COMPLETE!"
echo "============================================"
