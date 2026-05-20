#!/bin/bash
# 逐个 category 运行 factor_batch，收集错误
set -euo pipefail

CATEGORIES=(
  alpha101 champion growth alpha191 sentiment signal events
  guosheng intraday news return_derived talib gs_quant qlib
  valuation macro technical quality momentum industry ai_gen
  financial risk_factors expression northbound barra custom
  volatility
)

START_DATE="2026-05-06"
END_DATE="2026-05-06"
SYMBOLS="000001.SZ,000002.SZ"
OUTPUT_BASE="data_cache/tmp/factors_test_cat"

echo "========================================="
echo "Running ${#CATEGORIES[@]} categories..."
echo "========================================="

OK_COUNT=0
ERR_COUNT=0
declare -a ERR_CATS

for cat in "${CATEGORIES[@]}"; do
  echo ""
  echo "--- [$cat] ---"
  OUTPUT_DIR="${OUTPUT_BASE}_${cat}"
  rm -rf "$OUTPUT_DIR" 2>/dev/null || true

  if uv run python -m analysis_v2.factor_batch \
    --start-date "$START_DATE" \
    --end-date "$END_DATE" \
    --symbols "$SYMBOLS" \
    --categories "$cat" \
    --output-dir "$OUTPUT_DIR" \
    2>&1 | tail -20; then
    echo "[OK] $cat"
    ((OK_COUNT++))
  else
    echo "[ERR] $cat (exit code: $?)"
    ((ERR_COUNT++))
    ERR_CATS+=("$cat")
  fi
done

echo ""
echo "========================================="
echo "Summary: OK=$OK_COUNT ERR=$ERR_COUNT"
if [ ${#ERR_CATS[@]} -gt 0 ]; then
  echo "Failed categories:"
  for c in "${ERR_CATS[@]}"; do
    echo "  - $c"
  done
fi
echo "========================================="
