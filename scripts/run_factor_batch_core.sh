#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
PROJECT_ROOT=$(pwd)
LOG_DIR="logs/factor_batch"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
SUMMARY_LOG="${LOG_DIR}/core_run_${TIMESTAMP}.log"
mkdir -p "${LOG_DIR}"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${SUMMARY_LOG}"; }
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

log "============================================================"
log "Core Factor Batch - ${TIMESTAMP}"
log "============================================================"
rm -rf ~/.cache/numba /tmp/duckdb_factor_batch 2>/dev/null || true
find data_cache -name "*.tmp" -delete 2>/dev/null || true

# Phase 1: 2024 alpha 补充 (Dec 30-31)
log "=== Phase 1: 2024 alpha 补充 ==="
python3 -m analysis_v2.factor_batch --pool AA \
    --start-date 2024-12-30 --end-date 2024-12-31 \
    --chunk-days 5 --lookback-days 150 --workers 4 \
    2>&1 | tee -a "${SUMMARY_LOG}"
RC1=$?; log "Phase 1 exit: ${RC1}"

# Phase 2: 2025 全量计算
log "=== Phase 2: 2025 全量 ==="
python3 -m analysis_v2.factor_batch --pool AA \
    --start-date 2025-01-02 --end-date 2025-12-31 \
    --chunk-days 60 --lookback-days 150 --workers 4 \
    2>&1 | tee -a "${SUMMARY_LOG}"
RC2=$?; log "Phase 2 exit: ${RC2}"

# Phase 3: 2026 alpha 补充
log "=== Phase 3: 2026 alpha ==="
python3 -m analysis_v2.factor_batch --pool AA \
    --start-date 2026-01-05 --end-date 2026-07-03 \
    --chunk-days 60 --lookback-days 150 --workers 4 \
    2>&1 | tee -a "${SUMMARY_LOG}"
RC3=$?; log "Phase 3 exit: ${RC3}"

# Phase 4: 合并 Parquet
log "=== Phase 4: 合并 ==="
python3 scripts/merge_factor_parquets.py \
    --years 2017 2018 2019 2020 2021 2022 2023 2024 2025 2026 \
    2>&1 | tee -a "${SUMMARY_LOG}"
RC4=$?; log "Phase 4 exit: ${RC4}"

# Phase 5: 历史分析
log "=== Phase 5: 历史分析 ==="
python3 scripts/historical_dim_alpha_v2.py \
    --years 2017 2018 2019 2020 2021 2022 2023 2024 2025 2026 \
    2>&1 | tee -a "${SUMMARY_LOG}"
RC5=$?; log "Phase 5 exit: ${RC5}"

log "DONE: 1=${RC1} 2=${RC2} 3=${RC3} 4=${RC4} 5=${RC5}"
