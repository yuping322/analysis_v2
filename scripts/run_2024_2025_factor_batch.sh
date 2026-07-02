#!/bin/bash
# 2024 + 2025 factor-batch 批量计算
# 用法: bash scripts/run_2024_2025_factor_batch.sh
set -euo pipefail

cd "$(dirname "$0")/.."
PROJECT_ROOT=$(pwd)
LOG_DIR="logs/factor_batch"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/2024_2025_full_${TIMESTAMP}.log"

mkdir -p "${LOG_DIR}"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] ============================================================" | tee -a "${LOG_FILE}"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Factor-batch for 2024 and 2025 starting" | tee -a "${LOG_FILE}"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Host: $(hostname)" | tee -a "${LOG_FILE}"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] PID: $$" | tee -a "${LOG_FILE}"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] ============================================================" | tee -a "${LOG_FILE}"

# Clean stale temp files
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Cleaning stale DuckDB temp files..." | tee -a "${LOG_FILE}"
rm -rf /tmp/duckdb_factor_batch 2>/dev/null || true
rm -f .tmp/*.tmp 2>/dev/null || true
find data_cache -name "*.tmp" -delete 2>/dev/null || true
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Cleanup done" | tee -a "${LOG_FILE}"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

# 2024
echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Starting 2024: 2024-01-02 to 2024-12-31 ===" | tee -a "${LOG_FILE}"
python -m analysis_v2.factor_batch \
    --start-date 2024-01-02 \
    --end-date 2024-12-31 \
    --chunk-days 60 \
    --lookback-days 150 \
    --workers 4 2>&1 | tee -a "${LOG_FILE}"

_rc2024=$?
echo "[$(date '+%Y-%m-%d %H:%M:%S')] 2024 exit code: ${_rc2024}" | tee -a "${LOG_FILE}"
if [ ${_rc2024} -ne 0 ]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ⚠️ 2024 failed, continuing to 2025 anyway" | tee -a "${LOG_FILE}"
fi

# 2025
echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Starting 2025: 2025-01-02 to 2025-12-31 ===" | tee -a "${LOG_FILE}"
python -m analysis_v2.factor_batch \
    --start-date 2025-01-02 \
    --end-date 2025-12-31 \
    --chunk-days 60 \
    --lookback-days 150 \
    --workers 4 2>&1 | tee -a "${LOG_FILE}"

_rc2025=$?
echo "[$(date '+%Y-%m-%d %H:%M:%S')] 2025 exit code: ${_rc2025}" | tee -a "${LOG_FILE}"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] ============================================================" | tee -a "${LOG_FILE}"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] DONE. 2024=${_rc2024}, 2025=${_rc2025}" | tee -a "${LOG_FILE}"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] ============================================================" | tee -a "${LOG_FILE}"
