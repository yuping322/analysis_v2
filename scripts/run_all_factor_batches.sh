#!/bin/bash
# ═══════════════════════════════════════════════════════════════
# 综合因子批次计算脚本
# 功能: 填补2024缺失组 + 计算2025全量 + 计算2026 alpha
# 用法: bash scripts/run_all_factor_batches.sh
# ═══════════════════════════════════════════════════════════════
set -euo pipefail

cd "$(dirname "$0")/.."
PROJECT_ROOT=$(pwd)
LOG_DIR="logs/factor_batch"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
SUMMARY_LOG="${LOG_DIR}/run_all_${TIMESTAMP}.log"

mkdir -p "${LOG_DIR}"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${SUMMARY_LOG}"
}

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

# ============================================================
# Phase 0: 系统准备
# ============================================================
log "============================================================"
log "Phase 0: 系统准备"
log "============================================================"

log "清理 Numba 缓存..."
rm -rf ~/.cache/numba 2>/dev/null || true

log "清理 stale DuckDB temp files..."
rm -rf /tmp/duckdb_factor_batch 2>/dev/null || true
find data_cache -name "*.tmp" -delete 2>/dev/null || true

log "Python: $(which python3)"
log "PYTHONPATH: ${PYTHONPATH}"

# 验证模块可加载
python3 -c "import analysis_v2.factor_batch; print('factor_batch OK')" 2>&1 | tee -a "${SUMMARY_LOG}"

# ============================================================
# Phase 1: 2024 补充 — alpha 缺失的最后2个交易日
# 耗时估算: ~2小时
# ============================================================
log ""
log "============================================================"
log "Phase 1: 2024 alpha 补充 (Dec 30-31)"
log "============================================================"

python3 -m analysis_v2.factor_batch \
    --pool AA \
    --start-date 2024-12-30 \
    --end-date 2024-12-31 \
    --chunk-days 2 \
    --lookback-days 150 \
    --workers 4 2>&1 | tee -a "${SUMMARY_LOG}"

_rc1=$?
log "Phase 1 exit code: ${_rc1}"

# ============================================================
# Phase 2: 2025 全量计算
# 耗时估算: 11-14小时
# ============================================================
log ""
log "============================================================"
log "Phase 2: 2025 全量计算 (Jan 2 - Dec 31)"
log "耗时预估: 11-14小时"
log "============================================================"

python3 -m analysis_v2.factor_batch \
    --pool AA \
    --start-date 2025-01-02 \
    --end-date 2025-12-31 \
    --chunk-days 60 \
    --lookback-days 150 \
    --workers 4 2>&1 | tee -a "${SUMMARY_LOG}"

_rc2=$?
log "Phase 2 exit code: ${_rc2}"

# ============================================================
# Phase 3: 2026 alpha 补充 (Jan-Jul)
# 2026已有部分数据（除alpha），只补alpha
# 耗时估算: 4-5小时
# ============================================================
log ""
log "============================================================"
log "Phase 3: 2026 alpha 补充 (Jan 5 - Jul 3)"
log "耗时预估: 4-5小时"
log "============================================================"

python3 -m analysis_v2.factor_batch \
    --pool AA \
    --start-date 2026-01-05 \
    --end-date 2026-07-03 \
    --chunk-days 60 \
    --lookback-days 150 \
    --workers 4 2>&1 | tee -a "${SUMMARY_LOG}"

_rc3=$?
log "Phase 3 exit code: ${_rc3}"

# ============================================================
# Phase 4: 2017-2023 老数据补充（补齐缺失的alpha等新因子）
# 先查一下老数据缺失哪些组，然后有针对性地补
# ============================================================
log ""
log "============================================================"
log "Phase 4: 2017-2023 alpha 回填"
log "耗时预估: 5-7小时"
log "============================================================"

python3 -m analysis_v2.factor_batch \
    --pool AA \
    --start-date 2021-01-04 \
    --end-date 2023-12-29 \
    --chunk-days 60 \
    --lookback-days 150 \
    --workers 4 2>&1 | tee -a "${SUMMARY_LOG}"

_rc4=$?
log "Phase 4 exit code: ${_rc4}"

# 2017-2020 数据少，仅补旧因子集
log ""
log "2017-2020 数据回填（旧因子集）..."
for year in 2017 2018 2019 2020; do
    log "--- ${year} ---"
    python3 -m analysis_v2.factor_batch \
        --pool AA \
        --start-date "${year}-01-02" \
        --end-date "${year}-12-31" \
        --chunk-days 120 \
        --lookback-days 120 \
        --workers 4 2>&1 | tee -a "${SUMMARY_LOG}"
    _rcy=$?
    log "${year} exit code: ${_rcy}"
done

# ============================================================
# Phase 5: 合并 Parquet
# ============================================================
log ""
log "============================================================"
log "Phase 5: 合并 Parquet (2017-2026)"
log "============================================================"

python3 scripts/merge_factor_parquets.py \
    --years 2017 2018 2019 2020 2021 2022 2023 2024 2025 2026 \
    2>&1 | tee -a "${SUMMARY_LOG}"

_rc5=$?
log "Merge exit code: ${_rc5}"

# ============================================================
# Phase 6: 历史 alpha 维度分析
# ============================================================
log ""
log "============================================================"
log "Phase 6: 历史 Alpha 维度分析"
log "============================================================"

python3 scripts/historical_dim_alpha_v2.py \
    --years 2017 2018 2019 2020 2021 2022 2023 2024 2025 2026 \
    2>&1 | tee -a "${SUMMARY_LOG}"

_rc6=$?
log "Historical analysis exit code: ${_rc6}"

# ============================================================
# 完成
# ============================================================
log ""
log "============================================================"
log "ALL COMPLETE"
log "Phases: 1=${_rc1}, 2=${_rc2}, 3=${_rc3}, 4=${_rc4}, 5=${_rc5}, 6=${_rc6}"
log "Log: ${SUMMARY_LOG}"
log "============================================================"
