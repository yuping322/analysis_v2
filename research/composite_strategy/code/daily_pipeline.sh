#!/bin/bash
# daily_pipeline.sh — Composite Factor 端到端生产管道
# 不动 analysis_v2/ 代码。
#
# 步骤:
#   1. compute.py   → 手动计算 composite (读 parquet → pandas 算)
#   2. evaluate.py  → IC/IR 评估 (选做, 监控因子衰减)
#   3. export_v3.py → 导出 v3 CSV (供 v3 ML 训练/预测)
#
# 用法:
#   # 每日
#   bash scripts/composite_strategy/daily_pipeline.sh 2026-06-30
#
#   # 多月批量
#   bash scripts/composite_strategy/daily_pipeline.sh 2026-01-01 2026-06-30

set -euo pipefail

START="${1:-$(date +%Y-%m-%d)}"
END="${2:-$START}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LOG_DIR="${ROOT}/logs/composite_strategy"
mkdir -p "$LOG_DIR"

RUN_ID=$(date +%Y%m%d_%H%M%S)
echo "[$(date)] === Composite Strategy Pipeline $RUN_ID ===" | tee "$LOG_DIR/run_${RUN_ID}.log"
echo "  Range: $START ~ $END" | tee -a "$LOG_DIR/run_${RUN_ID}.log"
echo "" | tee -a "$LOG_DIR/run_${RUN_ID}.log"

# ── Step 1: 计算复合因子 (读 parquet → 手动计算 5 composite) ──
echo "=== Step 1: Compute Composite Factors ===" | tee -a "$LOG_DIR/run_${RUN_ID}.log"
cd "$ROOT" && uv run python3 scripts/composite_strategy/compute.py \
    --start "$START" --end "$END" --workers 4 \
    2>&1 | grep -E "Saved|Dates|Computed" | tee -a "$LOG_DIR/run_${RUN_ID}.log"

echo "" | tee -a "$LOG_DIR/run_${RUN_ID}.log"

# ── Step 2: IC 评估 (因子衰减监控) ──
echo "=== Step 2: Evaluate IC ===" | tee -a "$LOG_DIR/run_${RUN_ID}.log"
cd "$ROOT" && uv run python3 scripts/composite_strategy/evaluate.py \
    --from-parquet \
    output/composite_strategy/composites/mf_rev.parquet \
    output/composite_strategy/composites/aplus_emac_gate.parquet \
    output/composite_strategy/composites/champ_trend.parquet \
    output/composite_strategy/composites/pure_mf_gate.parquet \
    output/composite_strategy/composites/ens_equal.parquet \
    --start "$START" --end "$END" \
    2>&1 | grep -E "^  ✓|^  ✗|ERROR|Saved|JSON" | tee -a "$LOG_DIR/run_${RUN_ID}.log"

echo "" | tee -a "$LOG_DIR/run_${RUN_ID}.log"

# ── Step 3: 导出 v3 CSV (供 v3 ML 训练) ──
echo "=== Step 3: Export v3 CSV ===" | tee -a "$LOG_DIR/run_${RUN_ID}.log"
cd "$ROOT" && uv run python3 scripts/composite_strategy/export_v3.py \
    2>&1 | tail -5 | tee -a "$LOG_DIR/run_${RUN_ID}.log"

echo "" | tee -a "$LOG_DIR/run_${RUN_ID}.log"

# ── Summary ──
echo "========================================" | tee -a "$LOG_DIR/run_${RUN_ID}.log"
echo "Pipeline Complete: $RUN_ID" | tee -a "$LOG_DIR/run_${RUN_ID}.log"
echo "========================================" | tee -a "$LOG_DIR/run_${RUN_ID}.log"
echo "" | tee -a "$LOG_DIR/run_${RUN_ID}.log"
echo "Outputs:" | tee -a "$LOG_DIR/run_${RUN_ID}.log"
echo "  Composites: output/composite_strategy/composites/*.parquet" | tee -a "$LOG_DIR/run_${RUN_ID}.log"
echo "  IC Eval:    output/composite_strategy/eval/composite_ic_results.json" | tee -a "$LOG_DIR/run_${RUN_ID}.log"
echo "  v3 CSV:     data_cache/ml_data/factors/*/factors_*.csv" | tee -a "$LOG_DIR/run_${RUN_ID}.log"
echo "  Log:        $LOG_DIR/run_${RUN_ID}.log" | tee -a "$LOG_DIR/run_${RUN_ID}.log"
