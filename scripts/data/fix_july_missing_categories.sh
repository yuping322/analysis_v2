#!/bin/bash
# =============================================================================
# July 缺失因子修复脚本
# 分批次运行，每批写入独立日志
# =============================================================================
set -euo pipefail

ROOT="/Users/fengzhi/Downloads/git2/analysis_v2"
LOG_DIR="/tmp/fix_logs"
mkdir -p "$LOG_DIR"

cd "$ROOT"

echo "============================================"
echo "开始 July 缺失因子修复 - $(date)"
echo "============================================"

# 批次 A: 小类别 (07-16~07-17)
echo ""
echo "--- Batch A: 07-16~07-17 missing categories ---"
echo "categories: defense_event defense_value strategy_a_novel return_derived sentiment"
uv run analysis-v2 factor factor-batch \
  --start-date 2026-07-16 --end-date 2026-07-17 \
  --categories defense_event defense_value strategy_a_novel return_derived sentiment \
  --pool SMALL > "$LOG_DIR/batch_A_0716_0717.log" 2>&1
echo "  Batch A done. exit=$?"

# 批次 B: 中类别 (07-16~07-17)
echo ""
echo "--- Batch B: 07-16~07-17 gs_quant risk_factors industry ---"
uv run analysis-v2 factor factor-batch \
  --start-date 2026-07-16 --end-date 2026-07-17 \
  --categories gs_quant risk_factors industry \
  --pool SMALL > "$LOG_DIR/batch_B_0716_0717.log" 2>&1
echo "  Batch B done. exit=$?"

# 批次 C: macro (07-16~07-17)
echo ""
echo "--- Batch C: 07-16~07-17 macro ---"
uv run analysis-v2 factor factor-batch \
  --start-date 2026-07-16 --end-date 2026-07-17 \
  --categories macro \
  --pool SMALL > "$LOG_DIR/batch_C_0716_0717.log" 2>&1
echo "  Batch C done. exit=$?"

# 批次 D: barra = financial file group (07-16~07-17)
echo ""
echo "--- Batch D: 07-16~07-17 barra ---"
uv run analysis-v2 factor factor-batch \
  --start-date 2026-07-16 --end-date 2026-07-17 \
  --categories barra \
  --pool SMALL > "$LOG_DIR/batch_D_0716_0717.log" 2>&1
echo "  Batch D done. exit=$?"

# 批次 E: talib (07-16~07-17)
echo ""
echo "--- Batch E: 07-16~07-17 talib ---"
uv run analysis-v2 factor factor-batch \
  --start-date 2026-07-16 --end-date 2026-07-17 \
  --categories talib \
  --pool SMALL > "$LOG_DIR/batch_E_talib_0716_0717.log" 2>&1
echo "  Batch E done. exit=$?"

# ── Phase 2: 07-03~07-10 缺失类别 ──
echo ""
echo "============================================"
echo "Phase 2: 07-03~07-10 missing categories"
echo "============================================"

# 批次 F: defense 系列 (07-03~07-10)
echo ""
echo "--- Batch F: 07-03~07-10 defense_event defense_value ---"
uv run analysis-v2 factor factor-batch \
  --start-date 2026-07-03 --end-date 2026-07-10 \
  --categories defense_event defense_value \
  --pool SMALL > "$LOG_DIR/batch_F_0703_0710_defense.log" 2>&1
echo "  Batch F done. exit=$?"

# 批次 G: gs_quant + risk_factors + return_derived (07-03~07-10)
echo ""
echo "--- Batch G: 07-03~07-10 gs_quant risk_factors return_derived ---"
uv run analysis-v2 factor factor-batch \
  --start-date 2026-07-03 --end-date 2026-07-10 \
  --categories gs_quant risk_factors return_derived \
  --pool SMALL > "$LOG_DIR/batch_G_0703_0710_gs_risk.log" 2>&1
echo "  Batch G done. exit=$?"

# 批次 H: industry + macro + barra (07-03~07-10)
echo ""
echo "--- Batch H: 07-03~07-10 industry macro barra ---"
uv run analysis-v2 factor factor-batch \
  --start-date 2026-07-03 --end-date 2026-07-10 \
  --categories industry macro barra \
  --pool SMALL > "$LOG_DIR/batch_H_0703_0710_ind_macro.log" 2>&1
echo "  Batch H done. exit=$?"

# 批次 I: sentiment + strategy_a_novel + talib (07-03~07-10)
echo ""
echo "--- Batch I: 07-03~07-10 sentiment strategy_a_novel talib ---"
uv run analysis-v2 factor factor-batch \
  --start-date 2026-07-03 --end-date 2026-07-10 \
  --categories sentiment strategy_a_novel talib \
  --pool SMALL > "$LOG_DIR/batch_I_0703_0710_sent_talib.log" 2>&1
echo "  Batch I done. exit=$?"

echo ""
echo "============================================"
echo "ALL BATCHES COMPLETE - $(date)"
echo "============================================"

# 最终状态检查
echo ""
echo "=== Final file counts ==="
for d in 03 07 08 09 10 16 17; do
  count=$(ls data_cache/factors/2026/2026-07-$d/*.parquet 2>/dev/null | wc -l | tr -d ' ')
  echo "07-$d: $count files"
done

echo ""
echo "Logs: $LOG_DIR/"
echo "Done: $(date)"
