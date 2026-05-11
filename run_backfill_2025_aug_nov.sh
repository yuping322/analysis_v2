#!/bin/bash
# 2025年8-11月因子数据回填
# 用法: cd /Users/fengzhi/Downloads/git2/analysis_v2 && bash run_backfill_2025_aug_nov.sh

set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="$PROJECT_DIR/logs/runs/backfill_2025_aug_nov_$TIMESTAMP"
mkdir -p "$LOG_DIR"

echo "=== 2025 Aug-Nov 因子回填 ==="
echo "日期: $(date)"
echo "日志目录: $LOG_DIR"
echo ""

cd "$PROJECT_DIR"
source .venv/bin/activate

echo ">>> 1. Dry-run 预览..."
analysis-v2 --log-dir "$LOG_DIR" factor compute backfill \
  --mode batch \
  --start 2025-08-01 --end 2025-11-28 \
  --dry-run

echo ""
echo ">>> 2. 正式回填 (Ctrl+C 可中断，已写盘的数据保留)..."
analysis-v2 --log-dir "$LOG_DIR" factor compute backfill \
  --mode batch \
  --start 2025-08-01 --end 2025-11-28

echo ""
echo "=== 完成 ==="
echo "日志: $LOG_DIR/"
ls "$LOG_DIR/"