#!/bin/bash
# Strategy A — 全链路运行脚本
# 使用 analysis-v2 research strategy-a CLI 命令
# （底层调用 analysis_v2.backtesting 和 analysis_v2.evaluation）

set -e
cd "$(dirname "$0")/../../.."
OUTPUT_DIR="scripts/strategy_a/results"
mkdir -p "$OUTPUT_DIR"

echo "============================================================"
echo "  Strategy A — 全链路运行"
echo "============================================================"

# 1. Factor IC Evaluation — 验证因子有效性（含泄漏检测）
echo ""
echo "[1/3] Factor IC Evaluation (2024-01 ~ 2026-06)"
echo "------------------------------------------------------------"
uv run analysis-v2 research strategy-a \
    --action evaluate \
    --start 2024-01-01 \
    --end 2026-06-30 \
    --json 2>&1 | tee "$OUTPUT_DIR/ic_evaluation_2024_2026.json"

# 2. 分时段评估
echo ""
echo "[2/3] Period-wise Evaluation"
echo "------------------------------------------------------------"
for period in "2024-01-01,2024-12-31,2024全年" "2025-01-01,2025-12-31,2025全年" "2026-01-01,2026-06-30,2026H1"; do
    IFS=',' read -r ps pe plabel <<< "$period"
    echo "  Period: $plabel ($ps ~ $pe)"
    uv run analysis-v2 research strategy-a \
        --action evaluate \
        --start "$ps" \
        --end "$pe" \
        --json 2>&1 | tee "$OUTPUT_DIR/ic_evaluation_$plabel.json"
done

# 3. Full Backtest
echo ""
echo "[3/3] Strategy Backtest"
echo "------------------------------------------------------------"
uv run analysis-v2 research strategy-a \
    --action backtest \
    --start 2024-01-01 \
    --end 2026-06-30 \
    --top-k 30 2>&1 | tee "$OUTPUT_DIR/backtest_result.txt"

# 4. Run the comprehensive pipeline script
echo ""
echo "Comprehensive pipeline (all strategies × all periods)"
echo "------------------------------------------------------------"
uv run python scripts/strategy_a/scripts/run_full_pipeline.py 2>&1 | tee "$OUTPUT_DIR/full_pipeline.log"

echo ""
echo "============================================================"
echo "  All done! Results in scripts/strategy_a/results/"
echo "============================================================"
