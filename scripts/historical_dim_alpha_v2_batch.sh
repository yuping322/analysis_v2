#!/bin/bash
# 按年份分批运行历史 alpha 验证 v2
# 用法: bash scripts/historical_dim_alpha_v2_batch.sh [output_dir]

set -e
cd "$(dirname "$0")/.."
OUTDIR="${1:-data_cache/temp/evaluation/market_analysis}"
mkdir -p "$OUTDIR/cache"

echo "=== Batch Alpha v2 — 按年分批处理 ==="
echo "Output: $OUTDIR"
echo ""

PARTIAL_DIR="$OUTDIR/cache/daily_parts"
mkdir -p "$PARTIAL_DIR"

for yr in 2017 2018 2019 2020 2021 2022 2023 2024 2025 2026; do
    OUTFILE="$PARTIAL_DIR/daily_alpha_${yr}.csv"
    if [ -f "$OUTFILE" ] && [ -s "$OUTFILE" ]; then
        n=$(wc -l < "$OUTFILE")
        echo "  $yr: 已存在 ($n 行), 跳过"
        continue
    fi
    
    echo "  $yr: 开始处理..."
    uv run python3 scripts/historical_dim_alpha_v2.py \
        --years $yr \
        --consolidated \
        --parquet-dir data_cache/factors/consolidated \
        --skip-nan-filter \
        --output-dir "$PARTIAL_DIR" \
        --prefix "${yr}_" 2>&1 | tail -5
    echo "  $yr: 完成"
done

echo ""
echo "=== 所有年份处理完成 ==="
ls -lh "$PARTIAL_DIR"/daily_alpha_*.csv 2>/dev/null
