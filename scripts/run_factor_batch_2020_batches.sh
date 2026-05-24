#!/bin/bash
set -e

batches=(
  "2020-01-01 2020-06-30"
  "2020-07-01 2020-12-31"
)

echo "开始分批计算 2020 年因子"
echo "共 ${#batches[@]} 批"
echo ""

for batch in "${batches[@]}"; do
  read -r start end <<< "$batch"
  echo "========================================"
  echo "[$(date '+%H:%M:%S')] 批次: $start ~ $end"
  echo "========================================"

  if uv run analysis-v2 factor-batch --start-date "$start" --end-date "$end"; then
    echo "[$start ~ $end] ✓ 完成"
  else
    echo "[$start ~ $end] ✗ 失败"
    exit 1
  fi
  echo ""
done

echo "全部完成!"
