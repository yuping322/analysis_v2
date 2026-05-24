#!/bin/bash
set -e

start_date="2020-01-01"
end_date="2020-12-31"

echo "开始逐日计算因子: $start_date -> $end_date"

python3 -c "
from datetime import datetime, timedelta

start = datetime.strptime('$start_date', '%Y-%m-%d')
end   = datetime.strptime('$end_date',   '%Y-%m-%d')

cur = start
while cur <= end:
    if cur.weekday() < 5:
        print(cur.strftime('%Y-%m-%d'))
    cur += timedelta(days=1)
" | while read -r dt; do
    echo ""
    echo "========================================"
    echo "[$(date '+%H:%M:%S')] 计算 $dt"
    echo "========================================"

    if uv run analysis-v2 factor-batch --start-date "$dt" --end-date "$dt"; then
        echo "[$dt] ✓ 完成"
    else
        echo "[$dt] ✗ 失败 (退出码=$?)"
    fi
done

echo ""
echo "全部完成!"
