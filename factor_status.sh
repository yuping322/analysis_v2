#!/bin/bash
# 因子计算进度查看
# 用法: bash factor_status.sh

cd /Users/fengzhi/Downloads/git2/analysis_v2

echo "=== 因子进度概览 ==="
for yr in 2024 2025 2026; do
  dirs=$(ls -d data_cache/factors/$yr/*/ 2>/dev/null | wc -l | tr -d ' ')
  [ "$dirs" = "0" ] && continue
  
  # 读第一个和最后一个日期的因子数
  first=$(ls data_cache/factors/$yr/ 2>/dev/null | sort | head -1)
  last=$(ls data_cache/factors/$yr/ 2>/dev/null | sort | tail -1)
  
  # 读最后一个文件的因子数
  stats=$(python3 -c "
import pandas as pd
try:
    df = pd.read_parquet('data_cache/factors/$yr/$last/factors.parquet')
    cols = [c for c in df.columns if c not in ('date','symbol') and not c.startswith('raw_')]
    syms = len(df)
    print(f'{len(cols)}\\t{syms}')
except: print('0\\t0')
" 2>/dev/null)
  
  factors=$(echo $stats | cut -d' ' -f1)
  symbols=$(echo $stats | cut -d' ' -f2)
  
  echo "  $yr : $dirs 天 , $factors 因子 , $symbols 股票/天"
done

echo ""
echo "=== 因子文件大小 ==="
du -sh data_cache/factors/ 2>/dev/null

echo ""
echo "=== 最新日志 ==="
tail -3 factor_complement.log 2>/dev/null || echo "无日志"
