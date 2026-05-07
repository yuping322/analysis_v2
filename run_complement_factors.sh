#!/bin/bash
# 补算 2024-2025 年因子（约 165 → 566 因子，负责 900 只股票）
# 使用 Python 3.12 避免 V8 崩溃

cd /Users/fengzhi/Downloads/git2/analysis_v2

# 提取 900 只股票代码（去掉 .XSHE/.XSHG → .SZ/.SH）
SYMBOLS=$(python3 -c "
with open('data_cache/ml_data/factors/2024/factors_20240102.csv') as f:
    next(f)
    syms = []
    for line in f:
        s = line.split(',')[0].strip()
        syms.append(s.replace('.XSHE','.SZ').replace('.XSHG','.SH'))
    print(' '.join(syms))
")

echo "日期范围: 2024-01-02 ~ 2025-12-31"
echo "股票数: $(echo $SYMBOLS | wc -w | tr -d ' ')"
echo "日志: factor_complement.log"
echo ""

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
MPLBACKEND=Agg nohup .venv312/bin/python -m analysis_v2.factor_compute.runner \
  --start-date 2024-01-02 --end-date 2025-12-31 \
  --symbols $SYMBOLS > factor_complement.log 2>&1 &

echo "PID: $!"
echo ""
echo "=== 查看进度 ==="
echo "tail -f factor_complement.log"
echo ""
echo "=== 查看当前因子数和天数 ==="
echo "python3 -c \"
import pandas as pd, glob
for yr in range(2024,2027):
    dates = sorted(glob.glob(f'data_cache/factors/{yr}/*/factors.parquet'))
    if dates:
        df = pd.read_parquet(dates[-1])
        cols = [c for c in df.columns if c not in ('date','symbol') and not c.startswith('raw_')]
        print(f'{yr}: {len(dates)} 天, {len(cols)} 因子')
\""
