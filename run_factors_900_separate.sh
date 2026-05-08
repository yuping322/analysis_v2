#!/bin/bash
# 单独跑 900 只股票的全量因子（与主进程互补覆盖）
# 主进程在算全部 5249 只，这个进程只算 CSV 里的 900 只
# 两个进程会写相同目录，但 FileLock 保证不会相互覆盖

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

echo "股票数: $(echo $SYMBOLS | wc -w | tr -d ' ')"
echo "日志: factor_900.log"
echo ""

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
MPLBACKEND=Agg nohup .venv312/bin/python -m analysis_v2.factor_compute.runner \
  --start-date 2024-01-02 --end-date 2025-12-31 \
  --symbols $SYMBOLS > factor_900.log 2>&1 &

echo "PID: $!"
echo ""
echo "查看进度:"
echo "  tail -f factor_900.log"
echo ""
echo "查看总体进度:"
echo "  bash factor_status.sh"
