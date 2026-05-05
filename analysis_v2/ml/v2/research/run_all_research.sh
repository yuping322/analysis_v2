#!/bin/bash

# 一键运行所有研究脚本
# 使用方法: bash v2/research/run_all_research.sh

set -e  # 遇到错误立即退出

echo "=========================================="
echo "开始运行所有研究脚本"
echo "=========================================="

# 创建输出目录
mkdir -p output/research

# 1. ML vs Rule对比（2024年）
echo ""
echo "=========================================="
echo "1. ML模型 vs Rule Library对比（2024年）"
echo "=========================================="
python3 v2/research/compare_ml_vs_rule.py \
    --data data_cache/ml_data/factors_weekly \
    --date-start 2024-01-01 \
    --date-end 2024-12-31 \
    --n-stocks 50 \
    --out output/research/ml_vs_rule_2024.csv

# 2. 历史回测（2022-2024）
echo ""
echo "=========================================="
echo "2. 历史回测（2022-2024）"
echo "=========================================="
python3 v2/research/backtest_historical.py \
    --data data_cache/ml_data/factors_weekly \
    --out output/research/historical_backtest.csv

# 3. 稳定带分析 - 毛利率
echo ""
echo "=========================================="
echo "3. 稳定带分析 - 毛利率"
echo "=========================================="
python3 v2/research/analyze_stability_band.py \
    --data data_cache/ml_data/factors_weekly \
    --param 毛利率 \
    --values 0.15,0.20,0.25,0.30,0.35,0.40,0.45 \
    --date-start 2024-01-01 \
    --date-end 2024-12-31 \
    --out output/research/stability_毛利率.csv

# 4. 稳定带分析 - ROE
echo ""
echo "=========================================="
echo "4. 稳定带分析 - ROE"
echo "=========================================="
python3 v2/research/analyze_stability_band.py \
    --data data_cache/ml_data/factors_weekly \
    --param ROE \
    --values 0.05,0.08,0.10,0.12,0.15,0.18,0.20 \
    --date-start 2024-01-01 \
    --date-end 2024-12-31 \
    --out output/research/stability_ROE.csv

# 5. 稳定带分析 - EPS
echo ""
echo "=========================================="
echo "5. 稳定带分析 - EPS"
echo "=========================================="
python3 v2/research/analyze_stability_band.py \
    --data data_cache/ml_data/factors_weekly \
    --param EPS \
    --values 0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0 \
    --date-start 2024-01-01 \
    --date-end 2024-12-31 \
    --out output/research/stability_EPS.csv

echo ""
echo "=========================================="
echo "所有研究完成！"
echo "=========================================="
echo ""
echo "结果保存在 output/research/ 目录:"
echo "  - ml_vs_rule_2024.csv (ML vs Rule对比)"
echo "  - historical_backtest.csv (历史回测)"
echo "  - stability_*.csv (稳定带分析)"
echo ""
echo "详细报告:"
echo "  - ml_vs_rule_2024_report.txt"
echo "  - historical_backtest_report.txt"
echo "  - stability_*_report.txt"
echo ""
