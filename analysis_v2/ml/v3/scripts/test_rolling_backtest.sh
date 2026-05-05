#!/bin/bash
# 测试滚动回测框架
# 用法：bash v3/scripts/test_rolling_backtest.sh

set -e

echo "=========================================="
echo "测试 V3 滚动回测框架"
echo "=========================================="
echo ""

# 检查数据目录
echo "[1/4] 检查数据目录..."
if [ ! -d "data/factors" ]; then
    echo "❌ 数据目录不存在：data/factors"
    echo "   请先运行数据准备脚本"
    exit 1
fi

# 统计数据文件
n_files=$(find data/factors -name "factors_*.csv" | wc -l)
echo "✓ 找到 $n_files 个因子文件"

if [ $n_files -lt 10 ]; then
    echo "⚠️  数据文件较少，可能无法完成完整回测"
fi

echo ""

# 检查因子配置
echo "[2/4] 检查因子配置..."
if [ ! -f "v3/common/factor_config.py" ]; then
    echo "❌ 因子配置文件不存在：v3/common/factor_config.py"
    exit 1
fi

echo "✓ 因子配置文件存在"
echo ""

# 运行快速测试（只测试 2 个月）
echo "[3/4] 运行快速测试（2026-01-01 ~ 2026-02-28）..."
echo "   参数：--model-type ridge --retrain-freq M"
echo ""

python3 v3/pipelines/rolling_backtest.py \
    --start 2026-01-01 \
    --end 2026-02-28 \
    --train-window-months 24 \
    --gap-months 1 \
    --retrain-freq M \
    --model-type ridge \
    --top-k 50 \
    --ema-halflife 3 \
    --min-holding-days 5 \
    --turnover-cap 0.3

echo ""
echo "[4/4] 检查输出文件..."

if [ ! -d "output/v3/rolling_backtest" ]; then
    echo "❌ 输出目录不存在"
    exit 1
fi

# 统计输出文件
n_summary=$(find output/v3/rolling_backtest -name "rolling_summary_*.json" | wc -l)
n_performance=$(find output/v3/rolling_backtest -name "rolling_performance_*.csv" | wc -l)
n_weights=$(find output/v3/rolling_backtest -name "rolling_weights_*.csv" | wc -l)
n_ic=$(find output/v3/rolling_backtest -name "rolling_ic_series_*.csv" | wc -l)

echo "✓ 输出文件："
echo "  - 摘要文件：$n_summary"
echo "  - 净值文件：$n_performance"
echo "  - 权重文件：$n_weights"
echo "  - IC 序列：$n_ic"

if [ $n_summary -eq 0 ]; then
    echo "❌ 未生成摘要文件"
    exit 1
fi

echo ""
echo "=========================================="
echo "✅ 测试通过！"
echo "=========================================="
echo ""
echo "下一步："
echo "  1. 运行完整回测："
echo "     python3 v3/pipelines/rolling_backtest.py --start 2024-01-01 --end 2026-04-30"
echo ""
echo "  2. 查看对比结果："
echo "     python3 v3/scripts/compare_methods.py"
echo ""
echo "  3. 对比 LightGBM："
echo "     python3 v3/pipelines/rolling_backtest.py --model-type gbm"
echo ""
