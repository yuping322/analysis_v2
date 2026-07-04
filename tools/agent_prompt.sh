#!/usr/bin/env bash
# tools/agent_prompt.sh — Agent 工作前必读：检查可用设施
# 新 session 启动时自动运行一次，让 Agent 了解基础设施状态。
# 在 AGENTS.md 顶部引用此脚本的输出。

set -e

echo "===== 设施状态 ====="

# CLI domain count
CLI_DOMAINS=$(analysis-v2 --help 2>&1 | grep -cE '^\s{2}\w+' || echo "0")
echo "CLI 命令域数: ${CLI_DOMAINS}"

# Pre-computed factors
FACTOR_COUNT=$(analysis-v2 factor list --json 2>&1 | python3 -c 'import sys,json; print(len(json.load(sys.stdin)))' 2>/dev/null || echo "N/A")
echo "预计算因子: ${FACTOR_COUNT}"

# Market data cache
CACHE_DAYS=$(ls data_cache/market_data/daily/stock_daily/ 2>/dev/null | wc -l || echo "0")
echo "行情缓存: ${CACHE_DAYS} 天"

# API availability
API_OK=$(python3 -c "from analysis_v2.api import do, list_presets; print('OK: ' + ', '.join(list_presets().keys()))" 2>/dev/null || echo "FAIL")
echo "API 可用: ${API_OK}"

# Assess-run light check
ASSESS_OK=$(python3 -c "from analysis_v2.api import factor_availability; a=factor_availability(); print(f'{a[\"Defense\"][\"matched\"]}/{a[\"Defense\"][\"wanted\"]} dims ready')" 2>/dev/null || echo "FAIL")
echo "评估就绪: ${ASSESS_OK}"

echo "====================="
echo ""
echo "⚡ 三条规则:"
echo "  1. 先用 CLI (analysis-v2 --help)，别自己写"
echo "  2. 因子用 FactorCache.get()，别 pd.read_parquet()"
echo "  3. IC 用 FactorEval.ic()，别 scipy.stats.spearmanr"
