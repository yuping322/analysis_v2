#!/bin/zsh
# news_sentiment_collect 采集脚本：每个交易日盘后 16:30 CST 触发
# 由 com.example.analysis_v2.news-sentiment-collect.plist 加载本文件
set -euo pipefail

PROJECT_ROOT="/Users/fengzhi/Downloads/git2/analysis_v2"
cd "${PROJECT_ROOT}"
mkdir -p logs

LOG="logs/news_sentiment_collect.log"
DATE=$(date +%F)
TS=$(date -Iseconds)

echo "${TS} collect start (news_sentiment, ${DATE})" >> "${LOG}"
uv run python scripts/news_sentiment/daily_collect.py \
  --date "${DATE}" \
  --with-sentiment \
  --with-industry \
  --mode rule \
  >> "${LOG}" 2>&1
RC=$?
echo "${TS} collect end (news_sentiment, ${DATE}) rc=${RC}" >> "${LOG}"
exit 0
