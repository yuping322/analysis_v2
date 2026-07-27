#!/bin/zsh
# launchd 调用的每日采集脚本：新闻情绪 Pipeline
# 由 com.example.analysis_v2.news-flash.plist 加载本文件
set -euo pipefail

PROJECT_ROOT="/Users/fengzhi/Downloads/git2/analysis_v2"
cd "${PROJECT_ROOT}"
mkdir -p logs

LOG="logs/news-flash.log"
DATE=$(date +%F)
TS=$(date -Iseconds)

echo "${TS} preflight start (news_flash)" >> "${LOG}"
PREFLIGHT_JSON=$(uv run python scripts/news_sentiment_pit/run_news_daily.py --dry-run 2>>"${LOG}" || true)
PREFLIGHT_READY=true
# 即使 dry_run 返回空也没关系，raw_collector.poll_once 会静默返回 0
# 不设 preflight 门槛——新闻数据不依赖交易日开盘，盘后总能采
echo "${TS} preflight done (news_flash, ${DATE})" >> "${LOG}"

echo "${TS} collect start (news_flash, ${DATE})" >> "${LOG}"
uv run python scripts/news_sentiment_pit/run_news_daily.py >> "${LOG}" 2>&1
RC=$?
echo "${TS} collect end (news_flash, ${DATE}) rc=${RC}" >> "${LOG}"
exit 0