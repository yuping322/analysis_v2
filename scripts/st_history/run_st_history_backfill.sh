#!/bin/zsh
# st_history 每日 PIT backfill: 工作日 17:30 CST 触发
# (17:30 错开 announcement_pit 三档 + news_sentiment 16:30 + consensus_snapshot 16:35/17:00,
#  保证当 akshare / tushare 不与任何其他 cron 抢)
# 由 com.example.analysis_v2.st-history-backfill.plist 加载本文件.
set -euo pipefail

export PATH="${HOME}/.local/bin:/opt/homebrew/bin:/usr/local/bin:${PATH}"

PROJECT_ROOT="/Users/fengzhi/Downloads/git2/analysis_v2"
cd "${PROJECT_ROOT}"
mkdir -p logs

LOG="logs/st_history_backfill.log"
DATE=$(date +%F)
TS=$(date -Iseconds)

echo "${TS} backfill start (st_history, ${DATE})" >> "${LOG}"
uv run python -m scripts.research.st_history_backfill \
  --date "${DATE}" \
  --json \
  >> "${LOG}" 2>&1
RC=$?
echo "${TS} backfill end (st_history, ${DATE}) rc=${RC}" >> "${LOG}"
exit 0
