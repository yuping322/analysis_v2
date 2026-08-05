#!/bin/zsh
# announcement_pit_collect 采集脚本：每个交易日 3 档 (盘前 08:30 / 盘中 11:00 / 盘后 22:00) 触发
# 由 com.example.analysis_v2.announcement-pit-{0830,1100,2200}.plist 加载本文件.
# Phase 通过 plist Label 后缀辨识; collector 不接 phase 参数 (first_seen_at/started_at 已自带时间戳).
# 错开:
#   news_sentiment 16:30 / consensus_snapshot 16:35 / consensus_snapshot healthcheck 17:00
#   三档都早于 16:30, 不与任何其他 cron 抢 akshare.
set -euo pipefail

export PATH="${HOME}/.local/bin:/opt/homebrew/bin:/usr/local/bin:${PATH}"

PROJECT_ROOT="/Users/fengzhi/Downloads/git2/analysis_v2"
cd "${PROJECT_ROOT}"
mkdir -p logs

LOG="logs/announcement_pit_collect.log"
DATE=$(date +%F)
TS=$(date -Iseconds)

echo "${TS} collect start (announcement_pit, ${DATE})" >> "${LOG}"
uv run python -m scripts.research.announcement_pit.collector \
  --date "${DATE}" \
  --json \
  >> "${LOG}" 2>&1
RC=$?
echo "${TS} collect end (announcement_pit, ${DATE}) rc=${RC}" >> "${LOG}"
exit 0
