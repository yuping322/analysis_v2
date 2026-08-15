#!/bin/zsh
# consensus_snapshot_collect 采集脚本：每个交易日盘后 16:35 CST 触发
# (16:35 错开 news_sentiment 的 16:30, 避免两个进程同时打 akshare)
# 由 com.example.analysis_v2.consensus-snapshot-collect.plist 加载本文件
set -euo pipefail

export PATH="${HOME}/.local/bin:/opt/homebrew/bin:/usr/local/bin:${PATH}"

PROJECT_ROOT="/Users/fengzhi/Downloads/git2/analysis_v2"
cd "${PROJECT_ROOT}"
mkdir -p logs

LOG="logs/consensus_snapshot_collect.log"
DATE=$(date +%F)
TS=$(date -Iseconds)

echo "${TS} collect start (consensus_snapshot, ${DATE})" >> "${LOG}"
uv run python scripts/research_eval/cron_consensus_snapshots.py \
  "${DATE//-/}" \
  --force \
  >> "${LOG}" 2>&1
RC=$?
echo "${TS} collect end (consensus_snapshot, ${DATE}) rc=${RC}" >> "${LOG}"
exit 0
