#!/bin/zsh
# launchd 调用的采集脚本：09:25:30 触发；auction_0925 标签
# 由 com.example.analysis_v2.auction-0925.plist 加载本文件
set -euo pipefail

PROJECT_ROOT="/Users/fengzhi/Downloads/git2/analysis_v2"
cd "${PROJECT_ROOT}"
mkdir -p logs

LOG="logs/auction_minute_data.log"
DATE=$(date +%F)
TS=$(date -Iseconds)

echo "${TS} preflight start (auction_0925)" >> "${LOG}"
PREFLIGHT_JSON=$(uv run python scripts/auction_minute_data/pipeline.py preflight 2>>"${LOG}" || true)
PREFLIGHT_READY=$(echo "${PREFLIGHT_JSON}" | python3 -c 'import json,sys;d=json.loads(sys.stdin.read() or "{}");print(d.get("ready", False))' 2>>"${LOG}" || echo "False")

if [ "${PREFLIGHT_READY}" != "True" ]; then
  echo "${TS} preflight NOT ready; auction_0925 ${DATE} marked as 缺日" >> "${LOG}"
  exit 0
fi

echo "${TS} collect start (auction_0925, ${DATE})" >> "${LOG}"
uv run python scripts/auction_minute_data/pipeline.py collect \
  --date "${DATE}" --label auction_0925 --provider tencent >> "${LOG}" 2>&1
RC=$?
echo "${TS} collect end (auction_0925, ${DATE}) rc=${RC}" >> "${LOG}"
exit 0
