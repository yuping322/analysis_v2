#!/bin/zsh
# consensus_snapshot_collect health check: 每个工作日 17:00 跑一次, 检查今天 partition 是否有数据
# 由 com.example.analysis_v2.consensus-snapshot-healthcheck.plist 加载
# 失败时写 logs/consensus_snapshot_alert.log (后续可挂邮件/webhook)

set -uo pipefail
export PATH="${HOME}/.local/bin:/opt/homebrew/bin:/usr/local/bin:${PATH}"
  # 故意不带 -e: 让 health_check 失败时 exit non-zero, launchd 记 stderr

PROJECT_ROOT="${PROJECT_ROOT:-${0:A:h:h:h}}"
SNAPSHOT_DIR="${PROJECT_ROOT}/data_cache/consensus_snapshots"
LOG="${PROJECT_ROOT}/logs/consensus_snapshot_healthcheck.log"
ALERT="${PROJECT_ROOT}/logs/consensus_snapshot_alert.log"
TS=$(date -Iseconds)
DATE=$(date +%F)

mkdir -p "${PROJECT_ROOT}/logs"

# 工作日才告警; 周末 akshare 不刷新是预期行为
DOW=$(date +%u)
if [[ "${DOW}" -gt 5 ]]; then
  echo "${TS} [skip] weekend (DOW=${DOW}), consensus_snapshot 不刷新是预期" >> "${LOG}"
  exit 0
fi

PARTITION="${SNAPSHOT_DIR}/date=${DATE}/analyst_forecast.parquet"

if [[ ! -f "${PARTITION}" ]]; then
  MSG="${TS} [ALERT] ${DATE} partition MISSING: ${PARTITION} - 检查 collect cron + akshare 是否可达"
  echo "${MSG}" >> "${ALERT}"
  echo "${MSG}" >> "${LOG}"
  exit 1
fi

# 用 uv run 调 python 读 parquet 算行数 (避免本机装 pyarrow)
ROW_COUNT=$(uv run --quiet --project "${PROJECT_ROOT}" python -c "
import pandas as pd, sys
try:
    df = pd.read_parquet(sys.argv[1])
    print(len(df))
except Exception as e:
    print(f'ERR:{e}', file=sys.stderr)
    sys.exit(2)
" "${PARTITION}" 2>/dev/null)

if [[ -z "${ROW_COUNT}" || "${ROW_COUNT}" -le 0 ]]; then
  MSG="${TS} [ALERT] ${DATE} partition EMPTY (rows=${ROW_COUNT}): ${PARTITION}"
  echo "${MSG}" >> "${ALERT}"
  echo "${MSG}" >> "${LOG}"
  exit 1
fi

echo "${TS} [OK] ${DATE} partition rows=${ROW_COUNT}" >> "${LOG}"
exit 0
