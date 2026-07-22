#!/usr/bin/env bash
# scripts/cron/_common.sh — cron 任务共用的 bash helper
#
# 提供给所有 *.sh cron 包装脚本使用的工具函数：
#   - cron_log        信息日志，写到 stdout 和 logs/cron/<script>_<ts>.log
#   - cron_fail       错误日志，写到 stderr
#   - cron_send_webhook_fail   sync 失败兜底上报（CLI 内部已发了，这里做 cron 包装层兜底）
#
# 设计原则：不引入新依赖；不写数据获取逻辑；不 import akshare/tushare。
# 所有数据获取都通过 `analysis-v2 data sync <plan>` 走统一 CLI。

set -uo pipefail

# 项目根目录（scripts/cron/_common.sh → scripts/cron → scripts → root）
CRON_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$CRON_SCRIPT_DIR/../.." && pwd)"
LOG_DIR="$PROJECT_ROOT/logs/cron"
mkdir -p "$LOG_DIR"

# 当前脚本名（去掉 .sh 后缀）
CRON_NAME="$(basename "${BASH_SOURCE[1]:-$0}" .sh)"
CRON_TS="$(date +%Y%m%d_%H%M%S)"
CRON_LOG_FILE="$LOG_DIR/${CRON_NAME}_${CRON_TS}.log"

# 把所有输出 tee 到日志文件
exec > >(tee -a "$CRON_LOG_FILE") 2>&1

cron_log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [$CRON_NAME] INFO  $*"
}

cron_fail() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [$CRON_NAME] ERROR $*" >&2
}

# 在 cron 包装层失败兜底发 webhook
# 用法：cron_send_webhook_fail "plan=daily" "exit_code=1"
cron_send_webhook_fail() {
    local webhook_url="${ANALYSIS_SYNC_WEBHOOK_URL:-}"
    local webhook_level="${ANALYSIS_SYNC_WEBHOOK_LEVEL:-fail}"
    if [[ -z "$webhook_url" || "$webhook_level" == "never" ]]; then
        return 0
    fi

    # 用 python urllib 发 JSON（避免 curl 依赖差异）
    ANALYSIS_SYNC_WEBHOOK_URL="$webhook_url" \
    ANALYSIS_SYNC_WEBHOOK_LEVEL="always" \
    python3 -c "
import json, os, urllib.request, urllib.error, sys
url = os.environ.get('ANALYSIS_SYNC_WEBHOOK_URL', '')
if not url:
    sys.exit(0)
body = json.dumps({
    'event': 'analysis_v2.cron.fail',
    'level': 'fail',
    'payload': {'script': sys.argv[1], 'reason': sys.argv[2] if len(sys.argv) > 2 else ''},
    'timestamp': __import__('datetime').datetime.now().isoformat(),
}, ensure_ascii=False, default=str).encode('utf-8')
req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json'}, method='POST')
try:
    with urllib.request.urlopen(req, timeout=10) as r:
        r.read()
except Exception as e:
    sys.stderr.write(f'webhook send failed: {e}\n')
" "$CRON_NAME" "$*" 2>/dev/null || true
}

# 在 PATH 中确保有 uv / analysis-v2
cron_log "PROJECT_ROOT=$PROJECT_ROOT"
cd "$PROJECT_ROOT"
