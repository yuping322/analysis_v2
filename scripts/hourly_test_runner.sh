#!/bin/bash
set -euo pipefail

PROJECT_DIR="/Users/fengzhi/Downloads/git2/analysis_v2"
LOCKFILE="/tmp/opencode_hourly_test.lock"
REPORT_DIR="docs/hourly_reports"
SCRIPTS_DIR="scripts"

# 防止并发
if ! mkdir "$LOCKFILE" 2>/dev/null; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] 上次运行尚未结束，跳过本轮"
    exit 0
fi
trap 'rm -rf "$LOCKFILE"' EXIT

cd "$PROJECT_DIR"

# 激活虚拟环境
if [ -f .venv/bin/activate ]; then
    source .venv/bin/activate 2>/dev/null || true
elif [ -f .venv312/bin/activate ]; then
    source .venv312/bin/activate 2>/dev/null || true
fi

mkdir -p "$REPORT_DIR"

TIMESTAMP=$(date '+%Y%m%d_%H%M')
RAW_HOUR=$(date '+%H')
# 去掉前导零
HOUR=$((10#$RAW_HOUR))
STRATEGY_INDEX=$((HOUR % 6))

STRATEGY_NAMES=(
    "除零和NaN鲁棒性测试"
    "空数据和边界条件测试"
    "极端值和类型污染测试"
    "并发和缓存一致性测试"
    "时间序列对齐测试"
    "数值稳定性测试"
)

NAME="${STRATEGY_NAMES[$STRATEGY_INDEX]}"
PROMPT_FILE="$SCRIPTS_DIR/test_prompts/strategy_${STRATEGY_INDEX}.txt"
REPORT_FILE="$REPORT_DIR/report_${TIMESTAMP}.md"

if [ ! -f "$PROMPT_FILE" ]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] 错误：提示词文件不存在 $PROMPT_FILE"
    exit 1
fi

PROMPT=$(cat "$PROMPT_FILE")
PROMPT="${PROMPT//\{\{TIMESTAMP\}\}/$TIMESTAMP}"
TEST_FILE="tests/test_hourly_${TIMESTAMP}.py"
PROMPT="${PROMPT//\{\{TEST_FILE\}\}/$TEST_FILE}"

START_EPOCH=$(date +%s)
echo "[$(date '+%Y-%m-%d %H:%M:%S')] 开始策略 [$STRATEGY_INDEX] $NAME"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] 测试文件: $TEST_FILE"

OUTPUT=$(opencode run "$PROMPT" 2>&1)
EXIT_CODE=$?

DURATION=$(( $(date +%s) - START_EPOCH ))

{
  echo "# 每小时自动化测试报告"
  echo ""
  echo "- **时间**: $(date -r "$START_EPOCH" '+%Y-%m-%d %H:%M:%S') → $(date '+%Y-%m-%d %H:%M:%S')"
  echo "- **耗时**: ${DURATION}秒"
  echo "- **策略**: [$STRATEGY_INDEX] $NAME"
  echo "- **测试文件**: $TEST_FILE"
  echo "- **退出码**: $EXIT_CODE"
  echo ""
  echo "---"
  echo ""
  echo '```'
  echo "$OUTPUT"
  echo '```'
} > "$REPORT_FILE"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] 完成，耗时 ${DURATION}秒"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] 报告: $REPORT_FILE"
