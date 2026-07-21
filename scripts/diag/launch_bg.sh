#!/bin/bash
# 在后台启动一个修复任务，独立的进程组，不受 exec_command 关闭影响
# 用法: launch_bg.sh <category> <start-date> <end-date> [workers]
CATEGORY="$1"
START="$2"
END="$3"
WORKERS="${4:-3}"
cd /Users/fengzhi/Downloads/git2/analysis_v2

# 用 setsid 完全脱离当前会话 + nohup 忽略挂断
setsid nohup bash scripts/diag/run_fix_batch.sh "$CATEGORY" "$START" "$END" "$WORKERS" \
    < /dev/null > /dev/null 2>&1 &
PID=$!
echo "Launched: cat=$CATEGORY $START..$END workers=$WORKERS PID=$PID"
