#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# 1. 克隆仓库到 /tmp（ext4 文件系统，支持 unlink）
REPO_DIR="/tmp/analysis_repo"
TASK_ID="factor-validation-$(date +%Y%m%d-%H%M)"
WORKTREE_DIR="/tmp/wt-${TASK_ID}"

echo "=== Step 1: Setup repository ==="
if [ ! -d "$REPO_DIR/.git" ]; then
    git clone "$SCRIPT_DIR" "$REPO_DIR" 2>&1 | head -20
    cd "$REPO_DIR" && git config user.email "agent@local" && git config user.name "Agent"
fi

git config --global --add safe.directory "$REPO_DIR"
cd "$REPO_DIR"

# 2. 清理残留 worktree
echo "=== Step 2: Clean up old worktrees ==="
git worktree remove "$WORKTREE_DIR" 2>/dev/null || true
git branch -D "$TASK_ID" 2>/dev/null || true

# 3. 基于最新 main 创建独立 worktree
echo "=== Step 3: Create new worktree ==="
git fetch origin main 2>&1 || true
git worktree add -b "$TASK_ID" "$WORKTREE_DIR" origin/main 2>&1 || {
    echo "Failed to create worktree, attempting fallback..."
    git worktree add "$WORKTREE_DIR" origin/main 2>&1 || {
        echo "ERROR: Could not create worktree, aborting"
        exit 1
    }
}

# 4. 进入 worktree 工作目录
cd "$WORKTREE_DIR"
echo "=== Working in: $(pwd) ==="

# 5. Copy the validation script and adjust WORKSPACE
cp "$SCRIPT_DIR/run_factor_validation.py" .
sed -i.bak "s|^WORKSPACE = .*|WORKSPACE = \"$WORKTREE_DIR\"|" run_factor_validation.py
python3 run_factor_validation.py || echo "Validation script finished with errors"

# Copy report back to the original repo's docs folder
REPORT_FILE=$(ls -1 docs/factor-validation-*.md 2>/dev/null | tail -1 || true)
if [ -n "$REPORT_FILE" ] && [ -f "$REPORT_FILE" ]; then
    echo "Report generated: $REPORT_FILE"
    cp -v "$REPORT_FILE" "$SCRIPT_DIR/docs/"
else
    echo "WARNING: No report file generated"
fi

# Cleanup
echo "=== Step 6: Cleanup ==="
git -C "$REPO_DIR" worktree remove "$WORKTREE_DIR" 2>/dev/null || true
git -C "$REPO_DIR" branch -D "$TASK_ID" 2>/dev/null || true
rm -rf "$WORKTREE_DIR" 2>/dev/null || true

echo "=== Task complete! ==="
