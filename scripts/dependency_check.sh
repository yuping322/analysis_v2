#!/usr/bin/env bash
# dependency_check.sh — 验证 evaluation/ 依赖边界
#
# 规则:
#   1. evaluation/statistics/ 不能 import backtesting
#   2. evaluation/gates/ 不能 import backtesting（oos_gate.py 的 lazy import 是唯一例外）
#   3. evaluation/statistics/ 不能 import mining
#
# 用法: scripts/dependency_check.sh

set -euo pipefail

errors=0
check_dir="analysis_v2/evaluation"

echo "=== 依赖边界检查 ==="
echo ""

# Rule 1 + 2: statistics/ + gates/ → backtesting
hits=$(rg -l "from.*backtesting" "$check_dir/statistics/" "$check_dir/gates/" 2>/dev/null || true)
if [ -n "$hits" ]; then
    # Filter out oos_gate.py (known exception)
    innocent=true
    for f in $hits; do
        if [[ "$f" != *"oos_gate.py" ]]; then
            echo "FAIL: statistics/ or gates/ imports backtesting:"
            rg -n "from.*backtesting" "$f"
            innocent=false
            errors=$((errors + 1))
        fi
    done
    if $innocent; then
        echo "OK: gates/oos_gate.py lazy import exception (expected)"
    fi
else
    echo "OK: statistics/ and gates/ do not import backtesting"
fi

# Rule 3: statistics/ → mining
hits2=$(rg -l "from.*mining" "$check_dir/statistics/" 2>/dev/null || true)
if [ -n "$hits2" ]; then
    echo "FAIL: statistics/ imports mining:"
    for f in $hits2; do
        rg -n "from.*mining" "$f"
    done
    errors=$((errors + 1))
else
    echo "OK: statistics/ does not import mining"
fi

echo ""
if [ $errors -eq 0 ]; then
    echo "结果: ✅ 所有依赖边界检查通过"
    exit 0
else
    echo "结果: ❌ $errors 个依赖边界违规"
    exit 1
fi
