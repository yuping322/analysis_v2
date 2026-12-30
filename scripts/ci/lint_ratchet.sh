#!/usr/bin/env bash
# Lint/type 债务棘轮：不要求归零，但错误数只能降不能升。
#
# 背景：`ruff check .` 和 `mypy analysis_v2` 在本仓库分别有约 9300 / 2900 条
# 存量错误（构成分析见 docs/plans/lint_typing_debt_20260817.md）。此前它们在
# CI 里是硬失败，且排在 pytest 之前——结果 pytest 从未执行过，CI 完全失去了
# 拦回归的能力。改为棘轮：超过基线才失败，低于基线则提示可以收紧基线。
#
# 用法：
#   scripts/ci/lint_ratchet.sh ruff  9315
#   scripts/ci/lint_ratchet.sh mypy  2861
#
# 降低了错误数之后，请把 .github/workflows/ci.yml 里对应的基线一并调低——
# 这一步是故意手工的，好让基线变化在 diff 里可见。

set -u

tool="${1:?用法: lint_ratchet.sh <ruff|mypy> <baseline>}"
baseline="${2:?用法: lint_ratchet.sh <ruff|mypy> <baseline>}"

# 注意：ruff/mypy 发现错误时退出码非 0，所以先把输出落盘再计数。早先版本写成
# `count=$(ruff ... | grep -c ...) || count=0` 并开了 pipefail，管道整体返回
# ruff 的 1，`|| count=0` 把真实计数覆盖成 0，棘轮永远通过。
out=$(mktemp)
trap 'rm -f "$out"' EXIT

case "$tool" in
ruff)
    # concise 格式每行一条：path:line:col: CODE message
    ruff check . --output-format concise >"$out" 2>/dev/null || true
    pattern='^[^ ]+:[0-9]+:[0-9]+: '
    ;;
mypy)
    # mypy 结尾的 "Found N errors" 不可靠（受 --pretty / note 行影响），数
    # ": error: " 行更稳
    mypy analysis_v2 >"$out" 2>/dev/null || true
    pattern=': error: '
    ;;
*)
    echo "未知工具: $tool（只支持 ruff / mypy）" >&2
    exit 2
    ;;
esac

count=$(grep -cE "$pattern" "$out" || true)

# 空输出（工具没跑起来 / 参数错了）不该被当成"零错误"放过
if [ ! -s "$out" ]; then
    echo "::error::$tool 没有产生任何输出，可能是没装或调用失败。" >&2
    exit 2
fi

echo "$tool: $count 条错误（基线 ${baseline}）"

if [ "$count" -gt "$baseline" ]; then
    echo "::error::$tool 错误数从 $baseline 涨到 ${count}（+$((count - baseline))）。" \
        "本次改动引入了新的 lint/type 错误，请修掉后再提交。"
    exit 1
fi

if [ "$count" -lt "$baseline" ]; then
    echo "::notice::$tool 错误数已降到 ${count}（基线 ${baseline}，少了 $((baseline - count))）。" \
        "请把 .github/workflows/ci.yml 里的基线调低到 ${count}，锁住这次进展。"
fi

exit 0
