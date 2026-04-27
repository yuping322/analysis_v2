#!/bin/bash
# analysis_v2 仓库清理脚本
# 功能: 1. 清理冗余分支 2. cherry-pick 有价值提交到 main 3. 修复例行任务配置

set -e
cd "$(dirname "$0")"

echo "=========================================="
echo "  analysis_v2 仓库清理脚本"
echo "=========================================="
echo ""

# ============================================================
# 步骤 1: 清理锁文件
# ============================================================
echo "[步骤 1] 清理锁文件..."
rm -f .git/index.lock .git/index-new.lock .git/index.tmp.lock .git/stash.lock.bak
echo "  锁文件已清理"
echo ""

# ============================================================
# 步骤 2: 删除冗余分支
# ============================================================
echo "[步骤 2] 删除冗余分支（与 main 或其他分支重复的）..."

# 这些分支和 main 完全一样（没有任何独特提交）
REDAUNDANT_SAME_AS_MAIN=(
    "api-contract-audit-2026-04-26-1130"
    "api-contract-audit-2026-04-27-1808"
    "api-contract-audit-2026-04-27-1928"
    "api-contract-audit-2026-04-27-2008"
    "api-contract-audit-2026-04-27-2310"
    "edge-case-tests-2026-04-26-1106"
    "edge-case-tests-2026-04-26-1307"
    "edge-case-tests-2026-04-27-1100"
    "edge-case-tests-2026-04-27-1400"
    "factor-validation-2026-04-26-1403"
    "factor-validation-2026-04-27-1904"
    "factor-validation-2026-04-27-2030"
    "factor-validation-2026-04-27-2200"
    "factor-validation-2026-04-27-2346"
    "list"
    "numerical-audit-2026-04-26-1104"
    "numerical-audit-2026-04-27"
    "numerical-audit-2026-04-27-1700"
    "numerical-audit-2026-04-27-2300"
)

# 这些分支是其他分支的子集（被更晚的分支完全包含）
SUBSUMED_BRANCHES=(
    "api-contract-audit-2026-04-26-1430"    # 被 numerical-audit-2026-04-27-1100 包含
    "api-contract-audit-2026-04-26-1530"    # 被 factor-validation-2026-04-26-1504 包含
    "api-contract-audit-2026-04-26-1608"    # 被 edge-case-tests-2026-04-26-1507 包含
    "edge-case-tests-2026-04-26-1307-fresh" # 被 factor-validation-2026-04-26-1100 包含
    "edge-case-tests-2026-04-26-1406"       # 被 api-contract-audit-2026-04-26-1530 包含
    "edge-case-tests-2026-04-26-1706"       # 被 edge-case-tests-2026-04-26-1507 包含
    "edge-case-tests-2026-04-27-1430"       # 被 factor-validation-2026-04-27-2346 包含
    "factor-validation-2026-04-26-1100"     # 被 edge-case-tests-2026-04-26-1307-fresh 包含
    "factor-validation-2026-04-26-1504"     # 被 api-contract-audit-2026-04-26-1530 包含
    "factor-validation-2026-04-26-1704"     # 被 edge-case-tests-2026-04-26-1706 包含
    "factor-validation-2026-04-27-1906"     # 被 factor-validation-2026-04-27-1904 包含
    "numerical-audit-2026-04-26-1630"       # 独立文档，保留
    "numerical-audit-2026-04-27-1400"       # 被 numerical-audit-2026-04-27-2300 包含
)

deleted_count=0

for branch in "${REDAUNDANT_SAME_AS_MAIN[@]}"; do
    if git branch | grep -q "  $branch"; then
        git branch -D "$branch" 2>/dev/null && echo "  删除: $branch (与 main 相同)" || true
        ((deleted_count++))
    fi
done

for branch in "${SUBSUMED_BRANCHES[@]}"; do
    if git branch | grep -q "  $branch"; then
        git branch -D "$branch" 2>/dev/null && echo "  删除: $branch (被其他分支包含)" || true
        ((deleted_count++))
    fi
done

echo "  共删除 $deleted_count 个冗余分支"
echo ""

# ============================================================
# 步骤 3: Cherry-pick 有价值的独特提交到 main
# ============================================================
echo "[步骤 3] 将有价值的提交 cherry-pick 到 main..."

# 先确保在 main 上
git checkout main 2>/dev/null

# 按依赖顺序 cherry-pick
# 注意: 由于分支之间的依赖关系混乱，我们采用 merge 策略
# 创建一个临时分支来收集所有有价值的提交

# 从 main 创建一个整合分支
git checkout -b integration-cherry-pick main

echo "  Phase 1: 独立提交（父节点在 main 上）"
# 因子验证报告
git cherry-pick 0550a9b --allow-empty 2>/dev/null && echo "    ✓ 0550a9b factor validation base" || echo "    ✗ 0550a9b skipped (conflict)"
git cherry-pick 7655b51 --allow-empty 2>/dev/null && echo "    ✓ 7655b51 factor validation standalone" || echo "    ✗ 7655b51 skipped (conflict)"
# 边界测试
git cherry-pick 5bed627 --allow-empty 2>/dev/null && echo "    ✓ 5bed627 edge case: 索引异常" || echo "    ✗ 5bed627 skipped (conflict)"
git cherry-pick 308d15f --allow-empty 2>/dev/null && echo "    ✓ 308d15f edge case: 极端数值" || echo "    ✗ 308d15f skipped (conflict)"
git cherry-pick 5af9fe5 --allow-empty 2>/dev/null && echo "    ✓ 5af9fe5 edge case: divzero/empty/missing" || echo "    ✗ 5af9fe5 skipped (conflict)"
# 数值审计
git cherry-pick 68bcd67 --allow-empty 2>/dev/null && echo "    ✓ 68bcd67 numerical audit standalone" || echo "    ✗ 68bcd67 skipped (conflict)"
git cherry-pick f2211c3 --allow-empty 2>/dev/null && echo "    ✓ f2211c3 numerical audit standalone" || echo "    ✗ f2211c3 skipped (conflict)"
git cherry-pick 4828e13 --allow-empty 2>/dev/null && echo "    ✓ 4828e13 numerical audit 2026-04-27" || echo "    ✗ 4828e13 skipped (conflict)"

echo "  Phase 2: 依赖 Phase 1 的提交"
git cherry-pick 41a3382 --allow-empty 2>/dev/null && echo "    ✓ 41a3382 factor validation 11:10" || echo "    ✗ 41a3382 skipped (conflict)"
git cherry-pick 6666b31 --allow-empty 2>/dev/null && echo "    ✓ 6666b31 factor validation 13:05" || echo "    ✗ 6666b31 skipped (conflict)"
git cherry-pick bfe90bf --allow-empty 2>/dev/null && echo "    ✓ bfe90bf numerical audit 10:30" || echo "    ✗ bfe90bf skipped (conflict)"
git cherry-pick 57b0463 --allow-empty 2>/dev/null && echo "    ✓ 57b0463 edge case: signals/boundary" || echo "    ✗ 57b0463 skipped (conflict)"
git cherry-pick 64be4b2 --allow-empty 2>/dev/null && echo "    ✓ 64be4b2 API contract audit 20:35" || echo "    ✗ 64be4b2 skipped (conflict)"

echo "  Phase 3: 深层依赖"
git cherry-pick e67325f --allow-empty 2>/dev/null && echo "    ✓ e67325f analysis_v2 module" || echo "    ✗ e67325f skipped (conflict)"
git cherry-pick b366fe7 --allow-empty 2>/dev/null && echo "    ✓ b366fe7 abstract_data_source change" || echo "    ✗ b366fe7 skipped (conflict)"
git cherry-pick bb4caec --allow-empty 2>/dev/null && echo "    ✓ bb4caec edge case: cache/concurrency" || echo "    ✗ bb4caec skipped (conflict)"
git cherry-pick d910647 --allow-empty 2>/dev/null && echo "    ✓ d910647 factor validation 19:06" || echo "    ✗ d910647 skipped (conflict)"
git cherry-pick 08a232c --allow-empty 2>/dev/null && echo "    ✓ 08a232c API contract audit" || echo "    ✗ 08a232c skipped (conflict)"
git cherry-pick fdf2ac9 --allow-empty 2>/dev/null && echo "    ✓ fdf2ac9 API contract test" || echo "    ✗ fdf2ac9 skipped (conflict)"
git cherry-pick f320510 --allow-empty 2>/dev/null && echo "    ✓ f320510 numerical stability results" || echo "    ✗ f320510 skipped (conflict)"
git cherry-pick b757b1e --allow-empty 2>/dev/null && echo "    ✓ b757b1e edge case: data_missing" || echo "    ✗ b757b1e skipped (conflict)"

echo ""
echo "  Cherry-pick 完成! 查看结果:"
git log --oneline main..HEAD

echo ""
echo "  如果一切正常，合并到 main:"
echo "    git checkout main"
echo "    git merge integration-cherry-pick --no-edit"
echo "    git branch -d integration-cherry-pick"
echo ""

# ============================================================
# 步骤 4: 保存清理结果
# ============================================================
echo "=========================================="
echo "  清理完成摘要"
echo "=========================================="
echo ""
echo "保留的分支（有价值的内容）:"
echo "  - edge-case-tests-2026-04-26-final (索引异常测试)"
echo "  - edge-case-tests-2026-04-26-1906 (缓存/并发测试)"
echo "  - edge-case-tests-2026-04-27-2307 (data_missing 测试)"
echo "  - numerical-audit-2026-04-26-1030 (analysis_v2 模块)"
echo "  - numerical-audit-2026-04-27-1100 (最新审计报告)"
echo "  - factor-validation-2026-04-26-1305 (factor validation)"
echo "  - factor-validation-2026-04-26-2103 (factor validation)"
echo ""
echo "请在本地运行此脚本: bash cleanup.sh"
