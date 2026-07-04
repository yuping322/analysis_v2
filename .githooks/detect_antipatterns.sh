#!/usr/bin/env bash
# Pre-commit hook: detect anti-patterns in scripts/
# AGENTS.md §5c: agent reuse checklist
# This prevents new scripts from bypassing existing facilities.

set -e

RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color
errors=0

check_pattern() {
    local pattern="$1"
    local message="$2"
    local files="$3"
    local matches
    matches=$(rg -n --type py "$pattern" $files 2>/dev/null || true)
    if [ -n "$matches" ]; then
        echo -e "${YELLOW}⚠  $message${NC}"
        echo "$matches" | head -10
        if [ "$(echo "$matches" | wc -l)" -gt 10 ]; then
            echo "  ... and $(echo "$matches" | wc -l) more matches"
        fi
        errors=$((errors + 1))
    fi
}

# Files to check (exclude .venv/, analysis_v2/data/ and analysis_v2/data_download/)
FILES="--glob 'scripts/**' --glob '!scripts/debug/**'"

echo "🔍 Checking for anti-patterns..."

# 1. Direct data source imports (bypassing AutoDataSource)
check_pattern "import akshare|from akshare|import tushare|from tushare|import baostock|from baostock|ts\.set_token|ts\.pro_api" \
    "Direct data source import detected — use AutoDataSource instead" "$FILES"

# 2. Manual IC calculation (bypassing FactorEval)
check_pattern "spearmanr|scipy\.stats\.spearmanr" \
    "Manual Spearman correlation detected — use FactorEval.ic() instead" "$FILES"

# 3. Manual Pearson correlation for IC
check_pattern "\.corr\(|pearsonr" \
    "Manual .corr() detected — use FactorEval.ic() instead" "$FILES"

# 4. Manual parquet traversal (bypassing FactorCache)
check_pattern "pd\.read_parquet.*for|glob.*parquet|iterdir.*parquet" \
    "Direct parquet traversal detected — use FactorCache/StoreManager instead" "$FILES"

# 5. Manual returns calculation (bypassing FactorCache.with_returns())
check_pattern "pct_change\(|\.shift\(\-1\)" \
    "Manual returns calculation (pct_change/shift) detected — use FactorCache.with_returns() instead" "$FILES"

# 6. Manual quantile/group returns (bypassing FactorEval.group_returns())
check_pattern "\.quantile\(|qcut\(|pd\.qcut" \
    "Manual quantile split detected — use FactorEval.group_returns() instead" "$FILES"

if [ $errors -gt 0 ]; then
    echo ""
    echo -e "${RED}❌ Found $errors anti-pattern(s). Review suggestions above.${NC}"
    echo "   See AGENTS.md §5c for the correct facilities."
    exit 1
else
    echo "✅ No anti-patterns found."
fi
