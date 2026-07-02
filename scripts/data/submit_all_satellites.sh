#!/usr/bin/env bash
# 逐个执行卫星策略 eval submit
# 输出证书和账本记录
set -euo pipefail

echo "=========================================="
echo " S1 PEAD — eval submit"
echo "=========================================="
analysis-v2 evaluation submit --factor PEAD_S1 --pool ZZ800 --start 2015-01-01 || true

echo ""
echo "=========================================="
echo " S2 INSIDER — eval submit"
echo "=========================================="
analysis-v2 evaluation submit --factor INSIDER_S2 --pool ZZ800 --start 2015-01-01 || true

echo ""
echo "=========================================="
echo " S3 REPO — eval submit"
echo "=========================================="
analysis-v2 evaluation submit --factor REPO_S3 --pool ZZ800 --start 2015-01-01 || true

echo ""
echo "=========================================="
echo " S4 REVERSAL — eval submit (预期 FAIL)"
echo "=========================================="
analysis-v2 evaluation submit --factor RETAIL_REVERSAL_S4 --pool ZZ800 --start 2015-01-01 || true

echo ""
echo "=========================================="
echo " 账本记录"
echo "=========================================="
analysis-v2 evaluation ledger --tail 10
