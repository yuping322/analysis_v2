#!/usr/bin/env bash
# Run from a checkout with the original analysis_v2 data_cache mounted.
# CI accepts an HTTPS tar.gz of market_data/ pinned by ANALYSIS_HISTORY_SHA256.
# Never create synthetic partitions or count skipped tests as a successful audit.
set -euo pipefail
cd "$(dirname "$0")/../.."
report=$(mktemp)
trap 'rm -f "$report"' EXIT
export ANALYSIS_SKIP_TEST_FIXTURE=1
.venv/bin/python -m pytest -p no:cacheprovider --no-cov --timeout=120 \
    -m private_history --junitxml="$report" \
    tests/data_download/test_adj_factor_schema_fix.py \
    tests/test_sentiment_cycle_data_pipeline.py tests/test_stock_pool_pit.py
.venv/bin/python - "$report" <<'PY'
import sys
from xml.etree import ElementTree

cases = ElementTree.parse(sys.argv[1]).findall(".//testcase")
skipped = [c.get("name") for c in cases if c.find("skipped") is not None]
if not cases or skipped:
    raise SystemExit(f"Private history incomplete ({len(cases)} collected, skipped {skipped})")
PY
