#!/bin/bash
cd /Users/fengzhi/Downloads/git2/analysis_v2
LOG=logs/backfill_2025_$(date +%Y%m%d_%H%M%S).log
echo "Starting 2025 backfill at $(date)" | tee -a "$LOG"
python3 << 'PYEOF' >> "$LOG" 2>&1
import sys
sys.argv = ['analysis-v2', 'factor', 'compute', 'backfill',
             '--mode', 'batch',
             '--start', '2025-01-01',
             '--end', '2025-12-31']
from analysis_v2.cli import main
main()
PYEOF
echo "Finished at $(date)" | tee -a "$LOG"
