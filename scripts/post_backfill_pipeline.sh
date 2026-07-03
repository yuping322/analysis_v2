#!/bin/bash
# ============================================================
# Post-Backfill Pipeline: merge → analysis
# Run AFTER all 7 backfills complete
# Launch via: bash scripts/post_backfill_pipeline.sh
# ============================================================
set -e
cd /Users/fengzhi/Downloads/git2/analysis_v2

LOG_DIR="logs/factor_batch"
mkdir -p "$LOG_DIR"
LOGFILE="${LOG_DIR}/post_backfill_$(date +%Y%m%d_%H%M%S).log"

log() {
    echo "[$(date '+%H:%M:%S')] $1" | tee -a "$LOGFILE"
}

log "=== Post-Backfill Pipeline Started ==="
log "Project: $(pwd)"

# ── Step 1: Wait for all backfill tmux sessions ──
log "Step 1: Waiting for backfill sessions to complete..."
for s in backfill_2017 backfill_2018 backfill_2019 backfill_2020 backfill_2021 backfill_2022 backfill_2023; do
    while tmux has-session -t "$s" 2>/dev/null; do
        sleep 30
    done
    log "  ✅ $s completed"
done

# ── Step 2: Merge factor parquets ──
log ""
log "Step 2: Merging factor parquets for 2017-2026..."
python scripts/merge_factor_parquets.py \
    --years 2017 2018 2019 2020 2021 2022 2023 2024 2025 2026 \
    --overwrite 2>&1 | tee -a "$LOGFILE"

log "  ✅ Merge complete"

# ── Step 3: Verify merged data ──
log ""
log "Step 3: Verifying merged data..."
python3 -c "
import pandas as pd
from pathlib import Path
d = Path('data_cache/ml_data/factors_all')
for y in range(2017, 2027):
    p = d / str(y)
    if p.exists():
        files = sorted(p.glob('*.parquet'))
        if files:
            df = pd.read_parquet(files[0])
            has_future = 'future_return_1d' in df.columns
            print(f'  {y}: {len(files)} files, {len(df.columns)} cols, future_return_1d={has_future}')
" 2>&1 | tee -a "$LOGFILE"

# ── Step 4: Run historical alpha analysis ──
log ""
log "Step 4: Running historical dimension alpha analysis..."
python scripts/historical_dim_alpha_v2.py \
    --years 2017 2018 2019 2020 2021 2022 2023 2024 2025 2026 \
    --output-dir data_cache/temp/evaluation/market_analysis/v2_full_analysis \
    --consolidated \
    --max-dim-factors 20 \
    --skip-nan-filter 2>&1 | tee -a "$LOGFILE"

log "  ✅ Analysis complete"

# ── Step 5: Show summary ──
log ""
log "Step 5: Summary results:"
cat data_cache/temp/evaluation/market_analysis/v2_full_analysis/historical_alpha_summary_v2.csv 2>/dev/null \
    | python3 -c "
import sys
lines = sys.stdin.readlines()
if lines:
    headers = lines[0].strip().split(',')
    for line in lines[1:]:
        parts = line.strip().split(',')
        if len(parts) >= 6:
            dim = parts[0][:25]
            has_alpha = '✅' if float(parts[5]) > 0 else '❌'
            print(f'  {dim:<25s} → positive months={parts[3]:>2s}/{parts[2]:>2s} {has_alpha}')
" 2>&1 | tee -a "$LOGFILE"

log ""
log "=== ALL DONE at $(date) ==="
log "Results: data_cache/temp/evaluation/market_analysis/v2_full_analysis/"
