"""Run factor recompute with fixes"""
import sys
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logging.getLogger('analysis_v2').setLevel(logging.WARNING)

from analysis_v2.factor_compute.recompute import run_recompute

result = run_recompute(
    start_date='2026-01-06',
    end_date='2026-04-30',
    workers=1,
    force=True,
    skip_alpha=True,
    max_symbols=500,
)
print(f"\nDone: {result}")
