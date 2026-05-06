"""
全量因子回算 — 按年份分批计算
"""
import sys, os, time, subprocess

os.chdir("/Users/fengzhi/Downloads/git2/analysis_v2")
PROJECT = os.getcwd()

# Years to compute (2005~2024 are completely missing)
YEAR_RANGES = [
    ("2005-01-01", "2009-12-31"),
    ("2010-01-01", "2014-12-31"),
    ("2015-01-01", "2019-12-31"),
    ("2020-01-01", "2021-12-31"),
    ("2022-01-01", "2024-12-31"),
]

total_start = time.time()
for i, (start, end) in enumerate(YEAR_RANGES):
    logfile = f"factor_run_{start}_{end}.log"
    cmd = f".venv/bin/python -m analysis_v2.factor_compute.runner --start-date {start} --end-date {end} > {logfile} 2>&1"
    print(f"[{i+1}/{len(YEAR_RANGES)}] Computing factors {start} ~ {end}...", flush=True)
    t0 = time.time()
    ret = os.system(cmd)
    elapsed = time.time() - t0
    # Count successes
    success = 0
    with open(logfile) as f:
        for line in f:
            if "'status': 'success'" in line:
                success += 1
    print(f"  Done in {elapsed:.0f}s, {success} dates computed", flush=True)

total = time.time() - total_start
print(f"\nALL DONE in {total:.0f}s ({total/60:.0f} min)")
