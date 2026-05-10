#!/usr/bin/env python3
"""Re-test with detailed diagnostics."""
import subprocess, sys, os, time
from concurrent.futures import ThreadPoolExecutor, as_completed

WORK_DIR = "/Users/fengzhi/Downloads/git2/analysis_v2"
TEST_DATE = "2025-12-30"
STOCKS = ["002001.SZ", "002003.SZ", "002004.SZ", "002006.SZ"]

def run_agent(i, symbol):
    cmd = [
        sys.executable, '-c',
        'from analysis_v2.core import config; config.DEFAULT_DATA_SOURCE="storage"; from analysis_v2.cli import main; main()',
        'factor', 'compute', 'run',
        '--date', TEST_DATE,
        '--symbols', symbol,
    ]
    env = os.environ.copy()
    env['PYTHONPATH'] = WORK_DIR
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd=WORK_DIR, env=env)
    elapsed = time.time() - t0
    return i, symbol, r.returncode, elapsed, r.stderr, r.stdout

def main():
    print(f"Test: 4 agents parallel, NO --force")
    print(f"Date: {TEST_DATE}, Stocks: {STOCKS}")

    # Clean
    import shutil
    shutil.rmtree(f"{WORK_DIR}/data_cache/factors/2025/{TEST_DATE}", ignore_errors=True)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=4) as ex:
        futures = {ex.submit(run_agent, i, s): (i, s) for i, s in enumerate(STOCKS)}
        results = []
        for f in as_completed(futures):
            results.append(f.result())

    total = time.time() - t0
    print(f"\nTotal wall: {total:.1f}s")

    for i, sym, rc, elapsed, stderr, stdout in sorted(results):
        # Extract key info from stderr
        important = []
        for line in stderr.split('\n'):
            if any(kw in line for kw in ['Computing', 'Batch computed', 'merge_and_write',
                                          '跳过', 'success=', '写入', 'ERROR', 'Error',
                                          'Failed', 'Lock', 'lock', 'TIMEOUT', 'No valid',
                                          'Done:']):
                important.append(line.strip())
        print(f"\n--- Agent {i} {sym} (rc={rc}, {elapsed:.1f}s) ---")
        for line in important:
            print(f"  {line}")

    # Check final output
    factor_dir = f"{WORK_DIR}/data_cache/factors/{TEST_DATE[:4]}/{TEST_DATE}"
    if os.path.exists(factor_dir):
        import pandas as pd
        df = pd.read_parquet(f"{factor_dir}/factors.parquet")
        print(f"\n=== Final Output ===")
        print(f"Rows: {len(df)}, Symbols: {sorted(df['symbol'].unique())}")
        print(f"Columns count: {len(df.columns)}")
    else:
        print("\nNo output directory!")

if __name__ == "__main__":
    main()
