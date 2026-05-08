import sys, os, time, logging
os.chdir("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, ".")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.FileHandler("factor_900_direct.log"), logging.StreamHandler()])
logger = logging.getLogger("run_900")

symbols = []
with open("data_cache/ml_data/factors/2024/factors_20240102.csv") as f:
    next(f)
    for line in f:
        sym = line.split(",")[0].strip().replace(".XSHE", ".SZ").replace(".XSHG", ".SH")
        symbols.append(sym)
logger.info(f"Loaded {len(symbols)} symbols")

from analysis_v2.factor_compute.runner import _generate_date_range, compute_factors

dates = list(reversed(_generate_date_range("2024-01-02", "2025-12-31")))
logger.info(f"Dates (newest first): {len(dates)}")

total_start = time.time()
success = 0

for i, date in enumerate(dates):
    t0 = time.time()
    try:
        result = compute_factors(date, symbols)
        elapsed = time.time() - t0
        if result.get("status") == "success":
            meta = result.get("meta", {})
            success += 1
            logger.info(f"[{i+1}/{len(dates)}] {date}: {meta.get('symbol_count',0)} syms, {meta.get('factor_count',0)} factors ({elapsed:.0f}s)")
        else:
            logger.warning(f"[{i+1}/{len(dates)}] {date}: FAILED - {result.get('reason', 'unknown')} ({elapsed:.0f}s)")
    except Exception as e:
        logger.error(f"[{i+1}/{len(dates)}] {date}: ERROR - {e}")

total = time.time() - total_start
logger.info(f"DONE: {success}/{len(dates)} dates, {total:.0f}s ({total/60:.1f}min)")
