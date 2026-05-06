import sys, os, time, subprocess, logging
os.chdir("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, ".")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_900")

symbols = []
with open("data_cache/ml_data/factors/2024/factors_20240102.csv") as f:
    next(f)
    for line in f:
        sym = line.split(",")[0].strip().replace(".XSHE", ".SZ").replace(".XSHG", ".SH")
        symbols.append(sym)
logger.info(f"Loaded {len(symbols)} symbols")

from analysis_v2.factor_compute.runner import _generate_date_range

dates = _generate_date_range("2024-01-02", "2026-04-30")
dates = list(reversed(dates))
logger.info(f"Date range (newest first): {dates[0]} ~ {dates[-1]} ({len(dates)} trading days)")

# Write symbols to temp file for each run
sym_file = "/tmp/factors_900_symbols.txt"
with open(sym_file, "w") as f:
    for s in symbols:
        f.write(s + "\n")

helper = "/tmp/run_factors_900_helper.py"
with open(helper, "w") as f:
    f.write(r'''import sys, os, json, warnings; warnings.filterwarnings("ignore")
os.chdir("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, ".")
date = sys.argv[1]
with open("/tmp/factors_900_symbols.txt") as fh:
    syms = [l.strip() for l in fh if l.strip()]
from analysis_v2.factor_compute.runner import compute_factors
r = compute_factors(date, syms)
status = r.get("status", "error")
meta = r.get("meta", {})
print(json.dumps({"status": status, "date": date, "symbols": meta.get("symbol_count",0), "factors": meta.get("factor_count",0)}))
''')

total_start = time.time()
success = 0
for i, date in enumerate(dates):
    t0 = time.time()
    env = os.environ.copy()
    for k in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
        env.pop(k, None)
    env["MPLBACKEND"] = "Agg"
    try:
        r = subprocess.run(
            [sys.executable, helper, date],
            capture_output=True, text=True, timeout=3600, env=env,
        )
        elapsed = time.time() - t0
        out = r.stdout.strip().split("\n")[-1]
        try:
            result = json.loads(out)
            if result["status"] == "success":
                success += 1
                logger.info(f"[{i+1}/{len(dates)}] {date}: {result['symbols']} syms, {result['factors']} factors ({elapsed:.1f}s)")
            else:
                logger.warning(f"[{i+1}/{len(dates)}] {date}: FAILED ({elapsed:.1f}s)")
        except:
            logger.warning(f"[{i+1}/{len(dates)}] {date}: bad output ({elapsed:.1f}s)")
    except subprocess.TimeoutExpired:
        logger.warning(f"[{i+1}/{len(dates)}] {date}: TIMEOUT (>300s)")
    except Exception as e:
        logger.error(f"[{i+1}/{len(dates)}] {date}: ERROR {e}")

total = time.time() - total_start
logger.info(f"\n=== DONE: {success}/{len(dates)} dates, {total:.0f}s ({total/60:.1f}min) ===")
