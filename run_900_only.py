import sys, os, time, subprocess
os.chdir("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, ".")

symbols = []
with open("data_cache/ml_data/factors/2024/factors_20240102.csv") as f:
    next(f)
    for line in f:
        sym = line.split(",")[0].strip().replace(".XSHE", ".SZ").replace(".XSHG", ".SH")
        symbols.append(sym)
print(f"900 symbols loaded")

sym_file = "/tmp/factors_900_syms.txt"
with open(sym_file, "w") as f:
    for s in symbols:
        f.write(s + "\n")

helper = "/tmp/run_900_only_helper.py"
with open(helper, "w") as f:
    f.write(r'''import sys, os, json, warnings; warnings.filterwarnings("ignore")
os.chdir("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, ".")
date = sys.argv[1]
with open("/tmp/factors_900_syms.txt") as fh:
    syms = [l.strip() for l in fh if l.strip()]
from analysis_v2.factor_compute.runner import compute_factors
r = compute_factors(date, syms)
meta = r.get("meta", {})
print(json.dumps({"status": r.get("status","error"), "date": date,
    "symbols": meta.get("symbol_count",0), "factors": meta.get("factor_count",0)}))
''')

from analysis_v2.factor_compute.runner import _generate_date_range
dates = list(reversed(_generate_date_range("2024-01-02", "2025-12-31")))
print(f"Dates (newest first): {len(dates)}")

LOG = "factor_900.log"
total_start = time.time()
success = 0

env = os.environ.copy()
for k in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    env.pop(k, None)
env["MPLBACKEND"] = "Agg"
PYTHON = sys.executable

for i, date in enumerate(dates):
    t0 = time.time()
    try:
        r = subprocess.run([PYTHON, helper, date], capture_output=True, text=True,
                          timeout=3600, env=env)
        elapsed = time.time() - t0
        out = r.stdout.strip().split("\n")[-1]
        try:
            result = json.loads(out)
            if result["status"] == "success":
                success += 1
                msg = f"[{i+1}/{len(dates)}] {date}: {result['symbols']} syms, {result['factors']} factors ({elapsed:.0f}s)"
            else:
                msg = f"[{i+1}/{len(dates)}] {date}: FAILED ({elapsed:.0f}s)"
        except:
            msg = f"[{i+1}/{len(dates)}] {date}: bad output ({elapsed:.0f}s)"
    except subprocess.TimeoutExpired:
        msg = f"[{i+1}/{len(dates)}] {date}: TIMEOUT ({elapsed:.0f}s)"
    except Exception as e:
        msg = f"[{i+1}/{len(dates)}] {date}: ERROR {e}"
    
    with open(LOG, "a") as log:
        log.write(msg + "\n")
    print(msg, flush=True)

total = time.time() - total_start
msg = f"\nDONE: {success}/{len(dates)} dates, {total:.0f}s ({total/60:.1f}min)"
print(msg, flush=True)
with open(LOG, "a") as log:
    log.write(msg + "\n")
