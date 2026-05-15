import os, sys, time, json
from pathlib import Path
RESULT_FILE = Path("data_cache/temp/factor_bench/_perf_results.json")
RESULT_FILE.parent.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path.cwd()))
import analysis_v2.core.config as _config
_config.FACTOR_CACHE_DIR = Path("data_cache/temp/factor_bench")
for mod in list(sys.modules.keys()):
    if any(k in mod for k in ("factor_compute", "factors", "data", "core.cache")):
        del sys.modules[mod]

import duckdb, numpy as np
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.data.storage import StorageDataSource
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factor_compute.computer import FactorComputer, _BATCH_COMPUTABLE_FACTORS
from analysis_v2.factor_compute.config import get_dynamic_factors

DATE = "2026-05-13"
DATA_DIR = str(CACHE_DIR / "market_data")
results = {}

def save():
    with open(RESULT_FILE, "w") as f:
        json.dump(results, f, indent=2, default=str)

# 5只股票
base = str(Path(DATA_DIR) / "daily" / "stock_daily")
con = duckdb.connect()
df = con.execute(f"SELECT DISTINCT symbol FROM '{base}/**/*.parquet' WHERE date = '{DATE}' ORDER BY symbol LIMIT 5").fetchdf()
con.close()
syms = df["symbol"].tolist()

all_f = get_dynamic_factors()
batch_f = sorted(f for f in all_f if f in _BATCH_COMPUTABLE_FACTORS)
fr_f = sorted(f for f in all_f if f not in _BATCH_COMPUTABLE_FACTORS)
results["summary"] = {"all": len(all_f), "batch": len(batch_f), "fr": len(fr_f)}
save()

# Session
bds = StorageDataSource(DATA_DIR)
t0 = time.perf_counter()
ses = SessionDataSource(bds, syms, end_date=DATE)
DataSourceContext.set_data_source(ses)
results["session_init_sec"] = time.perf_counter() - t0
save()

# 1. Batch路径
t0 = time.perf_counter()
comp = FactorComputer(factor_names=batch_f)
r = comp.compute(DATE, syms)
results["batch"] = {"time_sec": time.perf_counter() - t0, "n": len(batch_f)}
save()

# 2. FR路径 逐个测
results["fr_individual"] = {}
for i, name in enumerate(fr_f[:30]):
    t0 = time.perf_counter()
    try:
        comp = FactorComputer(factor_names=[name])
        r = comp.compute(DATE, syms)
        results["fr_individual"][name] = time.perf_counter() - t0
    except Exception as e:
        results["fr_individual"][name] = f"ERROR: {e}"
    save()

# 3. 全量
t0 = time.perf_counter()
comp = FactorComputer(factor_names=None)
r = comp.compute(DATE, syms)
results["full"] = time.perf_counter() - t0
save()

DataSourceContext.set_data_source(bds)
