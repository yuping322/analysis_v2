#!/usr/bin/env python3
"""
[LEGACY] This script remains as-is for backward compatibility.
Consider migrating to CLI: analysis-v2 <domain> <subcommand>
"""

"""全量因子计算 — 分批 + 跳过后处理"""
import gc, json, logging, time
from pathlib import Path
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logging.getLogger("duckdb").setLevel(logging.WARNING)

from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.factor_compute.config import ALL_FACTORS
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.factor_compute.computer import FactorComputer
from analysis_v2.factor_compute.runner import get_commercial_symbols
from analysis_v2.core.config import CACHE_DIR, DEFAULT_COMPUTE_DATE

COMPUTE_DATE = DEFAULT_COMPUTE_DATE

init_data_source("data_cache/market_data")
symbols = get_commercial_symbols()
print(f"Symbols: {len(symbols)}")

DataSourceContext.set_data_source(SessionDataSource(DataSourceContext.get_data_source(), symbols, end_date=COMPUTE_DATE))

BATCH = 100
dummy = FactorComputer(factor_names=[])
all_frames = []
errors = []
t0 = time.time()
n_batches = (len(ALL_FACTORS) - 1) // BATCH + 1

for i in range(0, len(ALL_FACTORS), BATCH):
    batch = ALL_FACTORS[i:i+BATCH]
    bt0 = time.time()
    try:
        results = FactorRegistry.compute_factors_batch(names=batch, symbols=symbols, end_date=COMPUTE_DATE)
        if results:
            merged = dummy._merge_results(results, COMPUTE_DATE, symbols)
            if not merged.empty:
                all_frames.append(merged.drop(columns=["date", "symbol"]))
        bt = time.time() - bt0
        done = i + len(batch)
        print(f"  [{done}/{len(ALL_FACTORS)}] batch {i//BATCH+1}/{n_batches}: {len(batch)} factors, {bt:.0f}s")
    except Exception as e:
        errors.append({"batch": i, "error": str(e)})
        print(f"  [BATCH {i//BATCH+1} FAILED] {e}")
    finally:
        del results; gc.collect()

t1 = time.time()
print(f"\nDone: {(t1-t0)/60:.1f} min, errors={len(errors)}")

result = pd.concat([pd.DataFrame({"date": COMPUTE_DATE, "symbol": symbols})] + all_frames, axis=1)
result = result.sort_values("symbol").reset_index(drop=True)
n_factors = len([c for c in result.columns if c not in ("date", "symbol")])

out_dir = Path(CACHE_DIR / "factors" / COMPUTE_DATE[:4] / COMPUTE_DATE)
out_dir.mkdir(parents=True, exist_ok=True)
result.to_parquet(out_dir / "factors.parquet", index=False)
meta = {"date": COMPUTE_DATE, "symbol_count": len(symbols), "factor_count": n_factors, "row_count": len(result), "computed_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
(out_dir / "_meta.json").write_text(json.dumps(meta, indent=2))
print(f"Written: {out_dir / 'factors.parquet'} ({len(result)} rows, {n_factors} factors, {(out_dir / 'factors.parquet').stat().st_size/1024/1024:.1f} MB)")
