"""全量因子计算 — 分批计算，跳过后处理"""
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

init_data_source("data_cache/market_data")

import duckdb
con = duckdb.connect()
symbols = [r[0] for r in con.execute(
    "SELECT symbol FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet') "
    "WHERE date = '2024-06-03' GROUP BY symbol ORDER BY symbol"
).fetchall()]
con.close()
print(f"Symbols: {len(symbols)}")

ds = DataSourceContext.get_data_source()
session = SessionDataSource(ds, symbols, end_date="2024-06-03")
DataSourceContext.set_data_source(session)

BATCH = 100
from analysis_v2.factor_compute.computer import FactorComputer

all_frames = []
errors = []
t0 = time.time()
n_batches = (len(ALL_FACTORS) - 1) // BATCH + 1

# FactorComputer._merge_results 需要实例，但不用它 compute
dummy = FactorComputer(factor_names=[])

for i in range(0, len(ALL_FACTORS), BATCH):
    batch = ALL_FACTORS[i:i+BATCH]
    bt0 = time.time()
    try:
        results = FactorRegistry.compute_factors_batch(
            names=batch, symbols=symbols, end_date="2024-06-03"
        )
        if results:
            merged = dummy._merge_results(results, "2024-06-03", symbols)
            if not merged.empty:
                all_frames.append(merged.drop(columns=["date", "symbol"]))
        bt = time.time() - bt0
        done = i + len(batch)
        per_factor = (bt / len(batch)) if batch else 0
        print(f"  [{done}/{len(ALL_FACTORS)}] batch {i//BATCH+1}/{n_batches}: "
              f"{len(batch)} factors, {bt:.0f}s ({per_factor:.2f}s/factor)")
    except Exception as e:
        errors.append({"batch_idx": i, "names": batch, "error": str(e)})
        print(f"  [BATCH {i//BATCH+1} FAILED] {e}")
    finally:
        del results
        gc.collect()

t1 = time.time()
print(f"\nDone: {(t1-t0)/60:.1f} min, errors={len(errors)}")

# ── 合并批次结果 ──
if all_frames:
    result = pd.concat([pd.DataFrame({"date": "2024-06-03", "symbol": symbols})] + all_frames, axis=1)
else:
    result = pd.DataFrame({"date": "2024-06-03", "symbol": symbols})

result = result.sort_values("symbol").reset_index(drop=True)
n_factors = len([c for c in result.columns if c not in ("date", "symbol")])

from analysis_v2.core.config import CACHE_DIR
out_dir = Path(CACHE_DIR / "factors" / "2024" / "2024-06-03")
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "factors.parquet"
result.to_parquet(out_path, index=False)
meta = {
    "date": "2024-06-03", "symbol_count": len(symbols),
    "factor_count": n_factors, "row_count": len(result),
    "computed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
}
(out_dir / "_meta.json").write_text(json.dumps(meta, indent=2))
fsize = out_path.stat().st_size / 1024 / 1024
print(f"Written: {out_path} ({len(result)} rows, {n_factors} factors, {fsize:.1f} MB)")
