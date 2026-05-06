"""全量因子计算 — 分批防 OOM"""
import gc, json, logging, time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logging.getLogger("duckdb").setLevel(logging.WARNING)

from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factor_compute.config import ALL_FACTORS, POSTPROCESS
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.factor_compute.computer import FactorComputer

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

# 禁用后处理（winsorize/neutralize/standardize）以减少内存和回归耗时
pp = {"winsorize": {"enabled": False}, "standardize": {"enabled": False}, "neutralize": {"enabled": False}}
BATCH = 100

all_results = {}
errors = []
t0 = time.time()
n_batches = (len(ALL_FACTORS) - 1) // BATCH + 1

for i in range(0, len(ALL_FACTORS), BATCH):
    batch = ALL_FACTORS[i:i+BATCH]
    bt0 = time.time()
    try:
        comp = FactorComputer(factor_names=batch, postprocess=pp, lookback_days=300)
        res = comp.compute("2024-06-03", symbols)
        if res.df is not None and not res.df.empty:
            for col in res.df.columns:
                if col not in ("date", "symbol"):
                    all_results[col] = res.df[col].values
        bt = time.time() - bt0
        done = i + len(batch)
        print(f"  [{done}/{len(ALL_FACTORS)}] batch {i//BATCH+1}/{n_batches}: "
              f"{len(batch)} factors, {bt:.0f}s ({bt/len(batch):.2f}s/factor)")
    except Exception as e:
        errors.append({"batch_idx": i, "error": str(e)})
        print(f"  [BATCH {i//BATCH+1} FAILED] {e}")
    finally:
        del comp
        gc.collect()

t1 = time.time()
print(f"\nDone: {(t1-t0)/60:.1f} min, factors={len(all_results)}, errors={len(errors)}")

# ── 写出 ──
import pandas as pd
from analysis_v2.core.config import CACHE_DIR
out_dir = Path(CACHE_DIR / "factors" / "2024" / "2024-06-03")
out_dir.mkdir(parents=True, exist_ok=True)
df = pd.DataFrame({"date": "2024-06-03", "symbol": symbols})
for col, vals in all_results.items():
    df[col] = vals
df = df.sort_values("symbol").reset_index(drop=True)
out_path = out_dir / "factors.parquet"
df.to_parquet(out_path, index=False)
meta = {
    "date": "2024-06-03", "symbol_count": len(symbols),
    "factor_count": len(all_results), "row_count": len(df),
    "computed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
}
(out_dir / "_meta.json").write_text(json.dumps(meta, indent=2))
fsize = out_path.stat().st_size / 1024 / 1024
print(f"Written: {out_path} ({len(df)} rows, {len(all_results)} factors, {fsize:.1f} MB)")
