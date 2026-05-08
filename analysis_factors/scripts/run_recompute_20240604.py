"""Recompute batch factors for 2024-06-04 and merge into parquet."""
import sys, logging
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logging.getLogger('analysis_v2').setLevel(logging.WARNING)

import pandas as pd
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.cache import FactorStore
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factor_compute.computer import FactorComputer, _BATCH_COMPUTABLE_FACTORS

DATE = "2024-06-04"

# Load symbols with data
from analysis_v2.factor_compute.runner import _get_symbols_with_data
syms = [s["symbol"] for s in _get_symbols_with_data("data_cache/market_data", min_days=60)]
print(f"Symbols: {len(syms)}")

init_data_source("data_cache/market_data")
base_ds = DataSourceContext.get_data_source()
session = SessionDataSource(base_ds, syms, end_date=DATE)
DataSourceContext.set_data_source(session)

try:
    computer = FactorComputer(factor_names=list(_BATCH_COMPUTABLE_FACTORS))
    result = computer.compute(DATE, syms)
    print(f"Result: {len(result.df)} rows, {len(result.df.columns)} cols")
    print(f"Columns: {sorted(result.df.columns[:20])}...")
    
    # Print batch factor coverage
    batch_cols = [c for c in result.df.columns if c not in ("date", "symbol")]
    ok = sum(1 for c in _BATCH_COMPUTABLE_FACTORS if c in batch_cols and result.df[c].notna().any())
    print(f"Batch factors with data: {ok}/{len(_BATCH_COMPUTABLE_FACTORS)}")
    
    # Check key commercial aliases
    key_aliases = ["VOL5", "VOL10", "BIAS5", "BIAS10", "ROC6", "ROC12",
                   "CCI10", "CCI20", "VROC6", "VROC12", "MAC5", "MAC10",
                   "ATR14_raw", "ATR6_raw", "ATR14", "ATR6",
                   "Price1M", "Price1Y", "Rank1M",
                   "Variance20", "Skewness20", "Kurtosis20",
                   "sharpe_ratio_20", "momentum"]
    print(f"\nKey alias check:")
    for a in key_aliases:
        has = a in result.df.columns
        nan = result.df[a].isna().all() if has else True
        print(f"  {a:25s} {'✅' if has and not nan else '❌'} (col={'yes' if has else 'no'}, all_nan={nan})")
    
    # Merge into existing parquet
    store = FactorStore(CACHE_DIR / "factors")
    meta = {"factor_count": len(batch_cols), "note": "batch_recompute_20240604"}
    merged, _ = store.merge_and_write(DATE, result.df, meta=meta, force=False,
                                       on=["date", "symbol"], preserve_old=["date", "symbol"])
    print(f"\nMerged: {len(merged)} rows")
    print("Done! Parquet updated.")
    
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()
finally:
    DataSourceContext.set_data_source(base_ds)
