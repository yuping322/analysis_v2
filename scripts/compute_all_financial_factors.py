"""
Compute financial factors — sequential per-factor, no ThreadPool wrapper.
"""
import argparse
import logging
import os
import sys
import time
import types
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
logging.basicConfig(level=logging.ERROR, format='%(asctime)s [%(levelname)s] %(message)s')
logging.getLogger('analysis_v2').setLevel(logging.ERROR)
os.environ['OPCODE_CONCURRENCY'] = '2'


FINANCIAL_FACTORS = [
    "cash_earnings_to_price_ratio",
    "cash_rate_of_sales",
    "cfo_to_ev",
    "goods_sale_and_service_render_cash_ttm",
    "goods_service_cash_to_operating_revenue_ttm",
    "net_operate_cash_flow_to_asset",
    "net_operate_cash_flow_to_net_debt",
    "net_operate_cash_flow_to_total_liability",
    "net_operate_cash_flow_ttm",
    "net_operating_cash_flow_coverage",
    "interest_carry_current_liability",
    "interest_free_current_liability",
    "operating_liability",
    "super_quick_ratio",
    "total_operating_cost_ttm",
    "asset_turnover_ttm",
    "net_profit_to_total_operate_revenue_ttm",
    "cashflow_per_share_ttm",
    "net_operate_cash_flow_to_total_current_liability",
    "net_operate_cashflow_growth_rate",
    "sales_growth",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="2026-04-29")
    args = parser.parse_args()
    date = args.date

    import analysis_v2.factors
    import analysis_v2.factors.commercial.financial_ratios
    import analysis_v2.factors.commercial.financial_ratios_extra

    from analysis_v2.factor_compute.data import init_data_source
    from analysis_v2.factors.base import FactorRegistry
    from analysis_v2.core.config import CACHE_DIR
    from analysis_v2.core.cache import FactorStore
    from analysis_v2.factor_compute.runner import get_commercial_symbols
    from analysis_v2.data.abstract_data_source import DataSourceContext

    init_data_source("data_cache/market_data")
    syms = get_commercial_symbols()
    print(f"Date: {date}, Symbols: {len(syms)}", flush=True)

    valid_factors = []
    for f in FINANCIAL_FACTORS:
        try:
            FactorRegistry.get(f)
            valid_factors.append(f)
        except ValueError:
            print(f"  SKIP {f}", flush=True)
    print(f"Factors: {len(valid_factors)}", flush=True)

    store = FactorStore(CACHE_DIR / "factors")
    t0 = time.time()

    # Batch-load quarterly data
    ds = DataSourceContext.get_data_source()
    bal = ds._manager.read("financial_balance", where={"report_type": "quarterly"})
    inc = ds._manager.read("financial_income", where={"report_type": "quarterly"})
    cfl = ds._manager.read("financial_cashflow", where={"report_type": "quarterly"})
    print(f"Loaded: bal={len(bal)} inc={len(inc)} cfl={len(cfl)} ({time.time()-t0:.0f}s)", flush=True)

    def _keyed(df):
        if df.empty:
            return {}
        df = df.copy()
        df["report_date"] = pd.to_datetime(df["report_date"])
        return {sym: g.set_index("report_date").sort_index() for sym, g in df.groupby("symbol")}

    bal_map, inc_map, cfl_map = _keyed(bal), _keyed(inc), _keyed(cfl)

    def _cached_get_financial(self, symbol, table="balance", period="quarterly"):
        if table == "balance":
            return bal_map.get(symbol, pd.DataFrame()).copy()
        elif table == "income":
            return inc_map.get(symbol, pd.DataFrame()).copy()
        elif table == "cashflow":
            return cfl_map.get(symbol, pd.DataFrame()).copy()
        return pd.DataFrame()

    ds.get_financial = types.MethodType(_cached_get_financial, ds)

    # Compute each factor
    all_results = {}
    for name in valid_factors:
        fac = FactorRegistry.get(name)
        t_fac = time.time()
        try:
            df = fac.compute_batch(syms, end_date=date)
            if df is not None and isinstance(df, pd.DataFrame) and not df.empty:
                valid = sum(1 for c in df.columns if pd.notna(df.iloc[-1].get(c)))
                all_results[name] = df
            else:
                print(f"  [{time.time()-t0:5.0f}s] {name}: empty", flush=True)
                continue
        except Exception as e:
            print(f"  [{time.time()-t0:5.0f}s] {name}: ERROR: {e}", flush=True)
            continue
        elapsed = time.time() - t0
        fac_time = time.time() - t_fac
        print(f"  [{elapsed:5.0f}s] {name}: {valid}/{len(syms)} valid ({fac_time:.0f}s)", flush=True)

    # Merge and write
    rows = {}
    for factor_name, df in all_results.items():
        last = df.iloc[-1]
        for sym in df.columns:
            key = (date, sym)
            if key not in rows:
                rows[key] = {"date": date, "symbol": sym, **{n: np.nan for n in valid_factors}}
            rows[key][factor_name] = last.get(sym, np.nan)

    if rows:
        flat = pd.DataFrame(list(rows.values()))
        store.merge_and_write(date, flat, meta={"note": "financial_factor_compute"})
        ok = sum(1 for c in valid_factors if c in flat.columns and flat[c].notna().any())
        nan = sum(1 for c in valid_factors if c in flat.columns and flat[c].isna().all())
        print(f"\n✅ {date}: {ok} ok, {nan} all-nan ({time.time()-t0:.0f}s)", flush=True)
    else:
        print(f"\n❌ {date}: no results", flush=True)


if __name__ == "__main__":
    main()
