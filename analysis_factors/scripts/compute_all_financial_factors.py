"""
Compute financial factors using direct per-factor compute_batch().
Processes all 913 symbols but limits concurrency to avoid IO thrashing.

Usage:
    python3 analysis_factors/scripts/compute_all_financial_factors.py --date 2026-04-29
"""
import argparse
import logging
import os
import sys
import time
import concurrent.futures

import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
logging.basicConfig(level=logging.ERROR, format='%(asctime)s [%(levelname)s] %(message)s')
logging.getLogger('analysis_v2').setLevel(logging.ERROR)
os.environ['OPCODE_CONCURRENCY'] = '2'


def _ensure_factors_registered():
    import analysis_v2.factors  # noqa: F401
    import analysis_factors.new_factors.financial_ratios  # noqa: F401
    import analysis_factors.new_factors.financial_ratios_extra  # noqa: F401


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


def compute_factor(fac, syms, date):
    try:
        df = fac.compute_batch(syms, end_date=date)
        if df is not None and isinstance(df, pd.DataFrame) and not df.empty:
            valid = sum(1 for c in df.columns if pd.notna(df.iloc[-1].get(c)))
            return fac.name, df, valid
        return fac.name, None, 0
    except Exception as e:
        return fac.name, None, -1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="2026-04-29")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    _ensure_factors_registered()

    from analysis_v2.factor_compute.data import init_data_source
    from analysis_v2.factors.base import FactorRegistry
    from analysis_v2.core.config import CACHE_DIR
    from analysis_v2.core.cache import FactorStore
    from analysis_v2.factor_compute.runner import get_commercial_symbols

    date = args.date
    init_data_source("data_cache/market_data")
    syms = get_commercial_symbols()
    print(f"Date: {date}, Symbols: {len(syms)}")

    valid_factors = []
    for f in FINANCIAL_FACTORS:
        try:
            FactorRegistry.get(f)
            valid_factors.append(f)
        except ValueError:
            print(f"  SKIP {f}")
    print(f"Factors: {len(valid_factors)}, Workers: {args.workers}")

    store = FactorStore(CACHE_DIR / "factors")
    all_results = {}
    t0 = time.time()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {}
        for name in valid_factors:
            fac = FactorRegistry.get(name)
            f = ex.submit(compute_factor, fac, syms, date)
            futures[f] = name

        for f in concurrent.futures.as_completed(futures):
            name, df, valid = f.result()
            elapsed = time.time() - t0
            if df is not None:
                all_results[name] = df
                print(f"  [{elapsed:5.0f}s] {name}: {valid}/{len(syms)} valid")
            elif valid == -1:
                print(f"  [{elapsed:5.0f}s] {name}: ERROR")
            else:
                print(f"  [{elapsed:5.0f}s] {name}: empty result")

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
        print(f"\n✅ {date}: {ok} ok, {nan} all-nan ({time.time()-t0:.0f}s)")
    else:
        print(f"\n❌ {date}: no results")


if __name__ == "__main__":
    main()
