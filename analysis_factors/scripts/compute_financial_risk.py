"""
Compute financial + risk factors (individual path) and merge into parquet.

Usage:
    python3 analysis_factors/scripts/compute_financial_risk.py [--date 2024-06-04]
"""
import argparse, os, sys, logging, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logging.getLogger('analysis_v2').setLevel(logging.WARNING)

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.cache import FactorStore
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factor_compute.data import init_data_source
from analysis_v2.factor_compute.computer import FactorComputer


FINANCIAL_FACTORS = [
    'roe_ttm', 'roa_ttm', 'roic_ttm', 'quick_ratio', 'current_ratio',
    'super_quick_ratio', 'long_debt_to_asset_ratio',
    'long_debt_to_working_capital_ratio', 'cash_earnings_to_price_ratio',
    'net_operate_cash_flow_to_total_liability',
    'net_operate_cash_flow_to_total_current_liability',
    'net_operate_cash_flow_to_net_debt', 'net_operating_cash_flow_coverage',
    'inventory_turnover_rate', 'asset_turnover_ttm',
    'operating_profit_to_operating_revenue', 'operating_profit_to_total_profit',
    'total_operating_revenue_per_share', 'total_operating_revenue_per_share_ttm',
    'total_operating_cost_ttm', 'operating_cost_to_operating_revenue_ratio',
    'net_profit_to_total_operate_revenue_ttm', 'total_profit_to_cost_ratio',
    'sales_to_price_ratio', 'total_asset_growth_rate',
    'operating_profit_growth_rate', 'sales_growth',
    'non_current_asset_ratio', 'sale_expense_to_operating_revenue',
    'average_share_turnover_quarterly',
]

RISK_FACTORS = [
    'raw_beta', 'relative_strength', 'maximum_margin',
]

ALL_INDIVIDUAL = FINANCIAL_FACTORS + RISK_FACTORS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="2024-06-04")
    parser.add_argument("--batch-size", type=int, default=10,
                        help="Symbols per batch (smaller = slower but safer)")
    args = parser.parse_args()

    date = args.date
    print("Computing financial + risk factors for {}".format(date))
    print("Financial factors: {}".format(len(FINANCIAL_FACTORS)))
    print("Risk factors: {}".format(len(RISK_FACTORS)))
    print("Total individual: {}".format(len(ALL_INDIVIDUAL)))

    from analysis_v2.factor_compute.runner import get_commercial_symbols
    syms = get_commercial_symbols()
    print("Symbols: {}".format(len(syms)))

    init_data_source("data_cache/market_data")
    base_ds = DataSourceContext.get_data_source()

    store = FactorStore(CACHE_DIR / "factors")

    t0 = time.time()

    for batch_start in range(0, len(syms), args.batch_size):
        batch_syms = syms[batch_start:batch_start + args.batch_size]
        batch_idx = batch_start // args.batch_size + 1
        total_batches = (len(syms) + args.batch_size - 1) // args.batch_size

        session = SessionDataSource(base_ds, batch_syms, end_date=date)
        DataSourceContext.set_data_source(session)

        try:
            computer = FactorComputer(factor_names=ALL_INDIVIDUAL)
            result = computer.compute(date, batch_syms)

            if result.df is not None and not result.df.empty:
                df = result.df
                ok_cols = [c for c in ALL_INDIVIDUAL
                          if c in df.columns and df[c].notna().any()]
                nan_cols = [c for c in ALL_INDIVIDUAL
                           if c in df.columns and df[c].isna().all()]

                merged, _ = store.merge_and_write(
                    date, df, meta={"note": "financial_risk_compute"},
                    force=False, on=["date", "symbol"],
                    preserve_old=["date", "symbol"],
                )
                print("[{}/{}] {} symbols: {} ok, {} all-nan".format(
                    batch_idx, total_batches, len(batch_syms),
                    len(ok_cols), len(nan_cols)))
            else:
                print("[{}/{}] {} symbols: empty result".format(
                    batch_idx, total_batches, len(batch_syms)))

        except Exception as e:
            print("[{}/{}] ERROR: {}".format(batch_idx, total_batches, e))
        finally:
            DataSourceContext.set_data_source(base_ds)

    elapsed = time.time() - t0
    print("\nDone: {} symbols in {:.0f}s ({:.1f}min)".format(
        len(syms), elapsed, elapsed / 60))


if __name__ == "__main__":
    main()
