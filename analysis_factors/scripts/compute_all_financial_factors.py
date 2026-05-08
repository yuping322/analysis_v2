"""
Compute ALL financial/cashflow/quality/growth factors and merge into parquet.

This script uses FactorRegistry's individual factor path (not OHLCV batch path)
to compute factors that require financial statement data (income, balance, cashflow).

Usage:
    python3 analysis_factors/scripts/compute_all_financial_factors.py
    python3 analysis_factors/scripts/compute_all_financial_factors.py --start-date 2026-04-29 --end-date 2026-04-29
    python3 analysis_factors/scripts/compute_all_financial_factors.py --date 2026-04-29 [--test] [--batch-size 50]
"""
import argparse
import logging
import os
import sys
import time
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logging.getLogger('analysis_v2').setLevel(logging.WARNING)


# ── Must-import factor modules to trigger @FactorRegistry.register ──
def _ensure_factors_registered():
    import analysis_v2.factors  # noqa: F401 - registers core factors
    import analysis_factors.new_factors.financial_ratios  # noqa: F401 - registers net_profit_to_total_operate_revenue_ttm etc.
    import analysis_factors.new_factors.financial_ratios_extra  # noqa: F401 - registers cash_earnings_to_price_ratio, super_quick_ratio, asset_turnover_ttm
    import analysis_factors.new_factors.price_factors  # noqa: F401 - registers price_no_fq


# ── The 35 factors from the requirement list ──
FINANCIAL_FACTORS = [
    # 现金流类 (17)
    "cash_earnings_to_price_ratio",
    "cash_rate_of_sales",
    "cashflow_per_share_ttm",
    "cfo_to_ev",
    "financing_cash_growth_rate",
    "goods_sale_and_service_render_cash_ttm",
    "goods_service_cash_to_operating_revenue_ttm",
    "net_finance_cash_flow_ttm",
    "net_invest_cash_flow_ttm",
    "net_operate_cash_flow_per_share",
    "net_operate_cash_flow_to_asset",
    "net_operate_cash_flow_to_net_debt",
    "net_operate_cash_flow_to_total_current_liability",
    "net_operate_cash_flow_to_total_liability",
    "net_operate_cash_flow_ttm",
    "net_operate_cashflow_growth_rate",
    "net_operating_cash_flow_coverage",
    # 资产负债表类 (8)
    "interest_carry_current_liability",
    "interest_free_current_liability",
    "operating_liability",
    "super_quick_ratio",
    "total_operating_cost_ttm",
    "asset_turnover_ttm",
    "accounts_payable_turnover_days",
    "accounts_payable_turnover_rate",
    # 预测数据类 (4)
    "predicted_earnings_to_price_ratio",
    "short_term_predicted_earnings_growth",
    "long_term_predicted_earnings_growth",
    "sales_growth",
    # 其他 (6)
    "price_no_fq",
    "relative_strength",
    "roa_ttm_8y",
    "roe_ttm_8y",
    "operating_tax_to_operating_revenue_ratio_ttm",
    "net_profit_to_total_operate_revenue_ttm",
]


def parse_dates_from_factors_dir(factors_dir: str) -> list[str]:
    """Get all date dirs from factors cache."""
    base = Path(factors_dir)
    if not base.exists():
        return []
    dates = sorted(d.name for d in base.iterdir() if d.is_dir() and d.name[0].isdigit())
    return dates


def get_commercial_symbols() -> list[str]:
    """Get symbols from commercial data."""
    try:
        from analysis_v2.factor_compute.runner import get_commercial_symbols as _get_syms
        return _get_syms()
    except Exception:
        pass
    try:
        import glob
        files = glob.glob("data_cache/ml_data/factors/2026/factors_*.csv")
        if files:
            df = pd.read_csv(sorted(files)[0])
            if "symbol" in df.columns:
                return sorted(df["symbol"].dropna().unique().tolist())
    except Exception:
        pass
    return []


def compute_single_date(date: str, symbols: list[str],
                         factor_names: list[str]) -> pd.DataFrame:
    """Compute all financial factors for a single date.

    Uses FactorRegistry.compute_factors_batch() which calls each factor's
    compute_batch() method. Most financial factors use the default
    FactorBase.compute_batch() which loops compute(symbol) per symbol
    in parallel.

    Returns a flat DataFrame with columns [date, symbol, factor1, factor2, ...].
    """
    from analysis_v2.factors.base import FactorRegistry

    results = FactorRegistry.compute_factors_batch(
        names=factor_names, symbols=symbols, end_date=date,
    )
    if not results:
        return pd.DataFrame()

    rows = {}
    symbol_set = set(symbols)

    for factor_name, df in results.items():
        if df is None or (isinstance(df, pd.DataFrame) and df.empty):
            continue
        if isinstance(df, pd.Series):
            df = df.to_frame(factor_name)
        if not isinstance(df, pd.DataFrame):
            continue
        if len(df) == 0:
            continue

        # Take the last row (closest to end_date)
        last = df.iloc[-1]
        columns = df.columns.tolist()

        # Check if columns are symbols (single-column factor) or subcol_symbol (multi-column)
        is_multi = sum(1 for c in columns if any(c.endswith(f"_{s}") for s in symbol_set)) > len(columns) // 2

        if is_multi:
            for col in columns:
                found_sym = None
                for sym in symbol_set:
                    if col.endswith(f"_{sym}"):
                        found_sym = sym
                        subcol = col[:-(len(sym) + 1)]
                        break
                if found_sym is None:
                    continue
                key = (date, found_sym)
                if key not in rows:
                    rows[key] = {"date": date, "symbol": found_sym}
                rows[key][subcol] = last[col]
        else:
            for sym in columns:
                val = last[sym]
                key = (date, sym)
                if key not in rows:
                    rows[key] = {"date": date, "symbol": sym}
                if pd.isna(val):
                    continue
                rows[key][factor_name] = val

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(list(rows.values()))


def main():
    parser = argparse.ArgumentParser(description="Compute financial factors and merge into parquet")
    parser.add_argument("--date", help="Single date to process (YYYY-MM-DD)")
    parser.add_argument("--start-date", default="2026-04-15")
    parser.add_argument("--end-date", default="2026-05-06")
    parser.add_argument("--batch-size", type=int, default=50,
                        help="Symbols per SessionDataSource batch")
    parser.add_argument("--test", action="store_true",
                        help="Test mode: process only first 20 symbols")
    args = parser.parse_args()

    _ensure_factors_registered()

    from analysis_v2.factor_compute.data import init_data_source
    from analysis_v2.data.abstract_data_source import DataSourceContext
    from analysis_v2.data.session_cache import SessionDataSource
    from analysis_v2.core.config import CACHE_DIR
    from analysis_v2.core.cache import FactorStore

    # Determine dates
    if args.date:
        dates = [args.date]
    else:
        all_dates = parse_dates_from_factors_dir(str(CACHE_DIR / "factors"))
        dates = [d for d in all_dates if args.start_date <= d <= args.end_date]

    if not dates:
        print("No dates found to process")
        return

    print(f"Processing {len(dates)} dates: {dates[0]} ~ {dates[-1]}")

    # Init data source
    init_data_source("data_cache/market_data")
    base_ds = DataSourceContext.get_data_source()

    # Get symbols
    syms = get_commercial_symbols()
    if not syms:
        print("No symbols found!")
        return
    if args.test:
        syms = syms[:20]
    print(f"Symbols: {len(syms)}")

    # Verify all factors exist
    from analysis_v2.factors.base import FactorRegistry
    valid_factors = []
    for f in FINANCIAL_FACTORS:
        try:
            fac = FactorRegistry.get(f)
            valid_factors.append(f)
        except ValueError:
            print(f"  WARNING: factor '{f}' not registered, skipping")
    print(f"Factors to compute: {len(valid_factors)}")
    for f in valid_factors:
        print(f"  - {f}")

    if args.test:
        print("\n⚠️  TEST MODE: Only first 20 symbols\n")

    store = FactorStore(CACHE_DIR / "factors")
    t0 = time.time()
    total_ok = 0
    total_nan = 0

    for date in dates:
        date_t0 = time.time()
        print(f"\n{'='*60}")
        print(f"Processing {date}")
        print(f"{'='*60}")

        results_list = []

        # Process symbols in batches
        n_batches = (len(syms) + args.batch_size - 1) // args.batch_size
        for batch_idx in range(n_batches):
            b_start = batch_idx * args.batch_size
            b_end = min(b_start + args.batch_size, len(syms))
            batch_syms = syms[b_start:b_end]

            # Create session with cached data for this batch
            session = SessionDataSource(base_ds, batch_syms, end_date=date)
            DataSourceContext.set_data_source(session)

            try:
                df = compute_single_date(date, batch_syms, valid_factors)
                if df is not None and not df.empty:
                    results_list.append(df)

                ok_cols = []
                nan_cols = []
                if df is not None and not df.empty:
                    ok_cols = [c for c in valid_factors
                               if c in df.columns and df[c].notna().any()]
                    nan_cols = [c for c in valid_factors
                                if c in df.columns and df[c].isna().all()]
                print(f"  [{batch_idx+1}/{n_batches}] {len(batch_syms)} syms: "
                      f"{len(ok_cols)} ok, {len(nan_cols)} all-nan")

            except Exception as e:
                print(f"  [{batch_idx+1}/{n_batches}] ERROR: {e}")
            finally:
                DataSourceContext.set_data_source(base_ds)

        if not results_list:
            print(f"  No results for {date}, skipping")
            continue

        merged_batch = pd.concat(results_list, ignore_index=True)

        # Merge into parquet
        meta = {"note": "financial_factor_compute", "date": date}
        merged, path = store.merge_and_write(date, merged_batch, meta=meta,
                                              force=False, on=["date", "symbol"],
                                              preserve_old=["date", "symbol"])

        ok = [c for c in valid_factors
              if c in merged.columns and merged[c].notna().any()]
        nan = [c for c in valid_factors
               if c in merged.columns and merged[c].isna().all()]
        missing = [c for c in valid_factors if c not in merged.columns]

        total_ok += len(ok)
        total_nan += len(nan)
        elapsed = time.time() - date_t0
        print(f"  ✅ {date}: {len(ok)} ok, {len(nan)} all-nan, "
              f"{len(missing)} missing ({elapsed:.0f}s)")

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Done: {len(dates)} dates in {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"Total factor-date combinations: {total_ok} ok, {total_nan} nan")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
