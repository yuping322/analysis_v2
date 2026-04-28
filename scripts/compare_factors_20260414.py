#!/usr/bin/env python3
"""对比参考 CSV 中的因子值与重新计算的值。

Usage:
    python scripts/compare_factors_20260414.py [--symbols 5] [--verbose]
"""

import argparse
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

REFERENCE_CSV = PROJECT_ROOT / "tests" / "factors_20260414.csv"
OUTPUT_CSV = PROJECT_ROOT / "tests" / "factors_20260414_regenerated.csv"

BASIC_COLS = [
    "instrument", "trade_date", "name", "open", "high", "low", "close",
    "volume", "amount", "outstanding_share", "turnover", "adjust",
    "circulating_market_cap", "market_cap", "price_no_fq", "is_st",
    "is_suspended", "is_limit", "risk_flag", "future_return_1d",
]

# CSV factor name → registered factor name
EXTRA_MAPPING = {
    "arron_up_25": "aroon_up_25",
    "arron_down_25": "aroon_down_25",
    "book_to_price_ratio": "book_to_price",
    "debt_to_assets": "debt_to_asset_ratio",
    "raw_beta": "beta",
    "predicted_earnings_to_price_ratio": "earnings_yield",
    "earnings_to_price_ratio": "earnings_yield",
    "book_leverage": "leverage",
    "market_leverage": "leverage",
    "sales_growth": "growth",
    "daily_standard_deviation": "residual_volatility",
    "average_share_turnover_quarterly": "share_turnover_monthly",
    "long_term_predicted_earnings_growth": "earnings_growth",
    "short_term_predicted_earnings_growth": "earnings_growth",
    "net_profit_to_total_operate_revenue_ttm": "net_profit_ratio",
    "net_profit_growth_rate": "np_parent_growth",
    "operating_revenue_growth_rate": "total_operating_revenue_ttm",
    "asset_turnover_ttm": "total_asset_turnover_rate",
    "relative_strength": "log_return_1",
    "cumulative_range": "cumulative_range",
    "historical_sigma": "historical_sigma",
    "MFI14": "talib_MFI_14",
    "cash_earnings_to_price_ratio": "cfo_to_ev",
}


def auto_map(csv_name: str, registered: set, aliases: dict) -> str | None:
    """Map CSV factor name to registered factor name."""
    if csv_name in registered:
        return csv_name
    if csv_name in aliases:
        mapped = aliases[csv_name]
        if mapped in registered:
            return mapped
    if csv_name in EXTRA_MAPPING:
        mapped = EXTRA_MAPPING[csv_name]
        if mapped in registered:
            return mapped
    snake = re.sub(r"([A-Z]+)(\d+)", lambda m: m.group(1).lower() + "_" + m.group(2), csv_name)
    if snake in registered:
        return snake
    if snake in aliases:
        mapped = aliases[snake]
        if mapped in registered:
            return mapped
    low = csv_name.lower()
    if low in registered:
        return low
    if low in aliases:
        mapped = aliases[low]
        if mapped in registered:
            return mapped
    snake2 = re.sub(r"([a-zA-Z])(\d)", r"\1_\2", csv_name).lower()
    if snake2 in registered:
        return snake2
    if snake2 in aliases:
        mapped = aliases[snake2]
        if mapped in registered:
            return mapped
    no_underscore = re.sub(r"([a-zA-Z])_(\d)", r"\1\2", snake)
    if no_underscore != snake and no_underscore in aliases:
        mapped = aliases[no_underscore]
        if mapped in registered:
            return mapped
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", type=int, default=5, help="Number of symbols to test")
    parser.add_argument("--verbose", action="store_true", help="Show detailed mismatches")
    parser.add_argument("--all", action="store_true", help="Test all symbols")
    args = parser.parse_args()

    ref = pd.read_csv(REFERENCE_CSV)
    all_symbols = ref["instrument"].tolist()

    if args.all:
        symbols = all_symbols
    else:
        symbols = all_symbols[: args.symbols]

    date = "2026-04-14"
    factor_cols = [c for c in ref.columns if c not in BASIC_COLS]

    from analysis_v2.factors.base import FactorRegistry
    registered = set(FactorRegistry.list_factors())
    aliases = FactorRegistry._aliases

    factor_mapping = {}
    for fc in factor_cols:
        factor_mapping[fc] = auto_map(fc, registered, aliases)

    matched = sum(1 for v in factor_mapping.values() if v is not None)
    logger.info("Symbols: %d, Factor columns: %d, Mapped: %d/%d",
                len(symbols), len(factor_cols), matched, len(factor_cols))

    unique_factors = sorted(set(v for v in factor_mapping.values() if v is not None))
    logger.info("Computing %d unique factors...", len(unique_factors))

    start = time.time()
    results = FactorRegistry.compute_factors_batch(
        names=unique_factors,
        symbols=symbols,
        end_date=date,
        collect_errors=True,
    )
    elapsed = time.time() - start
    logger.info("Computation took %.1fs", elapsed)

    factor_results = results.get("results", results) if isinstance(results, dict) else results

    # Comparison
    exact = 0
    close = 0
    mismatch = 0
    no_data = 0
    total = 0
    mismatch_details = []

    for csv_name, reg_name in factor_mapping.items():
        if reg_name is None:
            no_data += len(symbols)
            continue

        df = factor_results.get(reg_name)
        if df is None or (isinstance(df, pd.DataFrame) and df.empty):
            no_data += len(symbols)
            continue

        for symbol in symbols:
            ref_vals = ref.loc[ref["instrument"] == symbol, csv_name].values
            if len(ref_vals) == 0 or pd.isna(ref_vals[0]):
                continue
            ref_val = ref_vals[0]

            # Get computed value
            if symbol in df.columns:
                computed = df[symbol].dropna()
                comp_val = computed.iloc[-1] if len(computed) > 0 else None
            else:
                col = next((c for c in df.columns if c.endswith(f"_{symbol}")), None)
                if col:
                    computed = df[col].dropna()
                    comp_val = computed.iloc[-1] if len(computed) > 0 else None
                else:
                    no_data += 1
                    continue

            if comp_val is None or pd.isna(comp_val):
                no_data += 1
                continue

            total += 1

            if ref_val == 0:
                rel_diff = abs(comp_val) if comp_val != 0 else 0
            else:
                rel_diff = abs(comp_val - ref_val) / abs(ref_val)

            if np.isclose(ref_val, comp_val, rtol=1e-8, atol=1e-10):
                exact += 1
            elif rel_diff < 0.01:
                close += 1
            else:
                mismatch += 1
                if args.verbose and len(mismatch_details) < 30:
                    mismatch_details.append({
                        "factor": csv_name,
                        "registered": reg_name,
                        "symbol": symbol,
                        "ref": ref_val,
                        "computed": comp_val,
                        "rel_diff": rel_diff,
                    })

    print("=" * 70)
    print(f"Comparison: {len(symbols)} symbols, {len(factor_cols)} factor columns")
    print(f"Computation time: {elapsed:.1f}s")
    print("-" * 70)
    print(f"Total comparisons: {total}")
    print(f"Exact matches:     {exact:>5} ({exact/max(total,1)*100:5.1f}%)")
    print(f"Close (<1% diff):  {close:>5} ({close/max(total,1)*100:5.1f}%)")
    print(f"Mismatches:        {mismatch:>5} ({mismatch/max(total,1)*100:5.1f}%)")
    print(f"No data:           {no_data:>5}")
    print("=" * 70)

    if mismatch_details:
        print(f"\nTop mismatches ({len(mismatch_details)} shown):")
        print(f"  {'Factor':<40} {'Symbol':<15} {'Reference':>15} {'Computed':>15} {'RelDiff':>10}")
        print(f"  {'-'*40} {'-'*15} {'-'*15} {'-'*15} {'-'*10}")
        for d in sorted(mismatch_details, key=lambda x: -x["rel_diff"])[:20]:
            print(f"  {d['factor']:<40} {d['symbol']:<15} {d['ref']:>15.6f} {d['computed']:>15.6f} {d['rel_diff']:>9.2%}")

    # Save regenerated data for full comparison
    if args.all:
        rows = []
        for symbol in symbols:
            row = {"instrument": symbol, "trade_date": date}
            for csv_name, reg_name in factor_mapping.items():
                if reg_name is None:
                    row[csv_name] = np.nan
                    continue
                df = factor_results.get(reg_name)
                if df is None or (isinstance(df, pd.DataFrame) and df.empty):
                    row[csv_name] = np.nan
                    continue
                if symbol in df.columns:
                    val = df[symbol].dropna()
                    row[csv_name] = val.iloc[-1] if len(val) > 0 else np.nan
                else:
                    col = next((c for c in df.columns if c.endswith(f"_{symbol}")), None)
                    if col:
                        val = df[col].dropna()
                        row[csv_name] = val.iloc[-1] if len(val) > 0 else np.nan
                    else:
                        row[csv_name] = np.nan
            rows.append(row)

        out = pd.DataFrame(rows)
        out.to_csv(OUTPUT_CSV, index=False)
        print(f"\nSaved regenerated data to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
