#!/usr/bin/env python3
"""重新生成 2026-04-14 的因子数据，与参考 CSV 做对比。

Usage:
    python scripts/regenerate_factors_20260414.py
"""

import logging
import re
import sys
import time
from pathlib import Path

import pandas as pd
import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

REFERENCE_CSV = PROJECT_ROOT / "tests" / "factors_20260414.csv"
OUTPUT_CSV = PROJECT_ROOT / "tests" / "factors_20260414_regenerated.csv"

# ── Basic columns (not factors) ──────────────────────────────────────
BASIC_COLS = [
    "instrument", "trade_date", "name", "open", "high", "low", "close",
    "volume", "amount", "outstanding_share", "turnover", "adjust",
    "circulating_market_cap", "market_cap", "price_no_fq", "is_st",
    "is_suspended", "is_limit", "risk_flag", "future_return_1d",
]

# ── CSV factor name → registered factor name mapping ─────────────────
# For factors whose CSV name differs from the registered name
EXTRA_MAPPING = {
    # Typos / naming differences
    "arron_up_25": "aroon_up_25",
    "arron_down_25": "aroon_down_25",
    "book_to_price_ratio": "book_to_price",
    "debt_to_assets": "debt_to_asset_ratio",
    "raw_beta": "beta",
    "EMA5": "ema_5",
    "MAC5": "mac_5",
    "MAC10": "mac_10",
    "MAC20": "mac_20",
    "MAC60": "mac_60",
    "MAC120": "mac_120",
    "MFI14": "talib_MFI_14",
    "cash_earnings_to_price_ratio": "cfo_to_ev",
    "predicted_earnings_to_price_ratio": "predicted_earnings_to_price_ratio",
    "earnings_to_price_ratio": "earnings_yield",
    "book_leverage": "leverage",
    "market_leverage": "leverage",
    "sales_growth": "growth",
    "daily_standard_deviation": "residual_volatility",
    "average_share_turnover_quarterly": "share_turnover_monthly",
    "long_term_predicted_earnings_growth": "earnings_growth",
    "short_term_predicted_earnings_growth": "earnings_growth",
    "net_profit_to_total_operate_revenue_ttm": "net_profit_ratio",
    "net_profit_growth_rate": "np_parent_company_owners_growth_rate",
    "operating_revenue_growth_rate": "total_operating_revenue_ttm",
    "asset_turnover_ttm": "total_asset_turnover_rate",
    "equity_to_asset_ratio": "equity_to_asset_ratio",
    "cumulative_range": "cumulative_range",
    "relative_strength": "relative_strength",
    "np_parent_company_owners_growth_rate": "np_parent_company_owners_growth_rate",
}


def auto_map(csv_name: str, registered: set) -> str | None:
    """Try to map CSV factor name to registered factor name."""
    # Exact match
    if csv_name in registered:
        return csv_name
    # Extra mapping
    if csv_name in EXTRA_MAPPING:
        mapped = EXTRA_MAPPING[csv_name]
        if mapped in registered:
            return mapped
    # Snake_case: CCI10 -> cci_10
    snake = re.sub(r"([A-Z]+)(\d+)", lambda m: m.group(1).lower() + "_" + m.group(2), csv_name)
    if snake in registered:
        return snake
    # Lowercase
    low = csv_name.lower()
    if low in registered:
        return low
    # Underscore before numbers: Price1Y -> price_1y
    snake2 = re.sub(r"([a-zA-Z])(\d)", r"\1_\2", csv_name).lower()
    if snake2 in registered:
        return snake2
    return None


def build_factor_mapping(factor_cols: list[str], registered: set) -> dict[str, str | None]:
    """Build mapping from CSV factor names to registered factor names."""
    mapping = {}
    for fc in factor_cols:
        mapping[fc] = auto_map(fc, registered)
    return mapping


def load_reference() -> tuple[list[str], list[str], dict[str, str | None]]:
    """Load reference CSV and return symbols, factor columns, and mapping."""
    ref = pd.read_csv(REFERENCE_CSV)
    symbols = ref["instrument"].tolist()
    factor_cols = [c for c in ref.columns if c not in BASIC_COLS]

    from analysis_v2.factors.base import FactorRegistry
    registered = set(FactorRegistry.list_factors())

    mapping = build_factor_mapping(factor_cols, registered)

    matched = sum(1 for v in mapping.values() if v is not None)
    logger.info("Reference CSV: %d symbols, %d factor columns", len(symbols), len(factor_cols))
    logger.info("Factor mapping: %d/%d matched", matched, len(factor_cols))

    unmatched = [k for k, v in mapping.items() if v is None]
    if unmatched:
        logger.warning("Unmatched factors (%d): %s", len(unmatched), unmatched[:20])

    return symbols, factor_cols, mapping


def compute_factors_for_symbols(
    symbols: list[str],
    factor_mapping: dict[str, str | None],
    date: str,
) -> pd.DataFrame:
    """Compute factors for given symbols using the registered factor system."""
    from analysis_v2.factors.base import FactorRegistry
    from analysis_v2.data import get_stock_daily_batch, get_stock_info

    # Data source is auto-initialized on import

    # Get unique registered factors to compute
    unique_factors = sorted(set(v for v in factor_mapping.values() if v is not None))
    logger.info("Computing %d unique factors for %d symbols", len(unique_factors), len(symbols))

    # Compute all factors in batch
    results = FactorRegistry.compute_factors_batch(
        names=unique_factors,
        symbols=symbols,
        end_date=date,
        collect_errors=True,
    )

    factor_results = results["results"] if isinstance(results, dict) and "results" in results else results
    errors = results.get("errors", []) if isinstance(results, dict) else []

    if errors:
        logger.warning("Computation errors (%d): %s", len(errors), errors[:5])

    # Build output DataFrame
    rows = []
    for symbol in symbols:
        row = {"instrument": symbol, "trade_date": date}
        for csv_name, reg_name in factor_mapping.items():
            if reg_name is None:
                row[csv_name] = np.nan
                continue
            df = factor_results.get(reg_name)
            if df is None or df.empty:
                row[csv_name] = np.nan
                continue
            # Get the last value for this symbol
            if symbol in df.columns:
                val = df[symbol].dropna()
                if len(val) > 0:
                    row[csv_name] = val.iloc[-1]
                else:
                    row[csv_name] = np.nan
            else:
                # Try multi-column format (e.g., macd_dif_000001.SZ)
                col = None
                for c in df.columns:
                    if c.endswith(f"_{symbol}"):
                        col = c
                        break
                if col:
                    val = df[col].dropna()
                    if len(val) > 0:
                        row[csv_name] = val.iloc[-1]
                    else:
                        row[csv_name] = np.nan
                else:
                    row[csv_name] = np.nan
        rows.append(row)

    output = pd.DataFrame(rows)
    logger.info("Factor computation complete: %d rows, %d columns", len(output), len(output.columns))
    return output


def add_basic_data(output: pd.DataFrame, symbols: list[str], date: str) -> pd.DataFrame:
    """Add basic market data columns (OHLCV, name, market cap, etc.)."""
    from analysis_v2.data import get_stock_daily_batch, get_stock_info, get_valuation
    from analysis_v2.core.config import DEFAULT_COUNT

    logger.info("Fetching basic market data for %d symbols", len(symbols))

    # Get daily data
    daily_data = get_stock_daily_batch(symbols, end_date=date, count=2)

    # Get stock info
    stock_info = {}
    for symbol in symbols:
        try:
            info = get_stock_info(symbol)
            if info:
                stock_info[symbol] = info
        except Exception:
            pass

    # Get valuation data
    valuation_data = {}
    for symbol in symbols:
        try:
            val = get_valuation(symbol, end_date=date)
            if val is not None and not val.empty:
                valuation_data[symbol] = val.iloc[-1]
        except Exception:
            pass

    # Merge into output
    for idx, row in output.iterrows():
        symbol = row["instrument"]

        # Daily data
        daily = daily_data.get(symbol)
        if daily is not None and not daily.empty:
            last = daily.iloc[-1]
            output.at[idx, "open"] = last.get("open", np.nan)
            output.at[idx, "high"] = last.get("high", np.nan)
            output.at[idx, "low"] = last.get("low", np.nan)
            output.at[idx, "close"] = last.get("close", np.nan)
            output.at[idx, "volume"] = last.get("volume", np.nan)
            output.at[idx, "amount"] = last.get("amount", np.nan)
            output.at[idx, "turnover"] = last.get("turnover", np.nan)
            output.at[idx, "adjust"] = "qfq"

        # Stock info
        info = stock_info.get(symbol, {})
        output.at[idx, "name"] = info.get("name", "")
        output.at[idx, "outstanding_share"] = info.get("outstanding_share", np.nan)
        output.at[idx, "is_st"] = 1 if info.get("is_st", False) else 0
        output.at[idx, "is_suspended"] = 0
        output.at[idx, "is_limit"] = 0
        output.at[idx, "risk_flag"] = 0

        # Valuation data
        val = valuation_data.get(symbol, {})
        if hasattr(val, "to_dict"):
            val = val.to_dict()
        output.at[idx, "circulating_market_cap"] = val.get("circulating_market_cap", np.nan)
        output.at[idx, "market_cap"] = val.get("market_cap", np.nan)
        output.at[idx, "price_no_fq"] = output.at[idx, "close"]  # fallback

    # Compute future_return_1d (placeholder, needs next day data)
    output["future_return_1d"] = np.nan

    return output


def compare_with_reference(ref: pd.DataFrame, gen: pd.DataFrame, factor_cols: list[str]):
    """Compare regenerated data with reference data."""
    # Ensure same order
    gen = gen.set_index("instrument").reindex(ref.set_index("instrument").index).reset_index()

    common_symbols = set(ref["instrument"]) & set(gen["instrument"])
    logger.info("Common symbols: %d", len(common_symbols))

    # Compare each factor
    diffs = {}
    exact_matches = 0
    total_comparisons = 0

    for fc in factor_cols:
        if fc not in ref.columns or fc not in gen.columns:
            continue
        ref_vals = ref.set_index("instrument")[fc]
        gen_vals = gen.set_index("instrument")[fc]

        # Only compare common symbols with non-NaN values in both
        mask = ref_vals.notna() & gen_vals.notna() & ref_vals.index.isin(common_symbols)
        ref_clean = ref_vals[mask]
        gen_clean = gen_vals[mask]

        if len(ref_clean) == 0:
            continue

        total_comparisons += len(ref_clean)

        # Check if values are close (floating point tolerance)
        if ref_clean.dtype == "object" or gen_clean.dtype == "object":
            matches = (ref_clean.astype(str) == gen_clean.astype(str)).sum()
        else:
            matches = np.isclose(ref_clean.values, gen_clean.values, rtol=1e-6, equal_nan=True).sum()

        if matches == len(ref_clean):
            exact_matches += 1
        else:
            # Calculate max relative difference
            ref_arr = ref_clean.values.astype(float)
            gen_arr = gen_clean.values.astype(float)
            nonzero = ref_arr != 0
            if nonzero.any():
                rel_diff = np.abs((gen_arr[nonzero] - ref_arr[nonzero]) / ref_arr[nonzero])
                max_rel = rel_diff.max()
                mean_rel = rel_diff.mean()
                diffs[fc] = {
                    "total": len(ref_clean),
                    "matches": int(matches),
                    "match_rate": matches / len(ref_clean),
                    "max_rel_diff": float(max_rel),
                    "mean_rel_diff": float(mean_rel),
                }

    logger.info("=" * 60)
    logger.info("Comparison results:")
    logger.info("  Exact match factors: %d/%d", exact_matches, len(factor_cols))
    logger.info("  Total value comparisons: %d", total_comparisons)

    if diffs:
        logger.info("  Factors with differences (%d):", len(diffs))
        # Sort by match rate
        sorted_diffs = sorted(diffs.items(), key=lambda x: x[1]["match_rate"])
        for fc, stats in sorted_diffs[:20]:
            logger.info(
                "    %s: match_rate=%.2f%%, max_rel_diff=%.2e, mean_rel_diff=%.2e",
                fc, stats["match_rate"] * 100, stats["max_rel_diff"], stats["mean_rel_diff"],
            )
        if len(diffs) > 20:
            logger.info("    ... and %d more", len(diffs) - 20)

    return diffs


def main():
    start = time.time()

    # Step 1: Load reference
    symbols, factor_cols, factor_mapping = load_reference()

    # Step 2: Compute factors (only for first 10 symbols for quick testing)
    # TODO: Remove the slice for full run
    test_symbols = symbols[:10]
    logger.info("Testing with first %d symbols", len(test_symbols))

    output = compute_factors_for_symbols(test_symbols, factor_mapping, "2026-04-14")

    # Step 3: Add basic data
    output = add_basic_data(output, test_symbols, "2026-04-14")

    # Step 4: Reorder columns to match reference
    ref = pd.read_csv(REFERENCE_CSV)
    ref_cols = ref.columns.tolist()
    available_cols = [c for c in ref_cols if c in output.columns]
    output = output[available_cols]

    # Step 5: Save
    output.to_csv(OUTPUT_CSV, index=False)
    logger.info("Saved regenerated data to %s", OUTPUT_CSV)

    # Step 6: Compare with reference (only for test symbols)
    ref_test = ref[ref["instrument"].isin(test_symbols)].copy()
    diffs = compare_with_reference(ref_test, output, factor_cols)

    elapsed = time.time() - start
    logger.info("Total time: %.1fs", elapsed)


if __name__ == "__main__":
    main()
