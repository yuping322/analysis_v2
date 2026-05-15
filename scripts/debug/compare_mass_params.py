"""比较 MASS 两套参数与商业数据的相关性.

公式 A (标准):  SUM(EMA(HL,9)/EMA(EMA(HL,9),9),  25)  — 映射文档
公式 B (当前):  SUM(EMA(HL,9)/EMA(EMA(HL,9),25), 6)   — momentum.py 实际

用法:
    uv run python scripts/debug/compare_mass_params.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

PROJ_ROOT = Path(__file__).resolve().parents[2]
COMM_DATA_DIR = PROJ_ROOT / "data_cache" / "ml_data" / "factors"


def _norm_symbol(s):
    """Convert XSHE/XSHG suffix to SZ/SH."""
    s = str(s).strip()
    s = s.replace(".XSHE", ".SZ").replace(".XSHG", ".SH")
    return s


def load_commercial_multi(lookback_start: str, date: str) -> pd.DataFrame:
    """Load commercial CSV files across date range for per-stock time series.

    Each CSV has OHLCV + computed factors for all stocks on one date.
    Concatenate multiple CSVs to build time series per stock.
    """
    import glob
    import os

    year = date[:4]
    csv_dir = COMM_DATA_DIR / year
    if not csv_dir.exists():
        raise FileNotFoundError(f"Commercial CSV directory not found: {csv_dir}")

    # Get all CSV files in range
    all_csvs = sorted(glob.glob(str(csv_dir / "factors_*.csv")))
    target_csvs = []
    for csv_path in all_csvs:
        csv_date_str = os.path.basename(csv_path).replace("factors_", "").replace(".csv", "")
        csv_date = f"{csv_date_str[:4]}-{csv_date_str[4:6]}-{csv_date_str[6:]}"
        if lookback_start <= csv_date <= date:
            target_csvs.append((csv_date, csv_path))

    if not target_csvs:
        raise FileNotFoundError(f"No commercial CSVs in range {lookback_start}..{date}")

    dfs = []
    cols_needed = ["instrument", "trade_date", "open", "high", "low", "close", "volume", "MASS"]
    for csv_date, csv_path in target_csvs:
        df = pd.read_csv(csv_path, usecols=lambda c: c in cols_needed)
        df["date"] = csv_date
        df["symbol"] = df["instrument"].apply(_norm_symbol)
        dfs.append(df)

    result = pd.concat(dfs, ignore_index=True)
    result = result.drop_duplicates(subset=["symbol", "date"], keep="first")
    result = result.sort_values(["symbol", "date"]).reset_index(drop=True)
    return result


def compute_mass(daily: pd.DataFrame, ema2_span: int, rolling_sum: int) -> pd.Series:
    """Compute MASS with given parameters.

    MASS = SUM(EMA(HL, 9) / EMA(EMA(HL, 9), ema2_span), rolling_sum)
    """
    hl = daily["high"] - daily["low"]
    ema1 = hl.groupby(daily["symbol"]).transform(
        lambda x: x.ewm(span=9, adjust=False).mean()
    )
    ema2 = (
        ema1.groupby(daily["symbol"])
        .transform(lambda x: x.ewm(span=ema2_span, adjust=False).mean())
        .replace(0, np.nan)
    )
    mass = (
        (ema1 / ema2)
        .groupby(daily["symbol"])
        .transform(lambda x: x.rolling(rolling_sum, min_periods=1).sum())
    )
    return mass


def load_commercial(date: str) -> pd.DataFrame:
    """Load single day commercial CSV, extract MASS."""
    date_str = date.replace("-", "")
    csv_path = COMM_DATA_DIR / date[:4] / f"factors_{date_str}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Commercial CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    df["symbol"] = df["instrument"].apply(_norm_symbol)
    return df[["symbol", "MASS"]].dropna()


def main():
    # Test dates: (target_date, lookback_start)
    # lookback needs at least ~60 trading days for MASS EMAs to stabilize
    test_dates = [
        ("2024-01-02", "2023-10-01"),
        ("2024-06-04", "2024-03-01"),
        ("2024-07-01", "2024-04-01"),
        ("2026-05-11", "2026-02-01"),
    ]

    # Formula A (mapping doc):  ema2=9,  sum=25
    # Formula B (momentum.py):  ema2=25, sum=6
    # Also add our pre-computed mass from factors.parquet for reference
    params = [
        ("A: EMA(9)/EMA(9) sum=25", 9, 25),
        ("B: EMA(9)/EMA(25) sum=6",  25, 6),
    ]

    # Also try Formula C: EMA(9)/EMA(9) sum=6 (change only rolling sum)
    # And Formula D: EMA(9)/EMA(25) sum=25 (change only second EMA)
    extra_params = [
        ("C: EMA(9)/EMA(9) sum=6",   9, 6),
        ("D: EMA(9)/EMA(25) sum=25", 25, 25),
    ]

    results = []

    for date, lookback_start in test_dates:
        print(f"\n{'='*70}")
        print(f"  Date: {date}  (lookback: {lookback_start})")
        print(f"{'='*70}")

        # Load commercial MASS for the target date (reference)
        try:
            comm = load_commercial(date)
        except FileNotFoundError as e:
            print(f"  SKIP — {e}")
            continue
        print(f"  Commercial reference stocks: {len(comm)}")

        # Load commercial CSVs across date range for OHLCV time series
        try:
            daily = load_commercial_multi(lookback_start, date)
        except FileNotFoundError as e:
            print(f"  SKIP — {e}")
            continue
        print(f"  Commercial CSVs loaded: {daily['date'].nunique()} dates, "
              f"{daily['symbol'].nunique()} symbols, {len(daily)} rows")

        # Filter target date's reference to symbols we have time series for
        market_symbols = set(daily["symbol"].unique())
        comm = comm[comm["symbol"].isin(market_symbols)]
        print(f"  Common symbols at target date: {len(comm)}")

        # Also compute pre-computed mass from factors.parquet for reference
        mass_stored = None
        year_dir = date[:4]
        factor_parquet = PROJ_ROOT / "data_cache" / "factors" / year_dir / date / "factors.parquet"
        if factor_parquet.exists():
            try:
                fp = pd.read_parquet(str(factor_parquet), columns=["date", "symbol", "mass"])
                mass_stored = fp[fp["date"] == date][["symbol", "mass"]].dropna()
                mass_stored = mass_stored.rename(columns={"mass": "mass_stored"})
                print(f"  Stored mass from factors.parquet: {len(mass_stored)} symbols")
            except Exception as e:
                print(f"  Stored mass not available: {e}")

        for label, ema2_span, rolling_sum in [*params, *extra_params]:
            mass_series = compute_mass(daily, ema2_span, rolling_sum)

            # Extract target date value
            merged = pd.DataFrame({
                "symbol": daily["symbol"],
                "date": daily["date"],
                "mass": mass_series,
            })
            target = merged[merged["date"] == date][["symbol", "mass"]].dropna()

            # Merge with commercial
            compare = comm.merge(target, on="symbol", how="inner").dropna()
            n = len(compare)
            if n < 10:
                print(f"  {label:30s} → Only {n} common stocks, skipping")
                continue

            pcorr, _ = pearsonr(compare["MASS"], compare["mass"])
            scorr, _ = spearmanr(compare["MASS"], compare["mass"])
            scale = compare["mass"].std() / compare["MASS"].std() if compare["MASS"].std() > 0 else np.nan

            print(f"  {label:30s} →  N={n:5d}  Pearson={pcorr:.4f}  Spearman={scorr:.4f}  ScaleR={scale:.2f}")

            results.append({
                "date": date,
                "params": label,
                "ema2_span": ema2_span,
                "rolling_sum": rolling_sum,
                "n": n,
                "pearson": round(pcorr, 4),
                "spearman": round(scorr, 4),
                "scale_ratio": round(scale, 2) if not np.isnan(scale) else None,
            })

        # Compare stored mass against commercial
        if mass_stored is not None:
            compare_stored = comm.merge(mass_stored, on="symbol", how="inner").dropna()
            n = len(compare_stored)
            if n >= 10:
                pcorr, _ = pearsonr(compare_stored["MASS"], compare_stored["mass_stored"])
                scorr, _ = spearmanr(compare_stored["MASS"], compare_stored["mass_stored"])
                scale = (compare_stored["mass_stored"].std() / compare_stored["MASS"].std()
                         if compare_stored["MASS"].std() > 0 else np.nan)
                print(f"  {'Stored (factors.parquet)':30s} →  N={n:5d}  Pearson={pcorr:.4f}  Spearman={scorr:.4f}  ScaleR={scale:.2f}")
                results.append({
                    "date": date,
                    "params": "Stored (factors.parquet)",
                    "ema2_span": None,
                    "rolling_sum": None,
                    "n": n,
                    "pearson": round(pcorr, 4),
                    "spearman": round(scorr, 4),
                    "scale_ratio": round(scale, 2) if not np.isnan(scale) else None,
                })

        # Also benchmark batch compute's MASS (which uses ema2=9, sum=25)
        # This is the same as Formula A above
        # And our stored factor parquet MASS (momentum.py output)

    print(f"\n{'='*70}")
    print("  SUMMARY")
    print(f"{'='*70}")
    summary = pd.DataFrame(results)
    if not summary.empty:
        print(summary.to_string(index=False))

        print("\n  Per-parameter averages:")
        for label in [p[0] for p in params]:
            subset = summary[summary["params"] == label]
            if not subset.empty:
                print(f"  {label:30s} → "
                      f"mean Pearson={subset['pearson'].mean():.4f}  "
                      f"mean Spearman={subset['spearman'].mean():.4f}  "
                      f"over {len(subset)} dates")
    else:
        print("  No results collected.")

    return summary


if __name__ == "__main__":
    summary = main()
