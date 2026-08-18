"""Track 1: Re-run 231 fixable factors with auto-detected data range.

These factors have >=30 dates of data but the original batch used
a fixed 2024-01-01~2025-12-31 range that didn't match their data.
"""

from __future__ import annotations

import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.evaluation.reporting.factor_report import FactorReport

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
HTML_DIR = PROJECT_ROOT / "data_cache" / "temp" / "research" / "html_reports" / "html"
LOG_DIR = PROJECT_ROOT / "data_cache" / "temp" / "research" / "html_reports" / "logs"
SUMMARY_DIR = (
    PROJECT_ROOT / "data_cache" / "temp" / "research" / "html_reports" / "summary"
)
RESULTS_TSV = SUMMARY_DIR / "results.tsv"
MARKET_DATA = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"
FIXABLE_TSV = PROJECT_ROOT / "data_cache" / "temp" / "fixable_factors.tsv"


def load_fixable() -> list[tuple[str, int, str, str]]:
    """Load fixable factors from TSV: name, n_dates, start, end."""
    factors = []
    with open(FIXABLE_TSV) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 4:
                factors.append((parts[0], int(parts[1]), parts[2], parts[3]))
    return factors


def load_close_from_market(dates: list[str]) -> pd.DataFrame:
    """Load close prices from market_data for given date strings."""
    close_series = {}
    for dt in dates:
        parquet_file = MARKET_DATA / f"date={dt}" / "data.parquet"
        if parquet_file.exists():
            try:
                df = pd.read_parquet(parquet_file)
                if "close" in df.columns:
                    s = df.set_index("symbol")["close"]
                    s = s[~s.index.duplicated(keep="last")]
                    close_series[dt] = s.astype(float)
            except Exception:
                pass
    if not close_series:
        return pd.DataFrame()
    close_df = pd.DataFrame(close_series).T.sort_index()
    close_df.index = pd.to_datetime(close_df.index)
    close_df.columns = [str(c).lower() for c in close_df.columns]
    close_df = close_df.T.groupby(level=0).first().T
    return close_df.astype(float)


def run_one_factor(
    cache: FactorCache, factor: str, data_start: str, data_end: str
) -> tuple[str, int, float, str]:
    """Run html-report for one factor. Returns (status, size_kb, time_s, error)."""
    t0 = time.time()

    # Determine date range for report: most recent year
    start_dt = pd.Timestamp(data_start)
    end_dt = pd.Timestamp(data_end)
    if (end_dt - start_dt).days > 365:
        report_start = (end_dt - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
    else:
        report_start = data_start
    report_end = data_end

    # Load factor data
    factor_wide = cache.get(factor, report_start, report_end, ohlcv_fallback=False)
    if factor_wide is None or factor_wide.empty:
        return ("FAIL", 0, 0.0, f"No data in range {report_start} ~ {report_end}")

    factor_wide.columns = [str(c).lower() for c in factor_wide.columns]
    factor_wide = factor_wide.T.groupby(level=0).first().T

    if factor_wide.shape[1] > 300:
        rng = np.random.default_rng(42)
        keep = rng.choice(factor_wide.columns, size=300, replace=False)
        factor_wide = factor_wide[keep]

    # Load close prices
    date_range = pd.date_range(factor_wide.index[0], factor_wide.index[-1], freq="B")
    date_strs = [d.strftime("%Y-%m-%d") for d in date_range]
    close_wide = load_close_from_market(date_strs)

    if not close_wide.empty:
        common_syms = factor_wide.columns.intersection(close_wide.columns)
        common_dates = factor_wide.index.intersection(close_wide.index)
        if len(common_syms) > 0 and len(common_dates) > 0:
            factor_wide = factor_wide.loc[common_dates, common_syms]
            close_wide = close_wide.loc[common_dates, common_syms]
        else:
            close_wide = None
    else:
        close_wide = None

    # Run FactorReport
    report = FactorReport(
        factor_data=factor_wide,
        price_data=close_wide,
        factor_name=factor,
    )
    try:
        result = report.run(run_backtest=False, skip_validation=close_wide is None)
    except Exception as e:
        return ("FAIL", 0, time.time() - t0, f"Eval error: {e}")

    # Save HTML
    output_path = HTML_DIR / f"{factor}.html"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_html(str(output_path))

    size_kb = output_path.stat().st_size // 1024
    elapsed = time.time() - t0
    return ("OK", size_kb, elapsed, "")


def update_results_tsv(results: list[tuple[str, str, int, float, str]]) -> None:
    """Update results.tsv: remove old FAIL rows for these factors, append new rows."""
    new_factors = {r[1] for r in results}
    # Read existing
    lines = []
    with open(RESULTS_TSV) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2 and parts[1] not in new_factors:
                lines.append(line.rstrip("\n"))
    # Append new
    for status, factor, size_kb, elapsed, error in results:
        lines.append(f"{status}\t{factor}\t{size_kb}\t{elapsed:.0f}\t{error}")
    with open(RESULTS_TSV, "w") as f:
        for line in lines:
            f.write(line + "\n")


def main():
    print("=== Track 1: Re-run Fixable Factors ===")
    fixable = load_fixable()
    print(f"Fixable factors: {len(fixable)}")

    cache = FactorCache()
    results = []
    for i, (factor, n_dates, data_start, data_end) in enumerate(fixable, 1):
        print(
            f"\n[{i}/{len(fixable)}] {factor} ({n_dates} dates, {data_start}~{data_end})"
        )
        try:
            status, size_kb, elapsed, error = run_one_factor(
                cache, factor, data_start, data_end
            )
        except Exception as e:
            status, size_kb, elapsed, error = ("FAIL", 0, 0.0, f"Exception: {e}")
            traceback.print_exc()

        print(f"  -> {status}  {size_kb}KB  {elapsed:.0f}s  {error}")
        results.append((status, factor, size_kb, elapsed, error))

        log_path = LOG_DIR / f"{factor}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(f"{status}\t{factor}\t{size_kb}\t{elapsed:.0f}\t{error}\n")

    # Update results.tsv
    update_results_tsv(results)

    ok_count = sum(1 for r in results if r[0] == "OK")
    fail_count = sum(1 for r in results if r[0] == "FAIL")
    print("\n=== Track 1 DONE ===")
    print(f"OK: {ok_count}, FAIL: {fail_count}")


if __name__ == "__main__":
    main()
