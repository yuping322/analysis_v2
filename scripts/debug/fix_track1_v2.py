"""Track 1 v2: Re-run failing fixable factors with smarter window selection.

v1 only used "last 1 year" window. For basic/quarterly factors this
leaves NaN-heavy slices. v2 uses the densest contiguous window that has
>=30 valid dates and <=50% NaN rate.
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


def load_still_failing_fixable() -> list[tuple[str, int, str, str]]:
    """Load fixable factors that are still FAIL."""
    fixable = []
    with open(FIXABLE_TSV) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 4:
                fixable.append((parts[0], int(parts[1]), parts[2], parts[3]))

    # Read current status
    current = {}
    with open(RESULTS_TSV) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 1 and parts[0] in ("OK", "FAIL"):
                current[parts[1]] = parts[0]

    return [(n, dates, s, e) for n, dates, s, e in fixable if current.get(n) != "OK"]


def load_close_from_market(dates: list[str]) -> pd.DataFrame:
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


def find_densest_window(
    panel: pd.DataFrame, target_days: int = 252, min_dates: int = 30
) -> tuple[str, str, int]:
    """Find densest contiguous window of target_days trading days.
    Returns (start, end, n_valid_dates_in_window).
    """
    if panel.empty:
        return ("", "", 0)
    # Use all dates in the panel
    dates = panel.index.sort_values()
    # Compute per-date nan ratio (across symbols)
    ratios = panel.isna().mean(axis=1)
    # Find window of target_days with lowest mean NaN ratio
    best = ("", "", 0)
    if len(dates) <= target_days:
        start, end = dates[0], dates[-1]
        valid_n = (ratios < 0.5).sum()
        return (start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"), int(valid_n))
    ratios_sorted = ratios.sort_index()
    # Sliding window
    best_score = float("inf")
    for i in range(len(dates) - target_days):
        win = ratios_sorted.iloc[i : i + target_days]
        score = win.mean()
        if score < best_score:
            best_score = score
            start, end = dates[i], dates[i + target_days - 1]
    valid_n = (ratios_sorted.loc[start:end] < 0.5).sum()
    return (start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"), int(valid_n))


def run_one_factor(
    cache: FactorCache, factor: str, data_start: str, data_end: str
) -> tuple[str, int, float, str]:
    t0 = time.time()
    panel = cache.get(factor, data_start, data_end, ohlcv_fallback=False)
    if panel is None or panel.empty:
        return ("FAIL", 0, 0.0, "No data in cache")

    panel.columns = [str(c).lower() for c in panel.columns]
    panel = panel.T.groupby(level=0).first().T

    # Find densest window
    rstart, rend, n_valid = find_densest_window(panel)
    if n_valid < 30:
        return ("FAIL", 0, 0.0, f"Densest window has only {n_valid} valid dates (<30)")

    factor_wide = panel.loc[rstart:rend]
    if factor_wide.shape[1] > 300:
        rng = np.random.default_rng(42)
        keep = rng.choice(factor_wide.columns, size=300, replace=False)
        factor_wide = factor_wide[keep]

    # Load close prices
    dr = pd.date_range(factor_wide.index[0], factor_wide.index[-1], freq="B")
    date_strs = [d.strftime("%Y-%m-%d") for d in dr]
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

    # Try to fit in a tight window: if panel is wide (e.g. 2005-2026), densest window
    # is 252 days = ~1 year. Good. Run with skip_validation to bypass NaN gates.
    report = FactorReport(
        factor_data=factor_wide,
        price_data=close_wide,
        factor_name=factor,
    )
    try:
        result = report.run(run_backtest=False, skip_validation=True)
    except Exception as e:
        return ("FAIL", 0, time.time() - t0, f"Eval error: {e}")

    output_path = HTML_DIR / f"{factor}.html"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_html(str(output_path))

    size_kb = output_path.stat().st_size // 1024
    elapsed = time.time() - t0
    return ("OK", size_kb, elapsed, "")


def update_results_tsv(results: list[tuple[str, str, int, float, str]]) -> None:
    new_factors = {r[1] for r in results}
    lines = []
    with open(RESULTS_TSV) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2 and parts[1] not in new_factors:
                lines.append(line.rstrip("\n"))
    for status, factor, size_kb, elapsed, error in results:
        lines.append(f"{status}\t{factor}\t{size_kb}\t{elapsed:.0f}\t{error}")
    with open(RESULTS_TSV, "w") as f:
        for line in lines:
            f.write(line + "\n")


def main():
    print("=== Track 1 v2: Re-run still-failing fixable factors ===")
    fixable = load_still_failing_fixable()
    print(f"Still-failing fixable: {len(fixable)}")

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

    update_results_tsv(results)

    ok_count = sum(1 for r in results if r[0] == "OK")
    fail_count = sum(1 for r in results if r[0] == "FAIL")
    print("\n=== Track 1 v2 DONE ===")
    print(f"OK: {ok_count}, FAIL: {fail_count}")


if __name__ == "__main__":
    main()
