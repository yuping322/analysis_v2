"""Phase 2: Re-run FAIL factors that have data, using FactorCache + FactorReport."""

from __future__ import annotations

import json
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


def run_one(factor: str, start_str: str, end_str: str) -> tuple[str, int, float, str]:
    """Run FactorReport for one factor. Returns (status, size_kb, time_s, error)."""
    t0 = time.time()
    cache = FactorCache()

    # Use most recent year of data
    start_dt = pd.Timestamp(start_str)
    end_dt = pd.Timestamp(end_str)
    if (end_dt - start_dt).days > 365:
        report_start = (end_dt - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
    else:
        report_start = start_str
    report_end = end_str

    factor_wide = cache.get(factor, report_start, report_end, ohlcv_fallback=False)
    if factor_wide is None or factor_wide.empty:
        return ("FAIL", 0, 0.0, f"No data in {report_start}~{report_end}")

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

    report = FactorReport(
        factor_data=factor_wide,
        price_data=close_wide,
        factor_name=factor,
    )
    try:
        result = report.run(run_backtest=False, skip_validation=close_wide is None)
    except Exception as e:
        return ("FAIL", 0, time.time() - t0, f"Eval error: {e}")

    output_path = HTML_DIR / f"{factor}.html"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_html(str(output_path))

    size_kb = output_path.stat().st_size // 1024
    elapsed = time.time() - t0

    score_str = ""
    if result.score:
        score_str = f"Score={result.score.total_score:.1f} Grade={result.score.grade}"
    ic_str = ""
    if result.quality_gate and result.quality_gate.ic_analysis:
        ic = result.quality_gate.ic_analysis
        ic_str = f"IC={ic.ic_mean:.4f} IR={ic.ic_ir:.3f}"

    return ("OK", size_kb, elapsed, f"{score_str} {ic_str}".strip())


def main():
    print("=== Phase 2: Re-run FAIL factors with data ===")

    # Load scan results
    scan = json.loads(Path("/tmp/scan_results_fast.json").read_text())
    has_enough = scan["has_enough"]  # >= 30 dates
    has_some = scan["has_some"]  # < 30 dates

    # Prioritize: >= 30 dates first, then 20-29 dates
    to_run = []
    for f, d in sorted(has_enough.items()):
        to_run.append((f, d["first_date"], d["last_date"], d["n_dates"]))
    for f, d in sorted(has_some.items()):
        if d["n_dates"] >= 20:
            to_run.append((f, d["first_date"], d["last_date"], d["n_dates"]))

    print(f"Factors to run: {len(to_run)}")
    print(f"  >= 30 dates: {len(has_enough)}")
    print(f"  20-29 dates: {sum(1 for _, _, _, n in to_run if n < 30)}")

    # Run sequentially, appending results as we go
    results = []
    t_total = time.time()

    for i, (factor, start_str, end_str, n_dates) in enumerate(to_run, 1):
        print(
            f"\n[{i}/{len(to_run)}] {factor} ({n_dates} dates, {start_str}~{end_str})"
        )
        try:
            status, size_kb, elapsed, info = run_one(factor, start_str, end_str)
        except Exception as e:
            status, size_kb, elapsed, info = ("FAIL", 0, 0.0, f"Exception: {e}")
            traceback.print_exc()

        print(f"  -> {status}  {size_kb}KB  {elapsed:.0f}s  {info}")
        results.append((status, factor, size_kb, int(elapsed), info))

        # Write log
        log_path = LOG_DIR / f"{factor}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(f"{status}\t{factor}\t{size_kb}\t{int(elapsed)}\t{info}\n")

        # Append to results.tsv every 5 factors
        if i % 5 == 0 or i == len(to_run):
            with open(RESULTS_TSV, "a") as f:
                f.writelines(
                    f"{s}\t{fac}\t{sz}\t{el}\t{inf}\n"
                    for s, fac, sz, el, inf in results[-5:]
                )

        eta = (time.time() - t_total) / i * (len(to_run) - i)
        print(f"  ETA: {eta / 60:.0f} min remaining")

    ok_count = sum(1 for r in results if r[0] == "OK")
    fail_count = sum(1 for r in results if r[0] == "FAIL")
    print("\n=== DONE ===")
    print(f"OK: {ok_count}, FAIL: {fail_count}")


if __name__ == "__main__":
    main()
