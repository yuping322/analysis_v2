"""Phase 2 v2: Parallel re-run of FAIL factors with data, fixed date range."""

from __future__ import annotations

import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

# Suppress validation warnings (we know many factors have high NaN)
warnings.filterwarnings("ignore", category=UserWarning)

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
        pf = MARKET_DATA / f"date={dt}" / "data.parquet"
        if pf.exists():
            try:
                df = pd.read_parquet(pf)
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


def run_one_worker(args: tuple) -> tuple:
    """Worker function: run FactorReport for one factor."""
    factor, scan_start, scan_end = args
    t0 = time.time()

    try:
        from analysis_v2.core import FactorCache
        from analysis_v2.evaluation.reporting.factor_report import FactorReport

        cache = FactorCache()

        # Load full scan range, then filter to most recent year from actual data
        factor_wide = cache.get(factor, scan_start, scan_end, ohlcv_fallback=False)
        if factor_wide is None or factor_wide.empty:
            return ("FAIL", factor, 0, 0, f"No data in {scan_start}~{scan_end}")

        # Normalize
        factor_wide.columns = [str(c).lower() for c in factor_wide.columns]
        factor_wide = factor_wide.T.groupby(level=0).first().T

        # Find actual valid dates and take most recent year
        non_na = factor_wide.notna().any(axis=1)
        valid_dates = factor_wide.index[non_na]
        if len(valid_dates) == 0:
            return ("FAIL", factor, 0, 0, "All NaN")

        last_valid = valid_dates[-1]
        if (last_valid - valid_dates[0]).days > 365:
            cutoff = last_valid - pd.Timedelta(days=365)
            factor_wide = factor_wide.loc[factor_wide.index >= cutoff]

        # Subsample symbols
        if factor_wide.shape[1] > 300:
            rng = np.random.default_rng(42)
            keep = rng.choice(factor_wide.columns, size=300, replace=False)
            factor_wide = factor_wide[keep]

        # Load close prices
        date_range = pd.date_range(
            factor_wide.index[0], factor_wide.index[-1], freq="B"
        )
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
        result = report.run(run_backtest=False, skip_validation=close_wide is None)

        output_path = HTML_DIR / f"{factor}.html"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report.to_html(str(output_path))

        size_kb = output_path.stat().st_size // 1024
        elapsed = time.time() - t0

        info = ""
        if result.score:
            info += f"Score={result.score.total_score:.1f} Grade={result.score.grade} "
        if result.quality_gate and result.quality_gate.ic_analysis:
            ic = result.quality_gate.ic_analysis
            info += f"IC={ic.ic_mean:.4f} IR={ic.ic_ir:.3f}"

        return ("OK", factor, size_kb, int(elapsed), info.strip())

    except Exception as e:
        return ("FAIL", factor, 0, int(time.time() - t0), f"Error: {e}")


def main():
    print("=== Phase 2 v2: Parallel re-run of FAIL factors ===", flush=True)

    # Load scan results
    scan = json.loads(Path("/tmp/scan_results_fast.json").read_text())
    has_enough = scan["has_enough"]
    has_some = scan["has_some"]

    # Build task list: >= 30 dates first, then 20-29 dates
    tasks = []
    for f, d in sorted(has_enough.items()):
        tasks.append((f, d["first_date"], d["last_date"]))
    for f, d in sorted(has_some.items()):
        if d["n_dates"] >= 20:
            tasks.append((f, d["first_date"], d["last_date"]))

    # Skip already-processed factors (check for new OK entries in results.tsv)
    already_done = set()
    if RESULTS_TSV.exists():
        with open(RESULTS_TSV) as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    already_done.add(parts[1])

    # Only skip factors that have OK status (new entries from this run)
    new_ok = set()
    if RESULTS_TSV.exists():
        with open(RESULTS_TSV) as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 2 and parts[0] == "OK":
                    # Check if this is a recently added factor (from scan results)
                    if parts[1] in has_enough or parts[1] in has_some:
                        new_ok.add(parts[1])

    remaining = [(f, s, e) for f, s, e in tasks if f not in new_ok]
    print(f"Total tasks: {len(tasks)}", flush=True)
    print(f"Already OK (skipping): {len(new_ok)}", flush=True)
    print(f"Remaining: {len(remaining)}", flush=True)

    if not remaining:
        print("Nothing to do!", flush=True)
        return

    # Run with 6 parallel workers
    n_workers = 6
    print(f"Workers: {n_workers}", flush=True)
    print(f"Estimated time: {len(remaining) * 80 / n_workers / 60:.0f} min", flush=True)

    results = []
    t_total = time.time()
    completed = 0

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        future_to_factor = {
            executor.submit(run_one_worker, task): task[0] for task in remaining
        }

        for future in as_completed(future_to_factor):
            factor = future_to_factor[future]
            completed += 1
            try:
                status, fac, size_kb, elapsed, info = future.result()
            except Exception as e:
                status, fac, size_kb, elapsed, info = (
                    "FAIL",
                    factor,
                    0,
                    0,
                    f"Crash: {e}",
                )

            results.append((status, fac, size_kb, elapsed, info))
            print(
                f"[{completed}/{len(remaining)}] {fac}: {status} {size_kb}KB {elapsed}s {info}",
                flush=True,
            )

            # Write log
            log_path = LOG_DIR / f"{fac}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(f"{status}\t{fac}\t{size_kb}\t{elapsed}\t{info}\n")

            # Append to results.tsv every 10 completions
            if completed % 10 == 0 or completed == len(remaining):
                # Remove old FAIL entries for these factors first
                newly_done = {r[1] for r in results[-10:]}
                lines_to_keep = []
                if RESULTS_TSV.exists():
                    with open(RESULTS_TSV) as f:
                        for line in f:
                            parts = line.strip().split("\t")
                            if (
                                len(parts) >= 2
                                and parts[1] in newly_done
                                and parts[0] == "FAIL"
                            ):
                                continue  # Skip old FAIL entry, will be replaced
                            lines_to_keep.append(line.rstrip("\n"))

                # Add new results
                for s, fac, sz, el, inf in results[-10:]:
                    lines_to_keep.append(f"{s}\t{fac}\t{sz}\t{el}\t{inf}")

                with open(RESULTS_TSV, "w") as f:
                    f.write("\n".join(lines_to_keep) + "\n")

            if completed % 20 == 0:
                elapsed_total = time.time() - t_total
                eta = elapsed_total / completed * (len(remaining) - completed)
                ok_so_far = sum(1 for r in results if r[0] == "OK")
                print(
                    f"  --- Progress: {completed}/{len(remaining)}, OK={ok_so_far}, ETA={eta / 60:.0f}min ---",
                    flush=True,
                )

    ok_count = sum(1 for r in results if r[0] == "OK")
    fail_count = sum(1 for r in results if r[0] == "FAIL")
    total_elapsed = time.time() - t_total
    print(f"\n=== DONE ({total_elapsed / 60:.0f} min) ===", flush=True)
    print(f"OK: {ok_count}, FAIL: {fail_count}", flush=True)


if __name__ == "__main__":
    main()
