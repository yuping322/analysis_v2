"""Track 1 v5: Auto-detect range + parallel workers.

Key improvements over v4:
- No dependency on fixable_factors.tsv
- Auto-detect data range from scan_results_fast.json or error messages
- Skip truly-none factors in O(1) (no cache.get() call)
- Handle all FAIL categories (window mismatch, not found, no data)
- Parse available dates from error messages for fallback
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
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
SCAN_JSON = Path("/tmp/scan_results_fast.json")
FIXABLE_TSV = PROJECT_ROOT / "data_cache" / "temp" / "fixable_factors.tsv"

TIMEOUT_TMP_DIR = LOG_DIR / "_timeout_tmp"


class TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    msg = "factor evaluation timed out"
    raise TimeoutError(msg)


def load_scan_results() -> dict:
    """Load pre-computed scan results (factor -> date ranges)."""
    if SCAN_JSON.exists():
        try:
            return json.loads(SCAN_JSON.read_text())
        except Exception:
            return {}
    return {}


def load_fixable_ranges() -> dict[str, tuple]:
    """Load fixable_factors.tsv as fallback."""
    ranges = {}
    if FIXABLE_TSV.exists():
        try:
            with open(FIXABLE_TSV) as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) >= 4:
                        ranges[parts[0]] = (parts[2], parts[3])
        except Exception:
            pass
    return ranges


def load_all_fail_factors() -> list[dict]:
    """Load all FAIL factors from results.tsv with error info."""
    results = []
    with open(RESULTS_TSV) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 5 and parts[0] == "FAIL":
                factor_name = parts[1]
                error_msg = parts[4]
                results.append(
                    {
                        "name": factor_name,
                        "error": error_msg,
                        "orig_size": parts[2],
                        "orig_elapsed": parts[3],
                    }
                )
    return results


def categorize_factor(factor: dict, scan: dict, fixable: dict) -> dict:
    """Determine factor category and best data range."""
    name = factor["name"]
    error = factor["error"]
    category = "unknown"
    data_start = None
    data_end = None
    skip = False
    skip_reason = ""

    # Category 1: Explicitly stated "not found in cache"
    if "not found in cache" in error:
        category = "not_found_in_cache"
        skip = True
        skip_reason = "not found in cache"

    # Category 2: "No data in cache"
    elif "No data in cache" in error:
        category = "no_data_in_cache"
        skip = True
        skip_reason = "no data in cache"

    # Category 3: Window mismatch -- extract available dates from error
    elif "no data between" in error:
        category = "window_mismatch"

        # Try fixable ranges first (most reliable)
        if name in fixable:
            data_start, data_end = fixable[name]

        # Try scan results next
        if not data_start and name in scan.get("has_enough", {}):
            d = scan["has_enough"][name]
            data_start = d["first_date"]
            data_end = d["last_date"]
        elif not data_start and name in scan.get("has_some", {}):
            d = scan["has_some"][name]
            data_start = d["first_date"]
            data_end = d["last_date"]

        # Parse error message for available dates (fallback)
        if not data_start:
            m = re.search(r"Available dates: (\S+) to (\S+)", error)
            if m:
                data_start = m.group(1)
                data_end = m.group(2)

        # Check truly_none in scan results
        if name in scan.get("truly_none", []):
            skip = True
            skip_reason = "window_mismatch but scan shows no data"

    # Category 4: Other
    else:
        # Known fixed bug: "cannot reindex" caused by duplicate symbols in parquet files
        # The dedup fix in load_close_from_market() handles this. Retry with wide default range.
        if "cannot reindex on an axis with duplicate labels" in error:
            return {
                "name": name,
                "category": "unrecognized_fixed",
                "data_start": "2020-01-01",
                "data_end": "2026-01-01",
                "skip": False,
                "skip_reason": "",
                "error": error,
            }
        category = "other"
        skip = True
        skip_reason = f"unrecognized error: {error[:60]}"

    # Override: if scan shows data exists, retry skipped factors
    if skip and (
        name in scan.get("has_enough", {}) or name in scan.get("has_some", {})
    ):
        d = scan.get("has_enough", {}).get(name) or scan.get("has_some", {}).get(name)
        if d:
            skip = False
            skip_reason = ""
            category = "now_available"
            data_start = d["first_date"]
            data_end = d["last_date"]

    return {
        "name": name,
        "category": category,
        "data_start": data_start,
        "data_end": data_end,
        "skip": skip,
        "skip_reason": skip_reason,
        "error": error,
    }


def load_close_from_market(dates: list[str]) -> pd.DataFrame:
    """Load close prices from market_data/stock_daily for given dates.

    Returns DataFrame with date as index and symbol as columns (lowercase).
    """
    close_series = {}
    for dt in dates:
        parquet_file = MARKET_DATA / f"date={dt}" / "data.parquet"
        if parquet_file.exists():
            try:
                df = pd.read_parquet(parquet_file)
                if "close" in df.columns:
                    s = df.set_index("symbol")["close"]
                    # Dedup symbols (some parquet files have duplicate entries)
                    if s.index.duplicated().any():
                        s = s.groupby(level=0).last()
                    s.index = s.index.str.lower()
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


def update_one_in_tsv(
    factor: str, status: str, size_kb: int, elapsed: float, error: str = ""
) -> None:
    """Incrementally update one row in results.tsv (atomic write)."""
    if not RESULTS_TSV.exists():
        RESULTS_TSV.write_text(
            f"{status}\t{factor}\t{size_kb}\t{int(elapsed)}\t{error}\n"
        )
        return
    lines = RESULTS_TSV.read_text().splitlines()
    new_line = f"{status}\t{factor}\t{size_kb}\t{int(elapsed)}\t{error}"
    new_lines = []
    replaced = False
    for line in lines:
        parts = line.split("\t")
        if len(parts) >= 2 and parts[1] == factor:
            new_lines.append(new_line)
            replaced = True
        else:
            new_lines.append(line)
    if not replaced:
        new_lines.append(new_line)
    tmp = RESULTS_TSV.with_suffix(f".tsv.tmp.{os.getpid()}")
    tmp.write_text("\n".join(new_lines) + "\n")
    tmp.rename(RESULTS_TSV)


def run_one_factor(
    cache: FactorCache,
    factor: str,
    data_start: str,
    data_end: str,
    idx: int,
    total: int,
    timeout: int,
    min_dates_shape: int = 30,
) -> tuple[str, int, float, str]:
    """Run one factor with auto-detected range, per-factor timeout."""
    t0 = time.time()
    panel = None
    try:
        panel = cache.get(factor, data_start, data_end, ohlcv_fallback=False)
    except Exception as e:
        err_str = str(e)
        # Auto-retry: when cache.get() fails with "no data between X and Y"
        # but error has "Available dates: A to B", retry with available dates
        m = re.search(r"Available dates: (\S+) to (\S+)", err_str)
        if m and "no data between" in err_str:
            retry_ds, retry_de = m.group(1), m.group(2)
            try:
                panel = cache.get(factor, retry_ds, retry_de, ohlcv_fallback=False)
            except Exception as e2:
                return (
                    "FAIL",
                    0,
                    0.0,
                    f"Window mismatch retry failed: {str(e2)[:100]}",
                )
        else:
            return ("FAIL", 0, 0.0, f"Cache error: {str(e)[:100]}")

    if panel is None or (hasattr(panel, "empty") and panel.empty):
        return ("FAIL", 0, 0.0, "No data in cache with auto-detected range")

    factor_wide = panel.copy()
    factor_wide.columns = [str(c).lower() for c in factor_wide.columns]
    # Dedup after lowercase normalization
    factor_wide = factor_wide.T.groupby(level=0).first().T

    # Drop symbols with >90% NaN rate before shape checks
    nan_frac = factor_wide.isna().mean(axis=0)
    before = factor_wide.shape[1]
    factor_wide = factor_wide.loc[:, nan_frac < 0.9]
    after = factor_wide.shape[1]
    dropped = before - after
    if dropped > 0:
        print(f"      Dropped {dropped}/{before} NaN-heavy symbols", flush=True)

    # Minimum symbol and date count checks
    if factor_wide.shape[0] < min_dates_shape:
        return (
            "FAIL",
            0,
            0.0,
            f"Only {factor_wide.shape[0]} dates (<{min_dates_shape})",
        )
    if factor_wide.shape[1] < 50:
        return ("FAIL", 0, 0.0, f"Only {factor_wide.shape[1]} symbols (<50)")

    # Limit to most recent 365 days
    non_na = factor_wide.notna().any(axis=1)
    valid_dates = factor_wide.index[non_na]
    if len(valid_dates) > 0:
        last_valid = valid_dates[-1]
        if (last_valid - valid_dates[0]).days > 365:
            cutoff = last_valid - pd.Timedelta(days=365)
            factor_wide = factor_wide.loc[factor_wide.index >= cutoff]

    # Limit symbols
    if factor_wide.shape[1] > 300:
        rng = np.random.default_rng(42)
        keep = rng.choice(factor_wide.columns, size=300, replace=False)
        factor_wide = factor_wide[keep]

    # Load market data for the factor's date range
    dr = pd.date_range(factor_wide.index[0], factor_wide.index[-1], freq="B")
    date_strs = [d.strftime("%Y-%m-%d") for d in dr]
    close_wide = load_close_from_market(date_strs)

    if close_wide is not None and not close_wide.empty:
        common_syms = factor_wide.columns.intersection(close_wide.columns)
        if len(common_syms) == 0:
            close_wide = None
        else:
            close_wide = close_wide[common_syms]
            # Align dates
            common_dates = factor_wide.index.intersection(close_wide.index)
            if len(common_dates) == 0:
                close_wide = None
            else:
                factor_wide = factor_wide.loc[common_dates, common_syms]
                close_wide = close_wide.loc[common_dates, common_syms]
                if close_wide.shape[1] < 50:
                    return (
                        "FAIL",
                        0,
                        0.0,
                        f"Only {close_wide.shape[1]} close symbols (<50) after alignment",
                    )
    else:
        close_wide = None

    # Build FactorReport
    price_data_arg = close_wide if close_wide is not None else pd.DataFrame()
    from analysis_v2.evaluation.unified_types import UnifiedConfig

    report = FactorReport(
        factor_data=factor_wide,
        price_data=price_data_arg,
        factor_name=factor,
        config=UnifiedConfig(
            do_backtest=False,
            enabled_gates=["quality_gate"],
        ),
    )

    try:
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(timeout)
        try:
            result = report.run(run_backtest=False, skip_validation=True)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    except TimeoutError:
        elapsed = time.time() - t0
        return ("FAIL", 0, elapsed, f"Timeout after {timeout}s")
    except Exception as e:
        elapsed = time.time() - t0
        return ("FAIL", 0, elapsed, f"Eval error: {str(e)[:200]}")

    # Generate HTML
    output_path = HTML_DIR / f"{factor}.html"
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report.to_html(str(output_path))
        size_kb = output_path.stat().st_size // 1024
    except Exception as e:
        elapsed = time.time() - t0
        return ("FAIL", 0, elapsed, f"HTML write error: {str(e)[:100]}")

    elapsed = time.time() - t0
    return ("OK", size_kb, elapsed, "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--total-workers", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument(
        "--min-dates",
        type=int,
        default=0,
        help="Minimum dates required (default 30, or 0 to include has_some)",
    )
    parser.add_argument(
        "--min-dates-shape",
        type=int,
        default=10,
        help="Minimum factor panel dates in run_one_factor() (default 30, lower to capture sparse factors)",
    )
    parser.add_argument(
        "--include",
        choices=["all", "has_enough", "has_some", "not_found"],
        default="all",
        help="Which factors to retry (default: has_enough only)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Categorize only, do not run reports"
    )
    args = parser.parse_args()

    print(
        f"=== Track 1 v5: worker {args.worker_id}/{args.total_workers}, "
        f"timeout={args.timeout}s, min_dates={args.min_dates}, include={args.include} ===",
        flush=True,
    )

    # Load inputs
    scan = load_scan_results()
    fixable = load_fixable_ranges()
    fail_factors = load_all_fail_factors()
    print(f"Total FAIL entries: {len(fail_factors)}", flush=True)

    # Categorize each factor
    categorized = [categorize_factor(f, scan, fixable) for f in fail_factors]

    # Filter: only window_mismatch factors (these can be retried)
    retriable = [
        c for c in categorized if not c["skip"] and c["data_start"] and c["data_end"]
    ]
    print(f"Retriable (window mismatch, have data): {len(retriable)}", flush=True)

    # Apply include filter
    if args.include == "has_enough":
        retriable = [c for c in retriable if c["name"] in scan.get("has_enough", {})]
        # Also retry "unrecognized_fixed" factors (known fixed bug: cannot reindex)
        unrecognized_fixed = [
            c for c in categorized if c["category"] == "unrecognized_fixed"
        ]
        retriable.extend(unrecognized_fixed)
    elif args.include == "has_some":
        retriable = [c for c in retriable if c["name"] in scan.get("has_some", {})]
    # "all" includes both has_enough and has_some
    elif args.include == "not_found":
        retriable = [
            c
            for c in retriable
            if c["category"]
            in ("not_found_in_cache", "no_data_in_cache", "now_available")
        ]

    # Apply min_dates filter
    if args.min_dates > 0:
        filtered = []
        for c in retriable:
            # Check scan results for n_dates
            matched = False
            for bucket in ("has_enough", "has_some"):
                d = scan.get(bucket, {}).get(c["name"])
                if d and d.get("n_dates", 0) >= args.min_dates:
                    filtered.append(c)
                    matched = True
                    break
            if not matched:
                # If not in scan results, include anyway
                filtered.append(c)
        retriable = filtered

    print(
        f"After filters (include={args.include}, min_dates={args.min_dates}): {len(retriable)}",
        flush=True,
    )

    # Print summary of skips
    skipped = [c for c in categorized if c["skip"]]
    skip_by_reason = {}
    for c in skipped:
        r = c["skip_reason"]
        skip_by_reason[r] = skip_by_reason.get(r, 0) + 1
    print(f"Skipped: {len(skipped)}", flush=True)
    for reason, cnt in sorted(skip_by_reason.items(), key=lambda x: -x[1]):
        print(f"  {cnt:>5}  {reason}", flush=True)

    # Warn about window_mismatch factors with sparse dates
    sparse = [
        c for c in categorized if c["category"] == "window_mismatch" and not c["skip"]
    ]
    sparse_below_30 = [
        c
        for c in sparse
        if c["name"] in scan.get("has_some", {})
        and scan["has_some"][c["name"]].get("n_dates", 0) < 30
    ]
    if sparse_below_30:
        print(
            f"Warning: {len(sparse_below_30)} window_mismatch factors have <30 dates in scan; "
            f"they will fail the date threshold check in run_one_factor()",
            flush=True,
        )
        print("  Use --min-dates N to filter or accept the FAIL results", flush=True)

    if args.dry_run:
        print("\n[Dry-run mode] No factors will be processed.", flush=True)
        return

    # Partition for this worker
    my_factors = [
        c for i, c in enumerate(retriable) if i % args.total_workers == args.worker_id
    ]
    print(f"My share: {len(my_factors)} factors", flush=True)

    if not my_factors:
        print("No factors to process.", flush=True)
        return

    # Run
    cache = FactorCache()
    ok, fail, timeout_count = 0, 0, 0
    _min_dates_shape = args.min_dates_shape

    for i, info in enumerate(my_factors, 1):
        factor = info["name"]
        data_start = info["data_start"]
        data_end = info["data_end"]
        try:
            status, size_kb, elapsed, error = run_one_factor(
                cache,
                factor,
                data_start,
                data_end,
                min_dates_shape=_min_dates_shape,
                idx=i,
                total=len(my_factors),
                timeout=args.timeout,
            )
        except Exception as e:
            status, size_kb, elapsed, error = (
                "FAIL",
                0,
                0.0,
                f"Exception: {str(e)[:200]}",
            )
            traceback.print_exc()

        if status == "OK":
            ok += 1
        else:
            fail += 1
            if "Timeout" in error:
                timeout_count += 1

        print(
            f"  W{args.worker_id} [{i}/{len(my_factors)}] {factor}: "
            f"{status}  {size_kb}KB  {elapsed:.0f}s  {error}",
            flush=True,
        )
        update_one_in_tsv(factor, status, size_kb, elapsed, error)

    print(f"\n=== Worker {args.worker_id} DONE ===")
    print(f"OK: {ok}, FAIL: {fail} (timeout: {timeout_count})")


if __name__ == "__main__":
    main()
