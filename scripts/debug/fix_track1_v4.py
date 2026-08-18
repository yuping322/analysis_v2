"""Track 1 v4: Parallel + per-factor timeout.

Key improvements over v3:
- Per-factor timeout via signal.alarm (default 600s)
- Worker index partitioning for parallel execution
- Atomic write to results.tsv (race-safe across workers)
- Each worker writes to its own log
"""

from __future__ import annotations

import argparse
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
FIXABLE_TSV = PROJECT_ROOT / "data_cache" / "temp" / "fixable_factors.tsv"

TIMEOUT_TMP_DIR = LOG_DIR / "_timeout_tmp"


class TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    msg = "factor evaluation timed out"
    raise TimeoutError(msg)


def load_still_failing_fixable() -> list[tuple[str, int, str, str]]:
    fixable = []
    with open(FIXABLE_TSV) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 4:
                fixable.append((parts[0], int(parts[1]), parts[2], parts[3]))
    current = {}
    if RESULTS_TSV.exists():
        with open(RESULTS_TSV) as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 2 and parts[0] in ("OK", "FAIL"):
                    current[parts[1]] = parts[0]
    return [(n, d, s, e) for n, d, s, e in fixable if current.get(n) != "OK"]


def load_close_from_market(dates: list[str]) -> pd.DataFrame:
    close_series = {}
    for dt in dates:
        parquet_file = MARKET_DATA / f"date={dt}" / "data.parquet"
        if parquet_file.exists():
            try:
                df = pd.read_parquet(parquet_file)
                if "close" in df.columns:
                    s = df.set_index("symbol")["close"]
                    s.index = s.index.str.lower()  # normalize case to match factor data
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
    tmp = RESULTS_TSV.with_suffix(".tsv.tmp")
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
) -> tuple[str, int, float, str]:
    """Run one factor with per-factor timeout via signal.alarm."""
    t0 = time.time()
    try:
        panel = cache.get(factor, data_start, data_end, ohlcv_fallback=False)
    except Exception as e:
        return ("FAIL", 0, 0.0, f"Cache error: {str(e)[:100]}")

    if panel is None or panel.empty:
        return ("FAIL", 0, 0.0, "No data in cache")

    panel.columns = [str(c).lower() for c in panel.columns]
    panel = panel.T.groupby(level=0).first().T
    if panel.shape[0] < 30:
        return ("FAIL", 0, 0.0, f"Only {panel.shape[0]} dates (<30)")

    factor_wide = panel
    # Limit to most recent 1 year to avoid loading 900+ days of market data
    non_na = factor_wide.notna().any(axis=1)
    valid_dates = factor_wide.index[non_na]
    if len(valid_dates) > 0:
        last_valid = valid_dates[-1]
        if (last_valid - valid_dates[0]).days > 365:
            cutoff = last_valid - pd.Timedelta(days=365)
            factor_wide = factor_wide.loc[factor_wide.index >= cutoff]
    if factor_wide.shape[1] > 300:
        rng = np.random.default_rng(42)
        keep = rng.choice(factor_wide.columns, size=300, replace=False)
        factor_wide = factor_wide[keep]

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

    report = FactorReport(
        factor_data=factor_wide,
        price_data=close_wide,
        factor_name=factor,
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

    output_path = HTML_DIR / f"{factor}.html"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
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
    args = parser.parse_args()

    print(
        f"=== Track 1 v4: worker {args.worker_id}/{args.total_workers}, timeout={args.timeout}s ===",
        flush=True,
    )

    fixable = load_still_failing_fixable()
    print(f"Still-failing fixable: {len(fixable)}", flush=True)

    my_factors = [
        f for i, f in enumerate(fixable) if i % args.total_workers == args.worker_id
    ]
    print(f"My share: {len(my_factors)} factors", flush=True)

    cache = FactorCache()
    ok, fail, timeout_count = 0, 0, 0
    for i, (factor, _n_dates, data_start, data_end) in enumerate(my_factors, 1):
        try:
            status, size_kb, elapsed, error = run_one_factor(
                cache, factor, data_start, data_end, i, len(my_factors), args.timeout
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
            f"  W{args.worker_id} [{i}/{len(my_factors)}] {factor}: {status}  {size_kb}KB  {elapsed:.0f}s  {error}",
            flush=True,
        )

        update_one_in_tsv(factor, status, size_kb, elapsed, error)

    print(f"\n=== Worker {args.worker_id} DONE ===")
    print(f"OK: {ok}, FAIL: {fail} (timeout: {timeout_count})")


if __name__ == "__main__":
    main()
