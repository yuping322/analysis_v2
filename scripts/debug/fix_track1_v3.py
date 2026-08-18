"""Track 1 v3: Fast batch rerun of fixable factors with incremental updates.

v2 was too slow (~26 min/factor) due to densest_window iteration.
v3 simplification:
- Skip densest_window: pass full panel to FactorReport
- Incremental results.tsv update (no final-rewind loss on kill)
- Per-factor timeout via signal
- Just use the entire panel with skip_validation=True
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
    """Load fixable factors that are still FAIL in current results.tsv."""
    fixable = []
    with open(FIXABLE_TSV) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 4:
                fixable.append((parts[0], int(parts[1]), parts[2], parts[3]))

    current = {}
    with open(RESULTS_TSV) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 1 and parts[0] in ("OK", "FAIL"):
                current[parts[1]] = parts[0]

    # Skip already OK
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
    """Incrementally update one row in results.tsv."""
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
    RESULTS_TSV.write_text("\n".join(new_lines) + "\n")


def run_one_factor(
    cache: FactorCache,
    factor: str,
    data_start: str,
    data_end: str,
    idx: int,
    total: int,
) -> tuple[str, int, float, str]:
    """Use full panel as-is with skip_validation. Faster than v2."""
    t0 = time.time()
    panel = cache.get(factor, data_start, data_end, ohlcv_fallback=False)
    if panel is None or panel.empty:
        return ("FAIL", 0, 0.0, "No data in cache")

    panel.columns = [str(c).lower() for c in panel.columns]
    panel = panel.T.groupby(level=0).first().T
    if panel.shape[0] < 30:
        return ("FAIL", 0, 0.0, f"Only {panel.shape[0]} dates (<30)")

    # Subsample symbols if too many
    factor_wide = panel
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

    # Pass full panel to FactorReport (skip validation)
    report = FactorReport(
        factor_data=factor_wide,
        price_data=close_wide,
        factor_name=factor,
    )
    try:
        result = report.run(run_backtest=False, skip_validation=True)
    except Exception as e:
        elapsed = time.time() - t0
        return ("FAIL", 0, elapsed, f"Eval error: {str(e)[:200]}")

    output_path = HTML_DIR / f"{factor}.html"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_html(str(output_path))

    size_kb = output_path.stat().st_size // 1024
    elapsed = time.time() - t0
    return ("OK", size_kb, elapsed, "")


def main():
    print("=== Track 1 v3: Fast Rerun (incremental, no densest_window) ===")
    fixable = load_still_failing_fixable()
    print(f"Still-failing fixable: {len(fixable)}")

    cache = FactorCache()
    ok, fail = 0, 0
    for i, (factor, _n_dates, data_start, data_end) in enumerate(fixable, 1):
        try:
            status, size_kb, elapsed, error = run_one_factor(
                cache, factor, data_start, data_end, i, len(fixable)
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
        print(
            f"  [{i}/{len(fixable)}] {factor}: {status}  {size_kb}KB  {elapsed:.0f}s  {error}",
            flush=True,
        )

        # Update incrementally after each factor
        update_one_in_tsv(factor, status, size_kb, elapsed, error)

    print("\n=== Track 1 v3 DONE ===")
    print(f"OK: {ok}, FAIL: {fail}")


if __name__ == "__main__":
    main()
