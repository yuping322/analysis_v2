#!/usr/bin/env python3
"""
IC 评估 — 按日期逐日读取 Parquet，只加载需要的因子列。

方法:
    1. 构建因子→parquet文件映射
    2. 逐日扫描 parquet 文件，对每个日期读取所有需要的因子列
    3. 为每个因子累积 (date, symbol, value) 三元组
    4. Unstack 为 date×symbol 面板后计算 Rank IC

用法:
    python3 scripts/eval_dedup_ic.py [--group strict|moderate|mild|all]
                                     [--start 2025-07-01] [--end 2026-07-01]
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

DEDUP_DIR = Path("data_cache/temp/research/dedup_groups")
OUTPUT_DIR = Path("data_cache/temp/evaluation/dedup_ic")
FACTOR_CACHE_DIR = Path("data_cache/factors")
HORIZONS = [1, 5, 20]


def _build_factor_map(
    group_factors: list[str], years: list[int] = None
) -> dict[str, list[str]]:
    """Build {parquet_file: [factor_names]} by scanning a test date in each year.

    Returns dict mapping parquet file name to list of factors found.
    """
    if years is None:
        years = [2025, 2026]

    pmap: dict[str, set[str]] = defaultdict(set)

    for year in years:
        year_dir = FACTOR_CACHE_DIR / str(year)
        if not year_dir.exists():
            continue
        dates = sorted(d for d in year_dir.iterdir() if d.is_dir())
        if not dates:
            continue

        for pfile in dates[0].glob("*.parquet"):
            schema = pq.ParquetFile(pfile).schema_arrow
            col_names = set(s.name for s in schema)
            for factor in group_factors:
                if factor in col_names:
                    pmap[pfile.name].add(factor)

    return {k: sorted(v) for k, v in pmap.items()}


def load_daily_returns(start: str, end: str) -> pd.DataFrame:
    """Load daily returns from market data (close-to-close % change)."""
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    return cache.daily_returns(start, end)


def compute_forward_returns(
    daily_returns: pd.DataFrame,
    horizon: int,
) -> pd.DataFrame:
    """Compute horizon forward returns from daily returns panel."""
    if daily_returns.empty:
        return pd.DataFrame()
    cumprod = (1 + daily_returns).cumprod()
    fwd = cumprod.shift(-horizon) / cumprod - 1
    if horizon > 0 and len(fwd) > horizon:
        fwd = fwd.iloc[:-horizon]
    return fwd


def load_factors_dateby_date(
    factors: list[str],
    s_dt: pd.Timestamp,
    e_dt: pd.Timestamp,
) -> dict[str, dict[str, list]]:
    """Load factor data date by date, return {factor: {date: {symbol: value}}}.

    Uses direct parquet reading with column pruning.
    """
    # Build factor-to-parquet mapping
    pmap = _build_factor_map(factors)
    all_mapped = set()
    for v in pmap.values():
        for f in v:
            all_mapped.add(f)

    unmapped = [f for f in factors if f not in all_mapped]
    if unmapped:
        logger.info("  Unmapped factors: %d (%s...)", len(unmapped), unmapped[:5])

    logger.info("  Parquet categories: %d, factors: %d", len(pmap), len(all_mapped))

    # Per-factor data: {factor: {date_string: {symbol: value}}}
    factor_data: dict[str, dict[str, dict]] = defaultdict(dict)
    factor_map_rev: dict[str, str] = {}  # factor -> parquet file

    for pname, pfactors in pmap.items():
        for f in pfactors:
            factor_map_rev[f] = pname

    date_count = 0
    factor_dates: dict[str, int] = defaultdict(int)  # factor -> date count

    # Iterate year/date directories
    for year_dir in sorted(FACTOR_CACHE_DIR.iterdir()):
        if not year_dir.is_dir() or not year_dir.name.isdigit():
            continue
        year = int(year_dir.name)

        for date_dir in sorted(year_dir.iterdir()):
            if not date_dir.is_dir():
                continue
            try:
                dt = pd.Timestamp(date_dir.name)
            except Exception:
                continue
            if dt < s_dt or dt > e_dt:
                continue
            if dt.weekday() >= 5:
                continue

            date_str = dt.strftime("%Y-%m-%d")
            date_count += 1

            # Only check parquet files that contain our factors
            candidates: dict[str, list[str]] = {}
            remaining = [
                f
                for f in factors
                if f not in factor_data.get("", {}) or date_str not in factor_data[f]
            ]

            # Actually, let's check all files that might have our factors
            for pfile_path in date_dir.glob("*.parquet"):
                pname = pfile_path.name
                if pname in pmap:
                    candidates[pfile_path] = pmap[pname]

            if not candidates:
                continue

            for pfile_path, pf_factors in candidates.items():
                # Read only needed columns
                cols = ["symbol"] + [f for f in pf_factors if f != "symbol"]
                try:
                    table = pq.read_table(str(pfile_path), columns=cols)
                except Exception:
                    continue

                if table.num_rows == 0:
                    continue

                pdf = table.to_pandas()
                pdf["symbol"] = pdf["symbol"].str.lower()

                for factor in pf_factors:
                    if factor not in pdf.columns:
                        continue
                    vals = pdf[["symbol", factor]].dropna()
                    if vals.empty:
                        continue
                    factor_data[factor][date_str] = dict(
                        zip(vals["symbol"].values, vals[factor].values, strict=False)
                    )
                    factor_dates[factor] += 1

        if date_count % 50 == 0:
            logger.info("  Processed %d dates...", date_count)

    logger.info(
        "  Done: %d dates scanned, %d factors with data",
        date_count,
        len([f for f, cnt in factor_dates.items() if cnt > 0]),
    )

    return dict(factor_data)


def evaluate_factors(
    factor_data: dict[str, dict[str, dict]],
    fwd_returns: dict[int, pd.DataFrame],
    min_stocks: int = 30,
    min_dates: int = 20,
) -> dict[str, dict[str, dict]]:
    """Build panels and compute IC for each factor."""
    from analysis_v2.evaluation.unified.evaluator import FactorEval

    from analysis_v2.core.ic_core import cross_sectional_ic

    results: dict[str, dict[str, dict]] = {}
    fwd_dates = {}
    for h, fwd in fwd_returns.items():
        fwd_dates[h] = set(str(d.date()) for d in fwd.index)

    for fname, data in factor_data.items():
        if len(data) < min_dates:
            continue

        # Build date x symbol panel
        records = []
        for date_str, sym_vals in data.items():
            for symbol, val in sym_vals.items():
                records.append((date_str, symbol, val))

        if len(records) < min_stocks * min_dates:
            continue

        pdf = pd.DataFrame(records, columns=["date", "symbol", fname])
        panel = pdf.pivot_table(
            index="date", columns="symbol", values=fname, aggfunc="first"
        )
        panel.index = pd.to_datetime(panel.index)
        panel = panel.sort_index()
        # Drop all-NaN columns
        panel = panel.dropna(axis=1, how="all")

        if panel.shape[1] < min_stocks or panel.shape[0] < min_dates:
            continue

        # Evaluate at each horizon
        factor_h_results: dict[str, dict] = {}
        for h, fwd in fwd_returns.items():
            # Align dates
            common_dates = panel.index.intersection(fwd.index)
            if len(common_dates) < min_dates:
                continue

            fp = panel.loc[common_dates]
            fr = fwd.loc[common_dates]

            try:
                ic_series = cross_sectional_ic(
                    fp, fr, method="rank", min_stocks=min_stocks
                )
                summary = FactorEval.ic_summary(ic_series)
                if summary["n_days"] >= min_dates:
                    factor_h_results[str(h)] = summary
            except Exception:
                continue

        if factor_h_results:
            results[fname] = factor_h_results

    return results


def read_factor_list(filepath: Path) -> list[str]:
    with open(filepath) as f:
        return [line.strip() for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--group",
        choices=["0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "all"],
        default="all",
    )
    parser.add_argument("--start", default="2025-07-01")
    parser.add_argument("--end", default="2026-07-01")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    s_dt, e_dt = pd.Timestamp(args.start), pd.Timestamp(args.end)

    # Auto-detect all dedup group files in the directory
    groups: dict[str, Path] = {}
    for f in sorted(DEDUP_DIR.iterdir()):
        if f.is_dir() or not f.name.endswith(".txt"):
            continue
        if f.name == "strict_t0.3.txt":
            groups["0.3"] = f
        elif f.name == "moderate_t0.5.txt":
            groups["0.5"] = f
        elif f.name == "mild_t0.7.txt":
            groups["0.7"] = f
        elif f.name.startswith("t") and f.name.endswith(".txt"):
            thr = f.name[1:-4]
            if thr.startswith("0"):
                groups[thr] = f
    groups = dict(sorted(groups.items(), key=lambda x: float(x[0])))
    print(f"Detected {len(groups)} dedup groups: {list(groups.keys())}")

    if args.group == "all":
        targets = list(groups.items())
    else:
        targets = [(args.group, groups[args.group])]

    # Load daily returns once
    logger.info("Loading daily returns %s -> %s ...", args.start, args.end)
    returns = load_daily_returns(args.start, args.end)
    logger.info("Daily returns: %s", str(returns.shape))

    fwd_returns: dict[int, pd.DataFrame] = {}
    for h in HORIZONS:
        if h == 1:
            fwd_returns[h] = returns.shift(-1).iloc[:-1]
        else:
            fwd_returns[h] = compute_forward_returns(returns, h)
        logger.info("  Fwd ret h=%d: %s", h, str(fwd_returns[h].shape))

    for group_name, factor_file in targets:
        logger.info("=" * 70)
        logger.info("Group: %s", group_name)

        if not factor_file.exists():
            logger.error("  Not found: %s", factor_file)
            continue

        factors = read_factor_list(factor_file)
        logger.info("  %d factors in group", len(factors))

        t0 = time.time()

        # Load factor data date by date
        factor_data = load_factors_dateby_date(factors, s_dt, e_dt)

        logger.info(
            "  Loaded %d/%d factors with data in %.1fs",
            len(factor_data),
            len(factors),
            time.time() - t0,
        )

        # Evaluate IC
        t1 = time.time()
        results = evaluate_factors(factor_data, fwd_returns)
        logger.info(
            "  Evaluated %d factors in %.1fs",
            len(results),
            time.time() - t1,
        )

        elapsed = time.time() - t0
        logger.info(
            "  Total: %d factors in %.1fs (%.1fs/factor)",
            len(results),
            elapsed,
            elapsed / max(len(results), 1),
        )

        _save_results(results, group_name)

        # Cleanup for next group
        del factor_data
        gc.collect()


def _save_results(all_results: dict, group_name: str):
    rows = []
    for factor, horizons in all_results.items():
        row = {"factor": factor}
        for h_str, stats in horizons.items():
            for k, v in stats.items():
                row[f"h{h_str}_{k}"] = v
        rows.append(row)

    if not rows:
        return

    df = pd.DataFrame(rows)

    sort_col = None
    for col in ["h5_mean_ic", "h1_mean_ic"]:
        if col in df.columns:
            sort_col = col
            break
    if sort_col:
        df = df.sort_values(sort_col, ascending=False, key=abs)

    group_dir = OUTPUT_DIR / group_name
    group_dir.mkdir(parents=True, exist_ok=True)

    csv_path = group_dir / "ic_results.csv"
    df.to_csv(csv_path, index=False)
    logger.info("  Saved: %s (%d factors)", csv_path, len(df))

    json_path = group_dir / "ic_results.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    top_n = min(10, len(df))
    print(f"\n  --- Top {top_n} factors ({group_name}) ---")
    for idx in range(top_n):
        row = df.iloc[idx]
        parts = []
        for h in HORIZONS:
            mean_key = f"h{h}_mean_ic"
            ir_key = f"h{h}_ir"
            if mean_key in row:
                parts.append(
                    f"h{h}:ic={row[mean_key]:+.4f}/ir={row.get(ir_key, 'N/A')}"
                )
        if parts:
            print(f"    {row['factor']:40s} {' | '.join(parts)}")
    print()


if __name__ == "__main__":
    main()
