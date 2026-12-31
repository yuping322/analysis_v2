"""Compatibility for the former file-based commercial comparison API.

Use the maintained panel engine. Old vendor-only columns without a canonical
equivalent are reported as unmatched, never substituted by a similar measure.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date as day_type
from pathlib import Path
from time import monotonic

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.core.config import CACHE_DIR, MARKET_DATA_DIR
from analysis_v2.core.store.manager import StoreManager
from analysis_v2.factors.batch_compute import compute_batch_factors as compute_panel

# Shared names from the old commercial comparison and current panel schemas.
_COLUMNS = """
ma_5 ma_10 ma_20 ma_60 ma_120 ema_5 ema_12 ema_26 rsi_6 rsi_14
macd_dif macd_dea macd_hist kdj_k kdj_d kdj_j boll_up boll boll_down
boll_width atr_14 atr_6 atr_norm_14 vroc_6 vroc_12 vstd_10 vstd_20
vema_6 vema_12 vosc cci_10 cci_15 cci_20 cci_88 roc_6 roc_12
volatility_20 volatility_60 volume_zscore_20 percentile_20 cmf_20
bias_5 bias_10 bias_20 bias_60 breakout_strength_20 distance_to_high_20
distance_to_low_20 sortino_ratio_20 max_drawdown_20 vwap
""".split()


def get_parquet_files(lookback_start: str, date: str) -> list[str]:
    """List stock daily partitions within the closed historical interval."""
    start, end = day_type.fromisoformat(lookback_start), day_type.fromisoformat(date)
    if start > end:
        msg = "lookback_start exceeds date"
        raise ValueError(msg)
    root = Path(
        os.getenv(
            "ANALYSIS_STOCK_DAILY_DIR", str(MARKET_DATA_DIR / "daily" / "stock_daily")
        )
    )
    if not root.is_dir():
        raise FileNotFoundError(root)
    return sorted(
        str(p)
        for p in root.glob("date=????-??-??/*.parquet")
        if start <= day_type.fromisoformat(p.parent.name[5:]) <= end
    )


def get_all_symbols(all_files: list[str], date: str) -> list[str]:
    if not all_files:
        return []
    with duckdb.connect(config={"threads": 1}) as con:
        rows = con.execute(
            "SELECT DISTINCT symbol::VARCHAR AS code FROM read_parquet(?) "
            "WHERE date = ?::DATE AND symbol IS NOT NULL ORDER BY code",
            [all_files, date],
        ).fetchall()
    return [row[0] for row in rows]


def compute_batch_factors(
    all_files: list[str],
    date: str,
    symbols_per_batch: int = 400,
    n_workers: int = 6,
) -> dict:
    """Return historical panels up to the requested session for symbols present that day."""
    if min(symbols_per_batch, n_workers) < 1:
        msg = "batch size and worker count must be positive"
        raise ValueError(msg)
    start = monotonic()
    symbols = get_all_symbols(all_files, date)

    def batch(codes: list[str]) -> pd.DataFrame:
        with duckdb.connect(config={"threads": 1}) as con:
            frame = con.execute(
                "SELECT * FROM read_parquet(?) WHERE date <= ?::DATE "
                "AND symbol::VARCHAR IN (SELECT unnest(?)) ORDER BY symbol, date",
                [all_files, date, codes],
            ).fetchdf()
        # Preserve the legacy HFQ → QFQ → unadjusted preference.
        if "adjust" in frame:
            rank = frame["adjust"].str.lower().map({"hfq": 0, "qfq": 1, "none": 2})
            frame = frame.assign(_rank=rank).sort_values(["symbol", "date", "_rank"])
        frame = frame.drop_duplicates(["symbol", "date"]).reset_index(drop=True)
        panel, errors = compute_panel(frame, _COLUMNS)
        if errors:
            raise ValueError("; ".join(errors))
        return panel

    groups = [
        symbols[i : i + symbols_per_batch]
        for i in range(0, len(symbols), symbols_per_batch)
    ]
    if groups:
        with ThreadPoolExecutor(max_workers=min(n_workers, len(groups))) as pool:
            factors = pd.concat(pool.map(batch, groups), ignore_index=True)
    else:
        factors = pd.DataFrame(columns=["date", "symbol"])
    return {
        "factors": factors,
        "symbols": len(symbols),
        "elapsed_s": monotonic() - start,
    }


def _compare(panel: pd.DataFrame, csv: Path, day: str) -> dict:
    vendor = pd.read_csv(csv, dtype=str)
    code = next((c for c in ("symbol", "code", "stock") if c in vendor), None)
    if not code:
        msg = "Expected a symbol, code or stock column"
        raise ValueError(msg)
    vendor = vendor.set_index(code)
    sample = panel.loc[
        pd.to_datetime(panel["date"]).dt.date == day_type.fromisoformat(day)
    ].set_index("symbol")
    sample.index = sample.index.astype(str)
    if not sample.index.is_unique or not vendor.index.is_unique:
        msg = "Duplicate symbols in daily comparison"
        raise ValueError(msg)
    counts = dict.fromkeys(
        ("total", "match", "diff", "our_only", "comm_only", "no_data"), 0
    )
    for name in vendor.columns:
        key = name.removeprefix("comm_")
        remote = pd.to_numeric(vendor[name], errors="coerce")
        local = sample.get(key, pd.Series(index=sample.index, dtype=float))
        a, b = local.align(remote)
        paired = a.notna() & b.notna()
        matches = ((a.abs() < 0.001) & (b.abs() < 0.001)) | (
            (a - b).abs() <= 0.01 * np.maximum(a.abs(), b.abs())
        )
        counts["total"] += len(a)
        counts["match"] += int((paired & matches).sum())
        counts["diff"] += int((paired & ~matches).sum())
        counts["our_only"] += int((a.notna() & b.isna()).sum())
        counts["comm_only"] += int((a.isna() & b.notna()).sum())
        counts["no_data"] += int((a.isna() & b.isna()).sum())
    return {
        **counts,
        **{
            f"{k}_rate": 100 * counts[k] / max(counts["total"], 1)
            for k in ("match", "diff")
        },
    }


def run_compute_and_compare(
    date: str = "2026-04-29",
    lookback_start: str = "2025-06-01",
    symbols_per_batch: int = 400,
    n_workers: int = 6,
    comm_dir: str | None = None,
    save: bool = False,
    compare: bool = True,
    output_dir: str | None = None,
) -> dict:
    files = get_parquet_files(lookback_start, date)
    result = compute_batch_factors(files, date, symbols_per_batch, n_workers)
    factors = result.pop("factors")
    result.update(date=date, result_rows=len(factors), result_cols=len(factors.columns))
    if compare:
        folder = Path(comm_dir) if comm_dir else CACHE_DIR / "commercial" / "factors"
        result.update(_compare(factors, folder / f"{date}.csv", date))
    if save:
        root = (
            Path(output_dir)
            if output_dir
            else CACHE_DIR / "temp" / "commercial_compare" / date[:4]
        )
        target = root / "factors" / date[:4]
        StoreManager.export_panel(
            target / f"factors_{date}.parquet", factors, table="commercial_factors"
        )
    return {"factors": factors if save else None, "metrics": result}
