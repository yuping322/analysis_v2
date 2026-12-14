"""Historical data consistency checks and time-series correlation."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from .comparator import (
    ALL_CONFIGS,
    _ensure_date_col_frame,
    _normalize_date_series,
    align_dataframes,
    compare_sources,
)
from .sources import fetch_from_sources

ANCHOR_DATES = ["2018-01-02", "2020-01-02", "2022-01-04", "2024-01-02"]


def _resolve_config_key(method: str) -> str:
    """Allow both ALL_CONFIGS short keys ('stock_daily') and legacy 'get_*' names."""
    if method in ALL_CONFIGS:
        return method
    if method.startswith("get_"):
        short = method[len("get_") :]
        if short in ALL_CONFIGS:
            return short
    return method


def check_historical_consistency(
    symbols: list[str],
    sources: list[str],
    method: str = "stock_daily",
    anchor_dates: list[str] | None = None,
) -> dict[str, Any]:
    resolved_key = _resolve_config_key(method)
    config_ctor = ALL_CONFIGS.get(resolved_key)
    if config_ctor is None:
        return {"error": f"Unknown method '{method}'", "results": {}}
    config = config_ctor()
    dates = anchor_dates or ANCHOR_DATES
    lookback = 5

    results: dict[str, list[dict]] = {}
    for sym in symbols:
        sym_results = []
        for ad in dates:
            ad_dt = datetime.strptime(ad, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            start = (ad_dt - timedelta(days=lookback)).strftime("%Y-%m-%d")
            end = ad_dt.strftime("%Y-%m-%d")

            fr = fetch_from_sources(
                sources, config.method, sym, start_date=start, end_date=end
            )
            summary = compare_sources(fr, config, symbol=sym)

            has_data = False
            for res in fr.values():
                if res.data is not None and not res.data.empty:
                    df, date_col = _ensure_date_col_frame(res.data.copy())
                    if date_col and ad in _normalize_date_series(df[date_col]).values:
                        has_data = True
                        break

            sym_results.append(
                {
                    "anchor_date": ad,
                    "summary": summary,
                    "has_data": has_data,
                }
            )
        results[sym] = sym_results
    return {"results": results, "anchor_dates": dates, "method": resolved_key}


def check_timeseries_correlation(
    symbol: str,
    sources: list[str],
    method: str = "get_stock_daily",
    end_date: str | None = None,
    count: int = 60,
) -> dict[str, Any]:
    end_dt = (
        datetime.strptime(end_date[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
        if end_date
        else datetime.now(timezone.utc)
    )
    eff_end = end_dt.strftime("%Y-%m-%d")
    eff_start = (end_dt - timedelta(days=max(count * 3, 90))).strftime("%Y-%m-%d")

    fr = fetch_from_sources(
        sources,
        method,
        symbol,
        start_date=eff_start,
        end_date=eff_end,
        count=count,
    )
    aligned = align_dataframes(fr)
    source_names = list(aligned.keys())

    correlations: dict[str, dict[str, Any]] = {}
    for sa, sb in [
        (source_names[i], source_names[j])
        for i in range(len(source_names))
        for j in range(i + 1, len(source_names))
    ]:
        df_a, date_col_a = _ensure_date_col_frame(aligned[sa])
        df_b, date_col_b = _ensure_date_col_frame(aligned[sb])
        if date_col_a is None or date_col_b is None:
            continue

        left = df_a.assign(_merge_date=_normalize_date_series(df_a[date_col_a]))
        right = df_b.assign(_merge_date=_normalize_date_series(df_b[date_col_b]))
        merged = left.merge(
            right,
            on="_merge_date",
            suffixes=(f"_{sa}", f"_{sb}"),
            how="inner",
        )
        close_a = f"close_{sa}"
        close_b = f"close_{sb}"
        if close_a in merged.columns and close_b in merged.columns:
            pair_df = pd.DataFrame(
                {
                    "a": pd.to_numeric(merged[close_a], errors="coerce"),
                    "b": pd.to_numeric(merged[close_b], errors="coerce"),
                }
            ).dropna()
            n_points = len(pair_df)
            corr = (
                float(pair_df["a"].corr(pair_df["b"]))
                if n_points >= 2
                else float("nan")
            )
            is_valid = math.isfinite(corr)
            correlations[f"{sa} vs {sb}"] = {
                "pearson_r": round(corr, 6) if is_valid else None,
                "n_overlap": n_points,
                "pass": bool(is_valid and corr >= 0.999),
            }

    return {
        "symbol": symbol,
        "method": method,
        "correlations": correlations,
    }
