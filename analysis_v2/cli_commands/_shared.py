"""Shared CLI utilities: table formatting, JSON/human output, result rendering.

Moved from core/cli_utils.py — these functions depend on L1/L2 modules
(factors, data) so they belong in the CLI layer (L3), not in core (L0).
"""

from __future__ import annotations

import json
import unicodedata
from typing import Any


import pandas as pd

from analysis_v2.core.config import DEFAULT_COUNT, FACTOR_CACHE_DIR
from analysis_v2.data._error import API_EXCEPTIONS

from analysis_v2.core.console import out


def alias_warning(alias: str, replacement: str) -> None:
    """Emit a consistent deprecation notice for a compatibility alias."""
    import logging

    logging.getLogger(__name__).warning(
        "命令 '%s' 已兼容保留，请改用 '%s'。", alias, replacement
    )

def _ensure_str(v: Any) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, tuple):
        return ", ".join(str(x) for x in v)
    return str(v)


def _display_width(s: Any) -> int:
    text = _ensure_str(s)
    width = 0
    for ch in text:
        try:
            if unicodedata.east_asian_width(ch) in ("F", "W", "A"):
                width += 2
            else:
                width += 1
        except (TypeError, ValueError):
            width += 1
    return width


def _print_table(df: pd.DataFrame) -> None:
    cols = [_ensure_str(c) for c in df.columns]
    col_widths = [_display_width(c) for c in cols]
    rows = [[_ensure_str(v) for v in row] for row in df.values]
    for row in rows:
        for i, cell in enumerate(row):
            w = _display_width(cell)
            col_widths[i] = max(col_widths[i], w)

    def _pad(s: str, width: int) -> str:
        text = _ensure_str(s)
        dw = _display_width(text)
        return text + " " * max(0, width - dw)

    header = "  ".join(_pad(cols[i], col_widths[i]) for i in range(len(cols)))
    out(header)
    out("  ".join("-" * col_widths[i] for i in range(len(cols))))
    for row in rows:
        out("  ".join(_pad(row[i], col_widths[i]) for i in range(len(cols))))


def _to_json(result: Any) -> str:
    from analysis_v2.factors import FactorResult

    if isinstance(result, pd.DataFrame):
        return result.reset_index().to_json(
            orient="records", indent=2, date_format="iso"
        )
    if isinstance(result, FactorResult):
        out = {}
        df_wide = result.to_wide()
        if not df_wide.empty:
            out["wide"] = df_wide.reset_index().to_dict(orient="records")
        df_long = result.to_long()
        if not df_long.empty:
            out["long"] = df_long.to_dict(orient="records")
        summary = result.summary()
        if summary is not None and not summary.empty:
            out["summary"] = summary.to_dict(orient="records")
        return json.dumps(out, indent=2, ensure_ascii=False)
    if isinstance(result, pd.Series):
        return (
            result.to_frame()
            .reset_index()
            .to_json(orient="records", indent=2, date_format="iso")
        )
    return json.dumps(result, indent=2, ensure_ascii=False, default=str)


def _to_human(result: Any, title: str = "Result") -> None:
    from analysis_v2.factors import FactorResult

    out(f"\n{'=' * 60}")
    out(f" {title}")
    out(f"{'=' * 60}")
    if isinstance(result, pd.DataFrame):
        if result.empty:
            out("No data")
            return
        out(f"Shape: {result.shape}  |  Columns: {len(result.columns)}")
        _print_table(result.head(20))
    elif isinstance(result, FactorResult):
        df_wide = result.to_wide()
        if not df_wide.empty:
            out(f"\n[Wide] Shape: {df_wide.shape}")
            _print_table(df_wide.tail(10))
        df_long = result.to_long()
        if not df_long.empty:
            out(f"\n[Long] Shape: {df_long.shape}")
            _print_table(df_long.head(20))
        summary = result.summary()
        if summary is not None and not summary.empty:
            out("\n[Summary]")
            _print_table(summary)
    elif isinstance(result, pd.Series):
        _print_table(result.tail(20).to_frame())
    else:
        out(result)
    out(f"{'=' * 60}\n")


def list_available_factors(category: str | None = None) -> pd.DataFrame:
    from analysis_v2.factors import FactorAPI

    api = FactorAPI()
    df = api.get_all_factors()
    if category and not df.empty:
        df = df[df["category"] == category]
    df = df.sort_values(["category", "factor"]).reset_index(drop=True)
    return df


def list_categories() -> list[str]:
    from analysis_v2.factors import FactorRegistry

    return FactorRegistry.list_categories()


def read_cached_factors(
    date: str,
    symbols: list[str] | None = None,
    factors: list[str] | None = None,
) -> pd.DataFrame:
    from analysis_v2.core.cache import FactorStore

    store = FactorStore(FACTOR_CACHE_DIR)
    if not store.exists(date):
        import logging

        logging.getLogger("cli").warning("No cached factors for date=%s", date)
        return pd.DataFrame()
    return store.read(date, "factors", symbols=symbols, factors=factors)


def get_cache_status(date: str | None = None) -> pd.DataFrame:
    from analysis_v2.core.cache import FactorStore

    store = FactorStore(FACTOR_CACHE_DIR)
    dates = store.list_dates()
    if not dates:
        return pd.DataFrame()
    if date:
        dates = [d for d in dates if d == date]
    records = []
    for d in dates:
        meta = store.read_meta(d)
        parquet_path = store._date_dir(d) / "factors.parquet"
        size_kb = parquet_path.stat().st_size / 1024 if parquet_path.exists() else 0
        records.append(
            {
                "date": d,
                "symbols": meta.get("symbol_count", 0) if meta else 0,
                "factors": meta.get("factor_count", 0) if meta else 0,
                "size_kb": round(size_kb, 1),
            }
        )
    return pd.DataFrame(records)


def read_cached_range(
    start: str,
    end: str,
    symbols: list[str] | None = None,
) -> pd.DataFrame:
    from analysis_v2.core.cache import FactorStore

    store = FactorStore(FACTOR_CACHE_DIR)
    dates = store.list_dates()
    if not dates:
        return pd.DataFrame()
    available = [d for d in dates if start <= d <= end]
    if not available:
        return pd.DataFrame()
    return store.read_range(start, end, "factors", symbols=symbols)


def read_single_factor(
    factor_name: str,
    symbol: str,
    end_date: str | None = None,
    count: int = DEFAULT_COUNT,
) -> pd.DataFrame:
    import logging

    from analysis_v2.data import _ensure_initialized
    from analysis_v2.factors import FactorRegistry

    _ensure_initialized()
    factor = None
    try:
        factor = FactorRegistry.get(factor_name)
    except ValueError:
        pass
    if factor is None:
        logging.getLogger("cli").error("Factor '%s' not found", factor_name)
        similar = [
            f for f in FactorRegistry.list_factors() if factor_name.lower() in f.lower()
        ]
        if similar:
            logging.getLogger("cli").info("Similar factors: %s", similar)
        return pd.DataFrame()
    try:
        result = factor.compute(symbol=symbol, end_date=end_date, count=count)
    except API_EXCEPTIONS as e:
        logging.getLogger("cli").exception("Compute failed: %s", e)
        return pd.DataFrame()
    if isinstance(result, pd.Series):
        result = result.to_frame(factor.name)
    return result


def read_factors_by_api(
    securities: list[str],
    factors: list[str],
    start_date: str | None = None,
    end_date: str | None = None,
    count: int | None = None,
    winsorize: bool = False,
    standardize: bool = False,
) -> Any:
    from analysis_v2.data import _ensure_initialized
    from analysis_v2.factors import FactorAPI

    _ensure_initialized()
    api = FactorAPI()
    return api.get_factors(
        securities=securities,
        factors=factors,
        start_date=start_date,
        end_date=end_date,
        count=count,
        winsorize=winsorize,
        standardize=standardize,
    )
