"""Tests for data fetcher normalization edge cases.

Tests the normalization logic from DataNormalizer and _flatten_symbol_dict
using standalone helpers that mirror the actual implementation, avoiding
import side effects.
"""

import pandas as pd
import numpy as np
import pytest


def normalize_daily(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Mimics _flatten_symbol_dict for a single symbol (reset_index + add symbol)."""
    if df is None or df.empty:
        return pd.DataFrame()
    result = df.reset_index()
    if "date" not in result.columns and "index" in result.columns:
        result = result.rename(columns={"index": "date"})
    result["symbol"] = symbol
    return result


def normalize_valuation_batch(
    df_dict: dict[str, pd.DataFrame | None], symbols: list[str]
) -> pd.DataFrame:
    """Mimics _flatten_symbol_dict: flatten {symbol: DataFrame} into one table."""
    frames = []
    for sym in symbols:
        sym_df = df_dict.get(sym) if isinstance(df_dict, dict) else df_dict
        if sym_df is None or sym_df.empty:
            continue
        flat = sym_df.reset_index()
        if "date" not in flat.columns:
            flat = flat.rename(columns={flat.columns[0]: "date"})
        flat["symbol"] = sym
        frames.append(flat)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def normalize_with_schema(
    table_name: str,
    df: pd.DataFrame,
    context: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Mimics DataNormalizer.normalize core logic (steps 1-6) without requiring schema import."""
    if df is None or df.empty:
        return pd.DataFrame()

    from analysis_v2.data_fetch.schemas import get_table_schema

    schema_def = get_table_schema(table_name)
    if schema_def is None:
        raise ValueError(f"Unknown table: {table_name}")

    context = context or {}
    result = df.copy()

    if isinstance(result.index, pd.DatetimeIndex):
        result = result.reset_index()
        if "date" in result.columns:
            result["date"] = result["date"].dt.date

    for pk_col in schema_def.primary_key:
        if pk_col not in result.columns and pk_col in context:
            result[pk_col] = context[pk_col]

    for col in schema_def.schema:
        if col not in result.columns:
            result[col] = pd.NA

    valid_cols = list(schema_def.schema.keys())
    result = result[[c for c in valid_cols if c in result.columns]]

    for col in result.columns:
        target = schema_def.schema[col]
        if target in ("date", "timestamp", "datetime"):
            try:
                result[col] = pd.to_datetime(result[col]).dt.date
            except Exception:
                pass
        elif target in ("float64", "float32"):
            result[col] = pd.to_numeric(result[col], errors="coerce").astype("float64")
        elif target in ("int64", "int32"):
            result[col] = pd.to_numeric(result[col], errors="coerce").astype("Int64")
        elif target == "bool":
            result[col] = result[col].astype(bool)
        elif target == "string":
            result[col] = result[col].where(result[col].notna(), pd.NA).astype("string")

    pk_cols = [c for c in schema_def.primary_key if c in result.columns]
    if pk_cols:
        result = result.drop_duplicates(subset=pk_cols, keep="last")

    return result.reset_index(drop=True)


def test_reset_index_with_range_index():
    """RangeIndex → reset_index creates 'index' column → renamed to 'date'."""
    df = pd.DataFrame(
        {"Close": [10.0, 11.0], "Volume": [100, 200]},
        index=pd.RangeIndex(0, 2),
    )
    result = normalize_daily(df, "000001.SZ")
    assert "date" in result.columns
    assert "symbol" in result.columns
    assert result["symbol"].iloc[0] == "000001.SZ"
    assert len(result) == 2


def test_reset_index_with_datetime_index_named_date():
    """DatetimeIndex named 'date' → reset_index produces 'date' column directly."""
    dates = pd.DatetimeIndex(["2026-01-01", "2026-01-02"], name="date")
    df = pd.DataFrame({"Close": [10.0, 11.0], "Volume": [100, 200]}, index=dates)
    result = normalize_daily(df, "000001.SZ")
    assert "date" in result.columns
    assert result["symbol"].tolist() == ["000001.SZ", "000001.SZ"]
    assert len(result) == 2


def test_uppercase_columns_no_error():
    """DataFrame with 'Close', 'Volume' columns → normalize adds symbol, no crash."""
    df = pd.DataFrame({"Close": [5.0], "Volume": [50]})
    result = normalize_daily(df, "600000.SH")
    assert "Close" in result.columns
    assert "Volume" in result.columns
    assert result["symbol"].iloc[0] == "600000.SH"


def test_empty_dict_valuation_batch():
    """Empty dict → normalize_valuation_batch returns empty DataFrame."""
    result = normalize_valuation_batch({}, [])
    assert result.empty
    assert isinstance(result, pd.DataFrame)


def test_mixed_valid_none_valuation_batch():
    """Some symbols have data, some None → returns data for valid ones only."""
    dates = pd.DatetimeIndex(["2026-01-01"], name="date")
    df_a = pd.DataFrame({"pe_ratio": [15.0]}, index=dates)
    df_dict = {"000001.SZ": df_a, "000002.SZ": None, "600000.SH": pd.DataFrame()}
    result = normalize_valuation_batch(df_dict, ["000001.SZ", "000002.SZ", "600000.SH"])
    assert len(result) == 1
    assert result["symbol"].iloc[0] == "000001.SZ"


def test_duplicate_columns_after_concat():
    """Two symbols with overlapping columns → concat works without crash."""
    dates = pd.DatetimeIndex(["2026-01-01"], name="date")
    df_a = pd.DataFrame({"pe_ratio": [15.0]}, index=dates)
    df_b = pd.DataFrame({"pe_ratio": [20.0]}, index=dates)
    df_dict = {"000001.SZ": df_a, "000002.SZ": df_b}
    result = normalize_valuation_batch(df_dict, ["000001.SZ", "000002.SZ"])
    assert len(result) == 2
    assert set(result["symbol"].tolist()) == {"000001.SZ", "000002.SZ"}
    assert "pe_ratio" in result.columns


def test_all_symbols_none_or_empty():
    """All symbols None/empty → returns empty DataFrame."""
    df_dict = {"000001.SZ": None, "000002.SZ": pd.DataFrame()}
    result = normalize_valuation_batch(df_dict, ["000001.SZ", "000002.SZ"])
    assert result.empty


def test_single_symbol_valuation_batch():
    """Single symbol → returns DataFrame with that symbol's data."""
    dates = pd.DatetimeIndex(["2026-01-01", "2026-01-02"], name="date")
    df = pd.DataFrame({"pe_ratio": [15.0, 16.0]}, index=dates)
    df_dict = {"000001.SZ": df}
    result = normalize_valuation_batch(df_dict, ["000001.SZ"])
    assert len(result) == 2
    assert result["symbol"].tolist() == ["000001.SZ", "000001.SZ"]


def test_schema_normalize_datetime_index_to_date():
    """DataNormalizer: DatetimeIndex → date column, converted to date objects."""
    from analysis_v2.data_fetch.normalizers import DataNormalizer

    dates = pd.DatetimeIndex(["2026-01-01", "2026-01-02"], name="date")
    df = pd.DataFrame({"open": [10, 11], "close": [12, 13]}, index=dates)
    normalizer = DataNormalizer()
    result = normalizer.normalize("stock_daily", df, {"symbol": "000001.SZ", "adjust": "hfq"})
    assert "date" in result.columns
    assert "symbol" in result.columns
    assert len(result) == 2
    assert all(isinstance(d, pd.Timestamp) or hasattr(d, "year") for d in result["date"])


def test_schema_normalize_empty_df():
    """DataNormalizer: empty or None DataFrame → returns empty DataFrame."""
    from analysis_v2.data_fetch.normalizers import DataNormalizer

    normalizer = DataNormalizer()
    assert normalizer.normalize("stock_daily", pd.DataFrame()).empty
    assert normalizer.normalize("stock_daily", None).empty


def test_schema_normalize_unknown_table():
    """DataNormalizer: unknown table name → raises ValueError."""
    from analysis_v2.data_fetch.normalizers import DataNormalizer

    normalizer = DataNormalizer()
    with pytest.raises(ValueError, match="Unknown table"):
        normalizer.normalize("nonexistent_table", pd.DataFrame({"a": [1]}))


def test_schema_normalize_context_pk_fill():
    """DataNormalizer: missing PK columns filled from context."""
    from analysis_v2.data_fetch.normalizers import DataNormalizer

    dates = pd.DatetimeIndex(["2026-01-01"], name="date")
    df = pd.DataFrame({"open": [10.0], "close": [12.0]}, index=dates)
    normalizer = DataNormalizer()
    result = normalizer.normalize("stock_daily", df, {"symbol": "000001.SZ", "adjust": "hfq"})
    assert "symbol" in result.columns
    assert result["symbol"].iloc[0] == "000001.SZ"
    assert "adjust" in result.columns


def test_schema_normalize_dedup_by_pk():
    """DataNormalizer: duplicate PK rows are deduplicated (keep last)."""
    from analysis_v2.data_fetch.normalizers import DataNormalizer

    dates = pd.DatetimeIndex(["2026-01-01", "2026-01-01"], name="date")
    df = pd.DataFrame(
        {"open": [10.0, 10.5], "close": [12.0, 12.5], "symbol": ["000001.SZ", "000001.SZ"]},
        index=dates,
    )
    normalizer = DataNormalizer()
    result = normalizer.normalize("stock_valuation", df, {"symbol": "000001.SZ"})
    assert len(result) == 1


def test_flatten_symbol_dict_direct():
    """Tests _flatten_symbol_dict logic directly via fetcher import."""
    from analysis_v2.data_fetch.fetcher import DataFetcher, FetchContext

    fetcher = DataFetcher.__new__(DataFetcher)
    dates = pd.DatetimeIndex(["2026-01-01"], name="date")
    df_a = pd.DataFrame({"close": [10.0]}, index=dates)
    df_b = pd.DataFrame({"close": [20.0]}, index=dates)
    data = {"000001.SZ": df_a, "000002.SZ": df_b}
    result = fetcher._flatten_symbol_dict(data, "stock_daily")
    assert len(result) == 2
    assert set(result["symbol"].tolist()) == {"000001.SZ", "000002.SZ"}


def test_flatten_symbol_dict_empty():
    """_flatten_symbol_dict with empty dict → empty DataFrame."""
    from analysis_v2.data_fetch.fetcher import DataFetcher

    fetcher = DataFetcher.__new__(DataFetcher)
    result = fetcher._flatten_symbol_dict({}, "stock_daily")
    assert result.empty


def test_flatten_symbol_dict_none_values():
    """_flatten_symbol_dict skips None/empty DataFrames in dict."""
    from analysis_v2.data_fetch.fetcher import DataFetcher

    fetcher = DataFetcher.__new__(DataFetcher)
    dates = pd.DatetimeIndex(["2026-01-01"], name="date")
    df_a = pd.DataFrame({"close": [10.0]}, index=dates)
    data = {"000001.SZ": df_a, "000002.SZ": None, "600000.SH": pd.DataFrame()}
    result = fetcher._flatten_symbol_dict(data, "stock_daily")
    assert len(result) == 1
    assert result["symbol"].iloc[0] == "000001.SZ"


def test_schema_normalize_type_coercion():
    """DataNormalizer: numeric strings coerced to float64, string columns to string."""
    from analysis_v2.data_fetch.normalizers import DataNormalizer

    dates = pd.DatetimeIndex(["2026-01-01"], name="date")
    df = pd.DataFrame({"open": ["10.5"], "close": ["12.3"]}, index=dates)
    normalizer = DataNormalizer()
    result = normalizer.normalize("stock_daily", df, {"symbol": "000001.SZ", "adjust": "hfq"})
    assert result["open"].dtype == np.float64
    assert result["close"].dtype == np.float64
