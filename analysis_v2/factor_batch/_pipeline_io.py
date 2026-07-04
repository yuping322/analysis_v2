"""pipeline 写入与 OHLCV 加载"""

from __future__ import annotations

import logging
import os
import uuid
import warnings

import pandas as pd

from ..core.config import FACTOR_CACHE_DIR
from ..data._error import API_EXCEPTIONS
from ..core.schemas.factor_schemas import FACTOR_BASE_SCHEMA
from ..core.store.normalize import normalize_for_storage
from .duckdb_parquet import get_shared_connection
from .types import BatchResult

logger = logging.getLogger(__name__)


def write_factors(
    df: pd.DataFrame,
    date: str,
    category: str,
    force: bool,
    result: BatchResult | None,
    output_dir: str | None = None,
) -> None:
    warnings.warn(
        "_pipeline_io.write_factors is deprecated. Use pipeline.py's main output format instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    if output_dir is None:
        output_dir = str(FACTOR_CACHE_DIR)
    year = date[:4]
    date_dir = os.path.join(output_dir, category, year, date)
    os.makedirs(date_dir, exist_ok=True)
    if force:
        import glob as _glob

        for old in _glob.glob(os.path.join(date_dir, "*.parquet")):
            try:
                os.remove(old)
            except OSError:
                pass
    factor_cols = [c for c in df.columns if c not in ("date", "symbol")]
    if not factor_cols:
        return
    dfn = normalize_for_storage(
        df,
        schema=FACTOR_BASE_SCHEMA,
        primary_key=["symbol", "date"],
        preserve_extra=True,
    )
    for col in factor_cols:
        col_path = os.path.join(date_dir, f"{col}.parquet")
        col_df = dfn[["date", "symbol", col]].dropna(subset=[col])
        if col_df.empty:
            continue
        tmp_path = col_path + ".tmp." + uuid.uuid4().hex
        col_df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, col_path)
    if result:
        result.rows_written += len(dfn)


def write_factors_incremental(
    df: pd.DataFrame,
    date: str,
    category: str,
    force: bool,
    result: BatchResult | None,
    output_dir: str | None = None,
) -> None:
    if output_dir is None:
        from ..core.config import FACTOR_CACHE_DIR

        output_dir = str(FACTOR_CACHE_DIR)
    year = date[:4]
    date_dir = os.path.join(output_dir, category, year, date)
    os.makedirs(date_dir, exist_ok=True)
    if force:
        import glob as _glob

        for old in _glob.glob(os.path.join(date_dir, "*.parquet")):
            try:
                os.remove(old)
            except OSError:
                pass
    factor_cols = [c for c in df.columns if c not in ("date", "symbol")]
    if not factor_cols:
        return
    dfn = normalize_for_storage(
        df,
        schema=FACTOR_BASE_SCHEMA,
        primary_key=["symbol", "date"],
        preserve_extra=True,
    )
    for col in factor_cols:
        col_path = os.path.join(date_dir, f"{col}.parquet")
        col_df = dfn[["date", "symbol", col]].dropna(subset=[col])
        if col_df.empty:
            continue
        tmp_path = col_path + ".tmp." + uuid.uuid4().hex
        col_df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, col_path)
    if result:
        result.rows_written += len(dfn)


def load_ohlcv_from_session(
    symbols: list[str],
    start: str,
    end: str,
    adjust: str,
) -> pd.DataFrame:
    from ..data.abstract_data_source import DataSourceContext
    from ..data.session_cache import SessionDataSource

    ds = DataSourceContext.get_data_source()
    if not isinstance(ds, SessionDataSource):
        return pd.DataFrame()
    s0, e0 = pd.Timestamp(start), pd.Timestamp(end)
    frames: list[pd.DataFrame] = []
    for sym in symbols:
        raw = ds.get_stock_daily(sym, start_date=start, end_date=end, adjust=adjust)
        if raw is None or not isinstance(raw, pd.DataFrame) or raw.empty:
            continue
        part = raw.reset_index()
        if "date" not in part.columns:
            if "index" in part.columns:
                part = part.rename(columns={"index": "date"})
            else:
                part = part.rename(columns={part.columns[0]: "date"})
        part["symbol"] = str(sym).lower()
        dt = pd.to_datetime(part["date"], errors="coerce")
        part = part.loc[(dt >= s0) & (dt <= e0)]
        if not part.empty:
            frames.append(part)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_ohlcv_from_storage(
    symbols: list[str],
    start: str,
    end: str,
    adjust: str,
) -> pd.DataFrame:
    from ..data.abstract_data_source import DataSourceContext
    from ..data.storage import StorageDataSource

    ds = DataSourceContext.get_data_source()
    if ds is None:
        ds = StorageDataSource()
        DataSourceContext.set_data_source(ds)
    frames: list[pd.DataFrame] = []
    for sym in symbols:
        raw = ds.get_stock_daily(sym, start_date=start, end_date=end, adjust=adjust)
        if raw is None or not isinstance(raw, pd.DataFrame) or raw.empty:
            continue
        part = raw.reset_index()
        if "date" not in part.columns:
            if "index" in part.columns:
                part = part.rename(columns={"index": "date"})
        part["symbol"] = str(sym).lower()
        frames.append(part)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_ohlcv_panel(
    data_dir: str,
    symbols: list[str],
    start: str,
    end: str,
    adjust: str,
    config=None,
) -> pd.DataFrame:
    mode = (
        (getattr(config, "ohlcv_source", None) or "auto").lower() if config else "auto"
    )
    if mode in ("auto", "session"):
        panel = load_ohlcv_from_session(symbols, start, end, adjust)
        if not panel.empty:
            logger.debug("OHLCV panel from SessionDataSource: %d rows", len(panel))
            return panel
        if mode == "session":
            return pd.DataFrame()
    if mode in ("auto", "parquet"):
        panel = _load_ohlcv(data_dir, symbols, start, end, adjust)
        if not panel.empty:
            return panel
        if mode == "parquet":
            return pd.DataFrame()
    return pd.DataFrame()


def _load_ohlcv(
    data_dir: str,
    symbols: list[str],
    start: str,
    end: str,
    adjust: str,
) -> pd.DataFrame:
    try:
        return _load_ohlcv_duckdb(data_dir, symbols, start, end)
    except API_EXCEPTIONS as e:
        logger.warning("DuckDB load failed, falling back to Storage: %s", e)
        return load_ohlcv_from_storage(symbols, start, end, adjust)


def _load_ohlcv_duckdb(
    data_dir: str,
    symbols: list[str],
    start: str,
    end: str,
    adjust: str,
) -> pd.DataFrame:
    import glob as _glob

    data_pattern = os.path.join(data_dir.rstrip("/"), "**/data.parquet")
    parquet_files = _glob.glob(data_pattern, recursive=True)
    if not parquet_files:
        raise FileNotFoundError(f"No data.parquet files under {data_dir}")
    con = get_shared_connection()
    placeholders = ", ".join("?" for _ in symbols)
    sql = f"""
        SELECT * FROM read_parquet({os.path.join(data_dir, "**", "data.parquet")!r},
                                  union_by_name=true)
        WHERE lower(symbol) IN ({placeholders})
          AND date >= ? AND date <= ?
        ORDER BY symbol, date
    """
    params = [str(s).lower() for s in symbols] + [start, end]
    return con.execute(sql, params).df()
