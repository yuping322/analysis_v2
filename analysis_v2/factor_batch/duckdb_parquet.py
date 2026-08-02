"""DuckDB 读 parquet 面板的参数化封装（避免 symbol/date 拼接进 SQL）。"""

from __future__ import annotations

import logging
import os
import threading
from typing import TYPE_CHECKING

import pandas as pd

from analysis_v2.core.config import DUCKDB_MEMORY
from analysis_v2.data._error import API_EXCEPTIONS

if TYPE_CHECKING:
    import duckdb

logger = logging.getLogger(__name__)

# ── 模块级共享 DuckDB 连接（避免多次 connect(":memory:")） ──

_shared_conn: duckdb.DuckDBPyConnection | None = None
_shared_conn_lock = threading.Lock()
_SHARED_THREADS = max(1, (os.cpu_count() or 4))
_SHARED_MEMORY = DUCKDB_MEMORY


def get_shared_connection() -> duckdb.DuckDBPyConnection:
    """获取/创建模块级共享 DuckDB 连接（线程安全，单例）。"""
    global _shared_conn
    if _shared_conn is None:
        with _shared_conn_lock:
            if _shared_conn is None:
                import duckdb

                _shared_conn = duckdb.connect(":memory:")
                _shared_conn.execute(f"SET threads={_SHARED_THREADS}")
                _shared_conn.execute(f"SET memory_limit='{_SHARED_MEMORY}'")
                _shared_conn.execute("SET temp_directory='/tmp/duckdb_factor_batch'")
    return _shared_conn


def close_shared_connection():
    """关闭共享连接（通常不需要显式调用，进程退出时自动清理）。"""
    global _shared_conn
    with _shared_conn_lock:
        if _shared_conn is not None:
            try:
                _shared_conn.close()
            except Exception:
                pass
            _shared_conn = None


def query_long_ohlcv(
    con: duckdb.DuckDBPyConnection,
    parquet_glob: str,
    symbols: list[str],
    start: str,
    end: str,
    *,
    adjust: str | None = None,
    include_amount: bool = True,
) -> pd.DataFrame:
    """从 read_parquet 长表读行情；symbol 与日期区间为绑定参数。"""
    if not symbols:
        return pd.DataFrame()

    amount_sql = ", amount" if include_amount else ""
    where_parts = [
        "symbol = any(?)",
        "cast(date as date) >= cast(? as date)",
        "cast(date as date) <= cast(? as date)",
    ]
    normalized_symbols = [str(symbol).lower() for symbol in symbols]
    where_parts[0] = "lower(cast(symbol as varchar)) = any(?)"
    params: list[object] = [parquet_glob, normalized_symbols, start, end]

    if adjust:
        where_parts.append("lower(cast(adjust as varchar)) = lower(?)")
        params.append(adjust)

    where_sql = " AND ".join(where_parts)
    sql = f"""
        SELECT date, symbol, open, high, low, close{amount_sql},
               COALESCE(volume, vol) AS volume
        FROM read_parquet(?, union_by_name=true, hive_partitioning=true)
        WHERE {where_sql}
        ORDER BY symbol, date
        """
    try:
        return con.execute(sql, params).fetchdf()
    except API_EXCEPTIONS as e:
        if adjust:
            logger.debug(
                "OHLCV query with adjust=%s failed (%s), retrying without adjust filter",
                adjust,
                e,
            )
            where_parts = where_parts[:-1]
            params = params[:-1]
            where_sql = " AND ".join(where_parts)
            sql = f"""
                SELECT date, symbol, open, high, low, close{amount_sql},
                       COALESCE(volume, vol) AS volume
                FROM read_parquet(?, union_by_name=true, hive_partitioning=true)
                WHERE {where_sql}
                ORDER BY symbol, date
                """
            return con.execute(sql, params).fetchdf()
        raise


def query_distinct_symbols(
    con: duckdb.DuckDBPyConnection,
    parquet_glob: str,
    symbols: list[str],
    lookback_days: int = 60,
) -> list[str]:
    """返回 ``symbols`` 中在 parquet 中存在的代码（限制扫描最近 lookback_days 天）。

    限制日期范围避免 DuckDB 遍历全部历史 parquet 文件（13年）。
    利用 hive partitioning 的 date 列进行分区裁剪, 大幅加速。
    """
    if not symbols:
        return []
    from datetime import datetime, timedelta

    start = (datetime.now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    rows = con.execute(
        """
        SELECT DISTINCT symbol
        FROM read_parquet(?, union_by_name=true, hive_partitioning=true)
        WHERE lower(cast(symbol as varchar)) = any(?) AND date >= ?
        """,
        [parquet_glob, [str(symbol).lower() for symbol in symbols], start],
    ).fetchall()
    return [str(r[0]) for r in rows]
