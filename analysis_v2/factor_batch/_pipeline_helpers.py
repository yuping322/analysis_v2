"""pipeline 工具函数：验证、检测、过滤、记录"""

from __future__ import annotations

import json
import logging
import os
import platform
import resource
from datetime import datetime

from ..core.config import FILE_LOCK_TIMEOUT, TEMP_AUDIT_DIR
from ..core.lock import FileLock
from .duckdb_parquet import get_shared_connection, query_distinct_symbols
from .types import BatchConfig

logger = logging.getLogger(__name__)


def get_write_lock(file_path: str, timeout: float = FILE_LOCK_TIMEOUT) -> FileLock:
    """返回目标 parquet 文件的跨进程写锁（`<file_path>.lock` + fcntl.flock）。

    历史上这里返回 threading.Lock（进程内锁）：两个 `factor compute` 进程对
    同一个 file_path 做 read-modify-write（读已有列 → merge 新因子列 → 写回）
    互不知晓，后写的会静默抹掉先写的因子列（P0 并发缺陷）。FileLock 通过
    锁文件的 flock 提供跨进程互斥，同时对同进程内的并发线程同样有效
    （flock 绑定 open file description，非绑定进程）。仅覆盖同机多进程，
    不覆盖跨机器共享存储（NFS 上 flock 不可靠）。
    """
    return FileLock(f"{file_path}.lock", timeout=timeout)


def validate_config(config: BatchConfig) -> None:
    if config.symbols is None:
        config.symbols = _load_default_symbols()
    if not config.symbols:
        msg = "symbols must not be empty"
        raise ValueError(msg)
    if not config.start_date or not config.end_date:
        msg = "start_date and end_date are required"
        raise ValueError(msg)
    if config.start_date > config.end_date:
        raise ValueError(f"start_date {config.start_date} > end_date {config.end_date}")
    data_dir = str(config.data_dir or DEFAULT_DATA_DIR)
    valid = filter_valid_symbols(config.symbols, data_dir)
    if not valid:
        msg = "No valid symbols found in market data cache"
        raise ValueError(msg)
    if len(valid) < len(config.symbols):
        logger.info(
            "Filtered %d invalid symbols: %d remain",
            len(config.symbols) - len(valid),
            len(valid),
        )
        config.symbols[:] = valid


def filter_valid_symbols(symbols: list[str], data_dir: str) -> list[str]:
    from ..data.context import DataSourceContext
    from ..data.session_cache import SessionDataSource

    ds = DataSourceContext.get_data_source()
    session_cached: set[str] | None = None
    if isinstance(ds, SessionDataSource):
        session_cached = {str(symbol).lower() for symbol in ds.get_cached_symbols()}
        if len(session_cached) * 10 >= len(symbols):
            filtered = [s for s in symbols if s.lower() in session_cached]
            if len(filtered) >= len(symbols) * 0.5:
                return filtered
        logger.warning(
            "Session cache too sparse (%d/%d symbols, %.0f%%), skipping cache-based filter",
            len(session_cached),
            len(symbols),
            len(session_cached) / len(symbols) * 100 if symbols else 0,
        )

    import glob

    parquet_files = glob.glob(
        os.path.join(data_dir, "**/data*.parquet"), recursive=True
    )
    if not parquet_files:
        if session_cached and len(session_cached) * 10 >= len(symbols):
            filtered = [s for s in symbols if s.lower() in session_cached]
            if len(filtered) >= len(symbols) * 0.5:
                return filtered
        return symbols
    con = get_shared_connection()
    try:
        found = query_distinct_symbols(
            con,
            data_dir + "/daily/stock_daily/**/data*.parquet",
            [s.lower() for s in symbols],
        )
        valid = {str(s).lower() for s in found}
        return [s for s in symbols if s.lower() in valid]
    except Exception:
        if session_cached and len(session_cached) * 10 >= len(symbols):
            filtered = [s for s in symbols if s.lower() in session_cached]
            if len(filtered) >= len(symbols) * 0.5:
                return filtered
        return symbols


def resolve_trading_day(date: str) -> str:
    try:
        from ..data.context import DataSourceContext

        ds = DataSourceContext.get_data_source()
        if ds is None:
            return date
        cal = ds.get_trading_calendar(end_date=date, count=1)
        if cal is not None and len(cal) > 0:
            last = str(cal[-1].date())
            if last != date:
                logger.debug("%s !=> %s", date, last)
            return last
    except Exception:
        pass
    return date


def resolve_factors(config: BatchConfig) -> list[str]:
    from ..factors import FactorRegistry

    factors = (
        list(config.factors)
        if config.factors
        else FactorRegistry.list_factors(status="active")
    )
    exclude = set(config.exclude_categories or ())
    if config.categories:
        exclude -= set(config.categories)
    factors = [f for f in factors if get_category(f) not in exclude]
    if config.categories:
        cat_set = set(config.categories)
        factors = [f for f in factors if get_category(f) in cat_set]
    return factors


def get_category(name: str) -> str | None:
    try:
        from ..factors import FactorRegistry

        return FactorRegistry.get(name).category
    except Exception:
        return None


def check_unknown_categories(file_groups: dict[str, list[str]]) -> None:
    other = file_groups.get("other", [])
    if len(other) > 5:
        logger.warning(
            "%d factors in 'other' file group",
            len(other),
        )


def get_peak_memory_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 * 1024) if platform.system() == "Darwin" else rss / 1024


def write_audit_log(event_type: str, data: dict) -> None:
    try:
        _audit_dir = TEMP_AUDIT_DIR
        _audit_dir.mkdir(parents=True, exist_ok=True)
        log_file = _audit_dir / f"pipeline_{datetime.now().strftime('%Y%m%d')}.jsonl"
        record = {"ts": datetime.now().isoformat(), "event": event_type, **data}
        with open(log_file, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


def detect_nan_columns(date: str, parquet_file: str, cols: set) -> set:
    import pyarrow.parquet as pq

    try:
        pf = pq.ParquetFile(str(parquet_file))
        total_rows = pf.metadata.num_rows
        if total_rows == 0:
            return set()
        col_to_idx = {c: i for i, c in enumerate(pf.schema_arrow.names)}
        nan_cols: set = set()
        for c in cols:
            idx = col_to_idx.get(c)
            if idx is None:
                continue
            all_nan = True
            for rg in range(pf.metadata.num_row_groups):
                col_meta = pf.metadata.row_group(rg).column(idx)
                if col_meta.statistics is None:
                    continue
                if col_meta.statistics.null_count < col_meta.num_values:
                    all_nan = False
                    break
            if all_nan:
                nan_cols.add(c)
        return nan_cols
    except Exception:
        return set()


def get_existing_cols(
    date: str, output_dir: str, exclude_nan: bool = True
) -> tuple[set, set, bool]:
    import glob as _glob

    import pyarrow.parquet as pq

    date_dir = os.path.join(output_dir, date[:4], date)
    if not os.path.isdir(date_dir):
        return set(), set(), False
    seen_corrupted = False
    all_cols: set = set()
    all_nan: set = set()
    for parquet_file in _glob.glob(os.path.join(date_dir, "*.parquet")):
        # _partial_* 是护栏重定向的暂存文件，不代表因子已完整计算，
        # 计入 existing_cols 会让增量运行错误跳过重算（与读侧 glob 一致）。
        if os.path.basename(parquet_file).startswith("_partial_"):
            continue
        try:
            pf = pq.ParquetFile(str(parquet_file))
            cols = set(pf.schema_arrow.names) - {"date", "symbol"}
            all_cols.update(cols)
        except Exception:
            bak = f"{parquet_file}.bak.{int(datetime.now().timestamp())}"
            try:
                os.rename(parquet_file, bak)
            except OSError:
                pass
            seen_corrupted = True
            continue

        if exclude_nan and cols:
            nan_cols = detect_nan_columns(date, parquet_file, cols)
            all_cols.update(c for c in cols if c not in nan_cols)
            all_nan.update(nan_cols)
        else:
            all_cols.update(cols)

    return all_cols, all_nan, seen_corrupted


def filter_existing_factors(
    factors: list[str],
    date: str,
    fg_name: str,
    output_dir: str,
) -> list[str]:
    import pyarrow.parquet as pq

    year = date[:4]
    file_name = (
        f"factors_{fg_name}.parquet" if fg_name != "factors" else "factors.parquet"
    )
    file_path = os.path.join(output_dir, year, date, file_name)
    try:
        existing_cols = set(pq.ParquetFile(file_path).schema.names)
    except Exception:
        return factors
    existing_cols.discard("date")
    existing_cols.discard("symbol")
    return [f for f in factors if f not in existing_cols]


def needs_recompute(date: str, factor_names: list[str], output_dir: str) -> list[str]:
    existing, nan_cols, _ = get_existing_cols(date, output_dir)
    return [f for f in factor_names if f not in existing or f in nan_cols]


from .data import DEFAULT_DATA_DIR


def _load_default_symbols() -> list[str]:
    """Load symbols from all_symbols.txt."""
    try:
        from analysis_v2.core.config import ALL_SYMBOLS_FILE

        with open(ALL_SYMBOLS_FILE) as f:
            return [
                line.strip() for line in f if line.strip() and not line.startswith("#")
            ]
    except Exception:
        return ["000001.SZ", "002415.SZ", "002594.SZ"]
