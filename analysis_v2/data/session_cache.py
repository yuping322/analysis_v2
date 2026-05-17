"""因子计算会话缓存层

在 compute_factors() 开始前一次性预加载行情+估值数据到内存，
所有因子共用同一份数据，将 520 万次 Parquet IO 降为个位数。

使用方法:
    from analysis_v2.data.session_cache import SessionDataSource
    from analysis_v2.core.config import DEFAULT_COMPUTE_DATE
    base_ds = DataSourceContext.get_data_source()
    ds = SessionDataSource(base_ds, symbols, end_date=DEFAULT_COMPUTE_DATE)
    DataSourceContext.set_data_source(ds)
    # ... 执行计算 ...
    DataSourceContext.set_data_source(base_ds)
"""

from __future__ import annotations

import logging
import threading
from collections import defaultdict

import pandas as pd

from ..core.config import CACHE_DIR
from ..core.fin_cache import (
    _df_key,
    _norm_balance_cache,
    _norm_cashflow_cache,
    _norm_income_cache,
)
from ..core.fin_cache import (
    clear as _clear_fin_cache,
)
from ..core.schemas import TABLES as _TABLES
from ..core.schemas import build_method_table_map
from ..core.store import DuckDBEngine
from ..factors.financials import (
    _normalize_balance,
    _normalize_cashflow,
    _normalize_income,
)

logger = logging.getLogger(__name__)

DAILY_COLS = [
    "symbol",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "turnover_rate",
    "adjust",
]
VALUATION_COLS = [
    "symbol",
    "date",
    "pe_ratio",
    "pb_ratio",
    "ps_ratio",
    "pcf_ratio",
    "market_cap",
    "circulating_market_cap",
]

# 预加载的最大历史天数（最长 batch 因子 MA120 + 余量）
MAX_DAILY_LOOKBACK = 300

# 懒缓存写回的大小阈值（超过此大小的结果不写回 _raw_cache，避免内存泄漏）
_MAX_LAZY_CACHE_BYTES = 50 * 1024 * 1024  # 50MB


def _slice_by_date(df, start_date, end_date):
    """按日期范围切片 DataFrame（index 须为 DatetimeIndex）。"""
    if df is None or df.empty:
        return df
    if end_date and start_date:
        mask = (df.index >= pd.Timestamp(start_date)) & (
            df.index <= pd.Timestamp(end_date)
        )
        return df[mask]
    if end_date:
        return df[df.index <= pd.Timestamp(end_date)]
    if start_date:
        return df[df.index >= pd.Timestamp(start_date)]
    return df


def _should_lazy_cache(df) -> bool:
    """判断是否值得将结果懒缓存到 _raw_cache。

    超过 _MAX_LAZY_CACHE_BYTES 的结果不写回，避免大表（如 money_flow）
    全量缓存导致内存膨胀。
    """
    if df is None:
        return False
    try:
        size = df.memory_usage(deep=True).sum()
        return size <= _MAX_LAZY_CACHE_BYTES
    except Exception:
        return True


# 无 symbol 列的宏数据方法（预加载+懒缓存，避免逐因子重复 DuckDB 查询）
_KNOWN_MACRO_NO_SYMBOL = {
    "get_bond_yield",
    "get_cpi_data",
    "get_ppi_data",
    "get_pmi_index",
    "get_gdp",
    "get_foreign_trade",
    "get_m2_supply",
    "get_social_financing",
    "get_shibor_rate",
    "get_gold_price",
    "get_crude_oil",
    "get_currency_exchange_rate",
    "get_macro_indicator",
    "get_macro_series",
    "get_industrial_production",
}


def _coalesce_vol(df: pd.DataFrame) -> pd.DataFrame:
    """兼容 vol→volume 列名差异（部分数据源 parquet 使用 vol 列名）"""
    if df.empty:
        return df
    if "vol" in df.columns:
        if "volume" in df.columns:
            df["volume"] = df["volume"].fillna(df["vol"])
        else:
            df = df.rename(columns={"vol": "volume"})
        df = df.drop(columns=["vol"], errors="ignore")
    return df


class SessionDataSource:
    """因子计算会话缓存层。

    包装 StorageDataSource，按日期预加载数据到内存，
    使得 1016 因子 × 5128 股票的重复读取降为 2 次 DuckDB 查询。

    `__getattr__` 将未缓存的方法自动透传给原始 StorageDataSource，
    因此只有 stock_daily 和 valuation 从缓存走，其余保持原样。
    """

    def __init__(
        self,
        base_ds,
        symbols: list[str],
        end_date: str,
        max_daily_count: int = MAX_DAILY_LOOKBACK,
    ):
        self._ds = base_ds
        self._daily: dict[str, dict[str, pd.DataFrame]] = {}
        self._valuation: dict[str, pd.DataFrame] = {}
        self._index_daily: dict[str, pd.DataFrame] = {}
        self._raw_cache: dict[str, dict[str, pd.DataFrame]] = {}
        self._macro_cache: dict[str, pd.DataFrame] = {}
        self._industry: dict[str, dict] = {}
        self._ttm_cache: dict[str, dict[str, pd.DataFrame]] = {}
        self._cache_stats: defaultdict[str, defaultdict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self._end_date = end_date

        # Clear financial compute cache from previous session
        _clear_fin_cache()

        # Normalize to lowercase — parquet stores lowercase (e.g., 000001.sz)
        # while all_symbols.txt may contain uppercase (e.g., 000001.SZ).
        # DuckDB/pandas comparisons are case-sensitive, match the data side.
        symbols = [s.lower() if isinstance(s, str) else s for s in symbols]

        mgr = getattr(base_ds, "_manager", None)
        if mgr is not None and hasattr(mgr, "base_dir"):
            self._base_dir = str(mgr.base_dir)
        else:
            self._base_dir = str(CACHE_DIR / "market_data")

        self._engine = DuckDBEngine(self._base_dir, memory_limit="1GB")

        lookback_start = (pd.Timestamp(end_date) - pd.DateOffset(months=18)).strftime(
            "%Y-%m-%d"
        )
        fin_lookback_start = (pd.Timestamp(end_date) - pd.DateOffset(years=5)).strftime(
            "%Y-%m-%d"
        )
        self._fin_lookback = fin_lookback_start

        # 存储供首次 miss → batch 加载使用
        self._symbols = list(symbols)
        self._lookback_start = lookback_start
        self._batch_loading_events: dict[str, threading.Event] = {}
        self._batch_lock = threading.Lock()
        self._empty_tables: set[str] = set()

        # 构建表元信息映射，供 batch 加载用
        self._table_info: dict[str, dict] = {}
        for t in _TABLES.list_all().values():
            if t.provider_method:
                self._table_info[t.name] = {
                    "path": f"{t.storage_layer}/{t.name}",
                    "date_col": t.partition_by,
                    "freq": "QE" if t.frequency == "quarterly" else "D",
                    "flat_file": t.session_cache_flat_file,
                    "extra_where": t.session_cache_extra_where,
                }

        self._preload_daily(symbols, lookback_start, end_date, max_daily_count)
        self._preload_valuation(symbols, lookback_start, end_date)
        self._preload_index_daily(lookback_start, end_date)
        self._preload_raw_data(symbols, end_date, fin_lookback_start)
        self._preload_macro_data()

        self._pre_normalize_financial()

        self._raw_method_map = {m: t.name for m, t in build_method_table_map().items()}
        # 预填充缓存字典（即使预加载为空，_reader 也能懒缓存 DuckDB 结果）
        for table_name in self._raw_method_map.values():
            self._raw_cache.setdefault(table_name, {})

        # 标记完全空表：预加载后某张表所有 symbol 都是空 DataFrame，后续访问不再触发 loading
        for table_name, cache_dict in self._raw_cache.items():
            if cache_dict and all(
                isinstance(df, pd.DataFrame) and df.empty for df in cache_dict.values()
            ):
                self._empty_tables.add(table_name)

    def clear(self):
        """Release all cached data to free memory."""
        self._daily.clear()
        self._valuation.clear()
        self._index_daily.clear()
        self._raw_cache.clear()
        self._macro_cache.clear()
        self._industry.clear()
        self._ttm_cache.clear()
        _clear_fin_cache()

    def _preload_index_daily(self, lookback_start, end_date):
        try:
            df = self._engine.batch_load(
                table="daily/index_daily",
                symbols=[],
                date_col="date",
                date_start=lookback_start,
                date_end=end_date,
                columns=["index_code", "date", "close"],
                symbol_col="index_code",
                skip_recent_seconds=30.0,
            )
        except Exception as e:
            logger.warning("Failed to preload index daily: %s", e)
            df = pd.DataFrame()
        if df.empty:
            logger.info(
                "Index daily empty from DuckDB for %s~%s, trying fallback",
                lookback_start,
                end_date,
            )
            # 回退：从底层数据源逐指数加载并拼装缓存
            # A-share 常见基准指数
            index_codes = ["000300.SH", "000905.SH", "000016.SH", "000688.SH", "399001.SZ"]
            fallback_dfs = []
            for ic in index_codes:
                try:
                    idf = self._ds.get_index_daily(ic, start_date=lookback_start, end_date=end_date)
                    if idf is not None and not idf.empty and "close" in idf.columns:
                        idf = idf[["close"]].copy()
                        idf["index_code"] = ic.lower()
                        idf.index.name = None
                        fallback_dfs.append(idf)
                except Exception:
                    continue
            if fallback_dfs:
                df = pd.concat(fallback_dfs).reset_index()
        if df.empty:
            return
        df = df.rename(columns={"index_code": "symbol"})
        for sym, grp in df.groupby("symbol", sort=False):
            processed = grp.reset_index(drop=True).set_index(
                pd.to_datetime(grp["date"], format="mixed")
            )
            processed.index.name = None
            self._index_daily[str(sym)] = processed

    # ── 预加载 ────────────────────────────────────────────────────────

    def _preload_daily(self, symbols, lookback_start, end_date, max_count):
        df = self._load_daily_fallback(symbols, lookback_start, end_date, max_count)

        if df.empty:
            logger.warning("stock_daily empty for %s ~ %s", lookback_start, end_date)
            return

        # 兼容 ts_code→symbol 列名差异
        if "ts_code" in df.columns and "symbol" not in df.columns:
            df = df.rename(columns={"ts_code": "symbol"})

        # 强制规范化 adjust 列：非标准值全部映射为 qfq
        if "adjust" in df.columns:
            df["adjust"] = df["adjust"].apply(
                lambda x: x if x in ("qfq", "hfq", "none") else "qfq"
            )

        df = df.drop_duplicates(subset=["symbol", "date", "adjust"], keep="last")

        for sym, group in df.groupby("symbol", sort=False):
            sym_str = str(sym).lower()
            self._daily.setdefault(sym_str, {})
            for adj_type, adj_group in group.groupby("adjust"):
                sub_df = adj_group.reset_index(drop=True)
                sub_df = sub_df.drop(columns=["adjust"], errors="ignore")
                if max_count is not None and len(sub_df) > max_count:
                    sub_df = sub_df.tail(max_count)
                sub_df.index = pd.to_datetime(sub_df["date"])
                sub_df.index.name = None
                self._daily[sym_str][str(adj_type).lower()] = sub_df

        # 对未预加载到的 symbol 填充空 qfq DataFrame，避免回退到全表扫
        for sym in symbols:
            if sym not in self._daily:
                self._daily[sym] = {"qfq": pd.DataFrame()}

        total_rows = sum(
            len(df) for sym_dict in self._daily.values() for df in sym_dict.values()
        )

        logger.info(
            "Cached stock_daily: %d symbols, %d dates (%d rows, %.1f MB)",
            len(self._daily),
            df["date"].nunique(),
            total_rows,
            df.memory_usage(deep=True).sum() / 1024 / 1024,
        )

    def _load_daily_fallback(
        self, symbols, lookback_start, end_date, max_count
    ) -> pd.DataFrame:
        """Load stock_daily with fallback: try date-partitioned first,
        then scan all parquet files if no partitions found."""
        _daily_cols = DAILY_COLS
        try:
            df = self._engine.batch_load(
                table="daily/stock_daily",
                symbols=symbols,
                date_col="date",
                date_start=lookback_start,
                date_end=end_date,
                columns=_daily_cols,
                max_retries=3,
                expand_symbol=True,
            )
            df = _coalesce_vol(df)
        except Exception as e:
            logger.warning(
                "stock_daily full col query failed, retrying without turnover_rate: %s",
                e,
            )
            basic_cols = [c for c in _daily_cols if c != "turnover_rate"]
            try:
                df = self._engine.batch_load(
                    table="daily/stock_daily",
                    symbols=symbols,
                    date_col="date",
                    date_start=lookback_start,
                    date_end=end_date,
                    columns=basic_cols,
                    max_retries=3,
                    expand_symbol=True,
                )
                df = _coalesce_vol(df)
            except Exception as e:
                logger.error("Session preload stock_daily failed after retries: %s", e)
                return pd.DataFrame()
            try:
                tr_df = self._engine.batch_load(
                    table="daily/stock_daily",
                    symbols=symbols,
                    date_col="date",
                    date_start=lookback_start,
                    date_end=end_date,
                    columns=["symbol", "date", "turnover_rate"],
                    max_retries=3,
                )
                if not tr_df.empty and "turnover_rate" in tr_df.columns:
                    df = df.merge(tr_df, on=["symbol", "date"], how="left")
            except Exception as e:
                logger.debug("Failed to merge turnover_rate: %s", e)

        # Fallback: if partition-based scan returns empty, scan all files
        if df.empty or len(df) == 0:
            logger.warning(
                "Partition scan empty for stock_daily %s ~ %s, trying full scan",
                lookback_start,
                end_date,
            )
            try:
                table_dir = self._engine.base_dir / "daily" / "stock_daily"
                all_files = sorted(
                    p
                    for p in table_dir.rglob("*.parquet")
                    if p.suffix == ".parquet" and not p.name.endswith(".tmp")
                )
                if all_files:
                    df = self._engine.query_by_paths(all_files, columns=DAILY_COLS)
                    df = _coalesce_vol(df)
                    # Filter by date range and symbols in-memory
                    if not df.empty:
                        df["date"] = pd.to_datetime(df["date"], format="mixed")
                        mask = (
                            (df["date"] >= pd.Timestamp(lookback_start))
                            & (df["date"] <= pd.Timestamp(end_date))
                            & (df["symbol"].isin(symbols))
                        )
                        df = df[mask]
            except Exception as e:
                logger.error("Fallback stock_daily full scan failed: %s", e)
                df = pd.DataFrame()

        return df

    def _preload_valuation(self, symbols, lookback_start, end_date):
        try:
            df = self._engine.batch_load(
                table="daily/stock_valuation",
                symbols=symbols,
                date_col="date",
                date_start=lookback_start,
                date_end=end_date,
                columns=VALUATION_COLS,
                max_retries=3,
                hive_partitioning=True,
                expand_symbol=True,
            )
        except Exception as e:
            logger.error("Session preload stock_valuation failed: %s", e)
            return

        if not df.empty:
            for sym, grp in df.groupby("symbol", sort=False):
                processed = grp.reset_index(drop=True)
                processed = processed.drop_duplicates(subset="date", keep="last")
                processed.index = pd.to_datetime(processed["date"])
                processed.index.name = None
                self._valuation[str(sym)] = processed

            logger.info(
                "Cached stock_valuation: %d symbols (%d rows, %.1f MB)",
                len(self._valuation),
                len(df),
                df.memory_usage(deep=True).sum() / 1024 / 1024,
            )

        # 对未预加载到的 symbol 填充空 DataFrame，避免回退到全表扫
        for sym in symbols:
            if sym not in self._valuation:
                self._valuation[sym] = pd.DataFrame()

    def _preload_raw_data(self, symbols, end_date, lookback_start):
        base = self._base_dir

        # Tables already preloaded by dedicated methods — skip them here
        _SKIP_DUPLICATE = {"stock_daily", "stock_valuation"}
        tables = []
        for t in _TABLES.list_all().values():
            if t.session_cache_enabled and t.storage_layer not in (
                "daily",
                "quarterly",
                "event",
                "meta",
            ):
                continue
            if t.session_cache_enabled:
                if t.name in _SKIP_DUPLICATE:
                    continue
                # Per-symbol DuckDB preload uses default column "symbol".
                # e.g. index_daily uses index_code (handled by _preload_index_daily).
                if "symbol" not in t.schema:
                    continue
                freq = "QE" if t.frequency == "quarterly" else "D"
                table_path = f"{t.storage_layer}/{t.name}"
                tables.append(
                    (
                        t.name,
                        table_path,
                        t.partition_by,
                        freq,
                        t.session_cache_flat_file,
                        t.session_cache_extra_where,
                        t.storage_layer == "event",
                    )
                )

        for name, table, date_col, freq, flat_file, extra_where, expand_sym in tables:
            try:
                df = self._engine.batch_load(
                    table=table,
                    symbols=symbols,
                    date_col=date_col,
                    date_start=lookback_start,
                    date_end=end_date,
                    freq=freq,
                    flat_file=flat_file,
                    extra_where=extra_where,
                    max_retries=2,
                    expand_symbol=True,
                )
            except Exception as e:
                logger.error("Failed to load %s: %s", table, e)
                raise RuntimeError(f"Failed to load {table}: {e}") from e

            self._raw_cache.setdefault(name, {})
            if df is not None and not df.empty:
                df = df.drop_duplicates(subset=["symbol", date_col], keep="last")
                df = df.sort_values(["symbol", date_col]).reset_index(drop=True)

                sort_val = name == "money_flow" or name == "north_holdings"
                for sym, g in df.groupby("symbol"):
                    if sort_val:
                        processed = g.sort_values(date_col).set_index(
                            pd.to_datetime(g[date_col], format="mixed")
                        )
                    else:
                        processed = g.set_index(
                            pd.to_datetime(g[date_col], format="mixed")
                        )
                    if name.startswith("financial_"):
                        processed = processed.sort_index()
                        numeric_cols = processed.select_dtypes(include="number").columns
                        if len(numeric_cols) > 0:
                            processed[numeric_cols] = processed[numeric_cols].ffill()
                        if name == "financial_balance":
                            if (
                                "total_equity" in processed.columns
                                and "total_assets" in processed.columns
                                and "total_liabilities" in processed.columns
                            ):
                                processed["total_equity"] = processed[
                                    "total_equity"
                                ].fillna(
                                    processed["total_assets"]
                                    - processed["total_liabilities"]
                                )
                    self._raw_cache[name][str(sym)] = processed
                cached_count = len(self._raw_cache[name])
            else:
                cached_count = 0

            # 对未预加载到的 symbol 填充空 DataFrame，避免后续回退到全表扫
            for sym in symbols:
                if sym not in self._raw_cache[name]:
                    self._raw_cache[name][sym] = pd.DataFrame()
            logger.info(
                "  %s cached: %d symbols (+%d empty fill)",
                name,
                cached_count,
                len(symbols) - cached_count,
            )

    def _preload_macro_data(self):
        """预加载无 symbol 列的宏数据表。

        宏数据（bond_yield/cpi/pmi/shibor 等）没有 symbol 列，
        _preload_raw_data 中因 `if "symbol" not in t.schema: continue` 跳过。
        _make_reader 也不适用（需要 symbol 参数）。

        改为在 __init__ 中一次加载，后续通过 _macro_cache 提供。
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def _load_one(name: str):
            try:
                df = getattr(self._ds, name)(
                    start_date=self._fin_lookback,
                    end_date=self._end_date,
                )
                if df is not None and not df.empty:
                    return name, df
            except Exception as e:
                logger.debug("Preload macro %s failed: %s", name, e)
            return None

        with ThreadPoolExecutor(max_workers=8) as ex:
            futures = {
                ex.submit(_load_one, name): name for name in _KNOWN_MACRO_NO_SYMBOL
            }
            for fut in as_completed(futures):
                result = fut.result()
                if result is not None:
                    name, df = result
                    self._macro_cache[name] = df

        if self._macro_cache:
            logger.info(
                "Cached macro data: %d tables (%.1f MB)",
                len(self._macro_cache),
                sum(
                    df.memory_usage(deep=True).sum() / 1024 / 1024
                    for df in self._macro_cache.values()
                ),
            )

    def _pre_normalize_financial(self):
        """Pre-normalize financial data after preload.

        Every financial factor calls _normalize_income/_balance/_cashflow
        on the same raw DataFrames.  Doing it once during session init and
        pre-populating the fin_cache eliminates per-factor DataFrame copy
        + field mapping overhead.
        """
        for table, norm_fn, norm_cache in [
            ("financial_income", _normalize_income, _norm_income_cache),
            ("financial_balance", _normalize_balance, _norm_balance_cache),
            ("financial_cashflow", _normalize_cashflow, _norm_cashflow_cache),
        ]:
            symbol_data = self._raw_cache.get(table, {})
            if not symbol_data:
                continue
            for sym, raw_df in list(symbol_data.items()):
                if raw_df is None or raw_df.empty:
                    continue
                try:
                    # Use raw_df's identity as cache key so that subsequent
                    # _normalize_income/balance/cashflow(raw_df) calls hit.
                    raw_key = ("fin", _df_key(raw_df), len(raw_df))
                    normalized = norm_fn(raw_df)
                    if not normalized.empty:
                        norm_cache[raw_key] = normalized
                except Exception:
                    pass
        logger.info("Financial data pre-normalized: income/balance/cashflow")

    # ── 首次 miss → batch 加载 ──────────────────────────────────────

    def _batch_load_table_on_miss(
        self, raw_table: str, symbol, start_date=None, end_date=None
    ):
        """首次 miss 时 batch 加载全表，避免逐 symbol 回退到 DuckDB。

        线程安全：使用 _batch_lock + threading.Event 确保只有一个线程
        执行 batch 加载，其余线程等待完成后直接从缓存读取。
        """
        # 无锁 double-check：可能在等待锁期间另一个线程已加载完成
        cache_dict = self._raw_cache.get(raw_table, {})
        cached = cache_dict.get(str(symbol).lower())
        if cached is not None:
            return _slice_by_date(cached, start_date, end_date)

        with self._batch_lock:
            # lock 内 double-check：另一个线程已加载完成
            cache_dict = self._raw_cache.get(raw_table, {})
            cached = cache_dict.get(str(symbol).lower())
            if cached is not None:
                return _slice_by_date(cached, start_date, end_date)

            load_event = self._batch_loading_events.get(raw_table)
            if load_event is None:
                # 当前线程作为 designated loader
                load_event = threading.Event()
                self._batch_loading_events[raw_table] = load_event
            elif not load_event.is_set():
                # 已有 designated loader，等待其完成
                self._batch_lock.release()
                try:
                    load_event.wait()
                finally:
                    self._batch_lock.acquire()
                cache_dict = self._raw_cache.get(raw_table, {})
                return _slice_by_date(
                    cache_dict.get(str(symbol).lower()), start_date, end_date
                )
            # else: load_event.is_set() → 已加载完成，继续执行后续读取

        # 第一个触发此路径的线程是 designated loader
        cache_dict = self._raw_cache.setdefault(raw_table, {})
        table_info = self._table_info.get(raw_table)
        if table_info is None:
            load_event.set()
            return None

        uncached = [s for s in self._symbols if s not in cache_dict]
        if not uncached:
            load_event.set()
            return _slice_by_date(
                cache_dict.get(str(symbol).lower()), start_date, end_date
            )

        logger.info(
            "Batch loading %s: %d uncached symbols (first miss: %s)",
            raw_table,
            len(uncached),
            symbol,
        )
        try:
            df = self._engine.batch_load(
                table=table_info["path"],
                symbols=uncached,
                date_col=table_info["date_col"],
                date_start=self._fin_lookback,
                date_end=self._end_date,
                freq=table_info["freq"],
                flat_file=table_info["flat_file"],
                extra_where=table_info["extra_where"],
                max_retries=2,
                expand_symbol=True,
            )

            if df is not None and not df.empty:
                df = df.drop_duplicates(
                    subset=["symbol", table_info["date_col"]], keep="last"
                )
                for sym, g in df.groupby("symbol"):
                    processed = g.set_index(
                        pd.to_datetime(g[table_info["date_col"]], format="mixed")
                    )
                    if _should_lazy_cache(processed):
                        cache_dict[str(sym).lower()] = processed

            for s in uncached:
                if s not in cache_dict:
                    cache_dict[s] = pd.DataFrame()

            logger.info(
                "Batch-loaded %s: %d/%d symbols cached",
                raw_table,
                len(uncached),
                len(self._symbols),
            )
            return _slice_by_date(
                cache_dict.get(str(symbol).lower()), start_date, end_date
            )
        finally:
            load_event.set()
            self._batch_loading_events.pop(raw_table, None)

    # ── 缓存读取 ──────────────────────────────────────────────────────

    def _try_raw_cache(self, table_name, symbol):
        cached = self._raw_cache.get(table_name, {}).get(str(symbol))
        return cached

    def get_daily(
        self,
        symbol,
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        """Alias for get_stock_daily — resolves the __getattr__ ambiguity
        that can return a function instead of a DataFrame."""
        return self.get_stock_daily(
            symbol, start_date=start_date, end_date=end_date, count=count, adjust=adjust
        )

    def get_stock_daily(
        self,
        symbol,
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        if isinstance(symbol, list):
            return {
                s: self.get_stock_daily(s, start_date, end_date, count, adjust)
                for s in symbol
            }

        sym_str = str(symbol).lower()
        cached_dict = self._daily.get(sym_str, {})
        adj_key = str(adjust).lower()
        cached = cached_dict.get(adj_key)
        if cached is None:
            cached = cached_dict.get("qfq")
        if cached is not None:
            if cached.empty:
                return cached
            if count is not None and len(cached) < count:
                return self._ds.get_stock_daily(
                    symbol,
                    start_date=start_date,
                    end_date=end_date,
                    count=count,
                    adjust=adjust,
                )
            if count is not None:
                df = cached.tail(count)
            elif start_date:
                df = cached[cached.index >= pd.Timestamp(start_date)]
            else:
                df = cached
            return df
        return self._ds.get_stock_daily(
            symbol, start_date=start_date, end_date=end_date, count=count, adjust=adjust
        )

    def get_valuation(
        self,
        symbol,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        if isinstance(symbol, list):
            return {s: self.get_valuation(s, start_date, end_date) for s in symbol}

        sym_str = str(symbol).lower()
        cached = self._valuation.get(sym_str)
        if cached is not None:
            if cached.empty:
                return cached
            if end_date and start_date:
                mask = (cached.index >= pd.Timestamp(start_date)) & (
                    cached.index <= pd.Timestamp(end_date)
                )
                df = cached[mask]
            elif end_date:
                df = cached[cached.index <= pd.Timestamp(end_date)]
            elif start_date:
                df = cached[cached.index >= pd.Timestamp(start_date)]
            else:
                df = cached
            return df
        return self._ds.get_valuation(symbol, start_date=start_date, end_date=end_date)

    def get_index_daily(self, symbol, start_date=None, end_date=None, count=None):
        sym_str = str(symbol).lower()
        cached = self._index_daily.get(sym_str)
        if cached is not None:
            if count is not None and len(cached) < count:
                return self._ds.get_index_daily(
                    symbol,
                    start_date=start_date,
                    end_date=end_date,
                    count=count,
                )
            if end_date and start_date:
                mask = (cached.index >= pd.Timestamp(start_date)) & (
                    cached.index <= pd.Timestamp(end_date)
                )
                df = cached[mask]
            elif end_date:
                df = cached[cached.index <= pd.Timestamp(end_date)]
            elif start_date:
                df = cached[cached.index >= pd.Timestamp(start_date)]
            else:
                df = cached
            return df
        return self._ds.get_index_daily(
            symbol, start_date=start_date, end_date=end_date, count=count
        )

    # ── raw 数据缓存读取 ─────────────────────────────────────────────

    def _process_financial_cache_hit(
        self,
        df,
        table,
        symbol_key,
        period,
        columns=None,
    ):
        """处理 get_financial 缓存命中后的 TTM / 列选择逻辑。"""
        if df.empty:
            return df if columns is None else pd.DataFrame(columns=columns)

        if period == "ttm":
            cache_key = f"{table}_{symbol_key}"
            ttm_cached = self._ttm_cache.get(cache_key)
            if ttm_cached is not None:
                return ttm_cached[columns] if columns else ttm_cached
            df = df.copy()
            flow_cols = {
                "revenue",
                "net_profit",
                "operating_profit",
                "gross_profit",
                "operating_revenue",
                "total_profit",
                "net_profit_parent",
                "operating_cost",
                "sell_expense",
                "admin_expense",
                "finance_expense",
                "cash_from_sale",
                "cash_from_operate",
                "invest_loss",
                "financing_cash",
            }
            for col in df.columns:
                if col in flow_cols:
                    df[col] = df[col].rolling(4, min_periods=4).sum()
            self._ttm_cache[cache_key] = df
            return df[columns] if columns else df
        if columns:
            cols = [c for c in columns if c in df.columns]
            return df[cols]
        return df

    def _batch_load_financial_table(self, raw_table, symbol_key):
        """批量加载单张财务表（首次 miss 时触发）。"""
        # 无锁 double-check：可能在等待锁期间另一个线程已加载完成
        cache_dict = self._raw_cache.get(raw_table, {})
        cached = cache_dict.get(symbol_key)
        if cached is not None:
            return cached

        with self._batch_lock:
            # lock 内 double-check：另一个线程已加载完成
            cache_dict = self._raw_cache.get(raw_table, {})
            cached = cache_dict.get(symbol_key)
            if cached is not None:
                return cached

            load_event = self._batch_loading_events.get(raw_table)
            if load_event is None:
                load_event = threading.Event()
                self._batch_loading_events[raw_table] = load_event
            elif not load_event.is_set():
                # 已有 designated loader，等待其完成
                self._batch_lock.release()
                try:
                    load_event.wait()
                finally:
                    self._batch_lock.acquire()
                return self._raw_cache.get(raw_table, {}).get(symbol_key)
            # else: load_event.is_set() → 已加载完成，继续执行后续读取

        cache_dict = self._raw_cache.setdefault(raw_table, {})
        table_info = self._table_info.get(raw_table)
        if table_info is None:
            load_event.set()
            return None

        uncached = [s for s in self._symbols if s not in cache_dict]
        if not uncached:
            load_event.set()
            return cache_dict.get(symbol_key)

        logger.info(
            "Batch loading financial %s: %d uncached symbols",
            raw_table,
            len(uncached),
        )
        try:
            df = self._engine.batch_load(
                table=table_info["path"],
                symbols=uncached,
                date_col=table_info["date_col"],
                date_start=self._fin_lookback,
                date_end=self._end_date,
                freq=table_info["freq"],
                flat_file=table_info["flat_file"],
                extra_where=table_info["extra_where"],
                max_retries=2,
                expand_symbol=True,
            )

            if df is not None and not df.empty:
                df = df.drop_duplicates(
                    subset=["symbol", table_info["date_col"]], keep="last"
                )
                for sym, g in df.groupby("symbol"):
                    processed = g.sort_values(table_info["date_col"]).set_index(
                        pd.to_datetime(g[table_info["date_col"]], format="mixed")
                    )
                    numeric_cols = processed.select_dtypes(include="number").columns
                    if len(numeric_cols) > 0:
                        processed[numeric_cols] = processed[numeric_cols].ffill()
                    if _should_lazy_cache(processed):
                        cache_dict[str(sym).lower()] = processed

            for s in uncached:
                if s not in cache_dict:
                    cache_dict[s] = pd.DataFrame()

            logger.info("Batch-loaded %s: %d symbols", raw_table, len(uncached))
            return cache_dict.get(symbol_key)
        finally:
            load_event.set()
            self._batch_loading_events.pop(raw_table, None)

    def get_financial(self, symbol, table=None, period="quarterly", columns=None):
        symbol_key = str(symbol).lower()
        raw_table_map = {
            "income": "financial_income",
            "balance": "financial_balance",
            "cashflow": "financial_cashflow",
        }
        raw_table = raw_table_map.get(table)

        if raw_table:
            cached = self._raw_cache.get(raw_table, {}).get(symbol_key)
            if cached is not None:
                self._cache_stats["financial"]["hit"] += 1
                return self._process_financial_cache_hit(
                    cached, table, symbol_key, period, columns
                )

        # 首次 miss → batch 加载全表
        if raw_table:
            self._cache_stats["financial"]["miss"] += 1
            batch_cached = self._batch_load_financial_table(raw_table, symbol_key)
            if batch_cached is not None and not batch_cached.empty:
                self._cache_stats["financial"]["hit"] += 1
                return self._process_financial_cache_hit(
                    batch_cached, table, symbol_key, period, columns
                )

        self._cache_stats["financial"]["miss"] += 1
        result = self._ds.get_financial(symbol, table=table, period=period)
        if raw_table and result is not None:
            if _should_lazy_cache(result):
                self._raw_cache.setdefault(raw_table, {})[symbol_key] = result
        return result

    def get_stock_industry(self, symbol):
        sym_str = str(symbol).lower()
        cached = self._industry.get(sym_str)
        if cached is not None:
            self._cache_stats["industry"]["hit"] += 1
            return cached
        self._cache_stats["industry"]["miss"] += 1
        result = self._ds.get_stock_industry(symbol)
        if result is not None:
            self._industry[sym_str] = result
        return result

    # ── 其余方法透传 ──────────────────────────────────────────────────

    def __getattr__(self, name):
        _map = self.__dict__.get("_raw_method_map")
        raw_table = _map.get(name) if _map else None
        if raw_table:
            _empty = self.__dict__.get("_empty_tables")

            def _reader(symbol=None, start_date=None, end_date=None, **kwargs):
                if _empty and raw_table in _empty:
                    self._cache_stats[raw_table]["hit"] += 1
                    return pd.DataFrame()
                if symbol:
                    sym_str = str(symbol).lower()
                    cache_dict = self._raw_cache.get(raw_table)
                    if cache_dict is not None:
                        cached = cache_dict.get(sym_str)
                        if cached is None and "." in sym_str:
                            cached = cache_dict.get(sym_str.split(".")[0])
                        if cached is not None:
                            self._cache_stats[raw_table]["hit"] += 1
                            if cached.empty:
                                return cached
                            return _slice_by_date(cached, start_date, end_date)

                    self._cache_stats[raw_table]["miss"] += 1
                    # 首次 miss → batch 加载全表
                    batch_result = self._batch_load_table_on_miss(
                        raw_table, symbol, start_date, end_date
                    )
                    if batch_result is not None:
                        self._cache_stats[raw_table]["hit"] += 1
                        return batch_result

                result = (
                    getattr(self._ds, name)(
                        symbol, start_date=start_date, end_date=end_date, **kwargs
                    )
                    if symbol is not None
                    else getattr(self._ds, name)(
                        start_date=start_date, end_date=end_date, **kwargs
                    )
                )
                # 自适应懒缓存：大结果不写回，避免内存泄漏
                if symbol and cache_dict is not None:
                    if _should_lazy_cache(result):
                        cache_dict[sym_str] = result
                return result

            return _reader

        if name in _KNOWN_MACRO_NO_SYMBOL:

            def _macro_reader(start_date=None, end_date=None, **kwargs):
                df = self._macro_cache.get(name)
                if df is not None:
                    result = df
                    if end_date:
                        if isinstance(result.index, pd.DatetimeIndex):
                            result = result[result.index <= pd.Timestamp(end_date)]
                        elif "date" in result.columns:
                            result = result[result["date"] <= pd.Timestamp(end_date)]
                    if start_date:
                        if isinstance(result.index, pd.DatetimeIndex):
                            result = result[result.index >= pd.Timestamp(start_date)]
                        elif "date" in result.columns:
                            result = result[result["date"] >= pd.Timestamp(start_date)]
                    return result
                result = getattr(self._ds, name)(
                    start_date=start_date, end_date=end_date, **kwargs
                )
                if result is not None and not result.empty:
                    self._macro_cache[name] = result
                return result

            return _macro_reader

        try:
            return getattr(self._ds, name)
        except AttributeError:
            logger.warning(
                "Accessing unknown attribute '%s' on session cache, returning empty",
                name,
            )

            def _empty(*args, **kwargs):
                return pd.DataFrame()

            return _empty
