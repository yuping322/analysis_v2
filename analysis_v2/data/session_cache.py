"""因子计算会话缓存层

在 compute_factors() 开始前一次性预加载行情+估值数据到内存，
所有因子共用同一份数据，将 520 万次 Parquet IO 降为个位数。

使用方法:
    from analysis_v2.data.session_cache import SessionDataSource
    base_ds = DataSourceContext.get_data_source()
    ds = SessionDataSource(base_ds, symbols, end_date="2024-06-03")
    DataSourceContext.set_data_source(ds)
    # ... 执行计算 ...
    DataSourceContext.set_data_source(base_ds)
"""

import logging
from typing import Dict, List, Optional

import duckdb
import pandas as pd

from ..core.config import CACHE_DIR

logger = logging.getLogger(__name__)

DAILY_COLS = ["symbol", "date", "open", "high", "low", "close", "volume", "amount"]
VALUATION_COLS = [
    "symbol", "date",
    "pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio",
    "market_cap", "circulating_market_cap",
]

# 预加载的最大历史天数（覆盖最长 lookback 因子 550 天 + 余量）
MAX_DAILY_LOOKBACK = 600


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
        symbols: List[str],
        end_date: str,
        max_daily_count: int = MAX_DAILY_LOOKBACK,
    ):
        self._ds = base_ds
        self._daily: Dict[str, pd.DataFrame] = {}
        self._valuation: Dict[str, pd.DataFrame] = {}
        self._end_date = end_date

        if hasattr(base_ds, "_manager") and hasattr(base_ds._manager, "base_dir"):
            self._base_dir = str(base_ds._manager.base_dir)
        else:
            self._base_dir = str(CACHE_DIR / "market_data")

        lookback_start = (
            pd.Timestamp(end_date) - pd.DateOffset(years=3)
        ).strftime("%Y-%m-%d")

        self._preload_daily(symbols, lookback_start, end_date, max_daily_count)
        self._preload_valuation(symbols, lookback_start, end_date)

    # ── 预加载 ────────────────────────────────────────────────────────

    @staticmethod
    def _symbol_filter(symbols: List[str]) -> str:
        return ", ".join(f"'{s.replace(chr(39), chr(39)+chr(39))}'" for s in symbols)

    def _preload_daily(self, symbols, lookback_start, end_date, max_count):
        base = f"{self._base_dir}/daily/stock_daily"
        if not self._path_exists(base):
            return

        import glob as _glob
        all_files = sorted(_glob.glob(f"{base}/**/*.parquet", recursive=True))
        all_files = [f for f in all_files if "part_remaining" not in f]
        if not all_files:
            logger.warning("No stock_daily parquet files found")
            return

        sym_filter = self._symbol_filter(symbols)
        con = duckdb.connect()
        try:
            cols = ", ".join(DAILY_COLS)
            paths = ", ".join(f"'{p}'" for p in all_files)
            sql = f"""SELECT {cols} FROM read_parquet([{paths}], hive_partitioning=true)
                       WHERE date >= '{lookback_start}' AND date <= '{end_date}'
                         AND symbol IN ({sym_filter})
                       ORDER BY symbol, date"""
            df = con.execute(sql).fetchdf()
        except Exception as e:
            logger.error("Session preload stock_daily failed: %s", e)
            return
        finally:
            con.close()

        if df.empty:
            logger.warning("stock_daily empty for %s ~ %s", lookback_start, end_date)
            return

        for sym, group in df.groupby("symbol", sort=False):
            group = group.reset_index(drop=True)
            if max_count and len(group) > max_count:
                group = group.tail(max_count)
            group.index = pd.to_datetime(group["date"])
            group.index.name = None
            self._daily[str(sym)] = group

        logger.info(
            "Cached stock_daily: %d symbols, %d dates (%d rows, %.1f MB)",
            len(self._daily), df["date"].nunique(), len(df),
            df.memory_usage(deep=True).sum() / 1024 / 1024,
        )

    def _preload_valuation(self, symbols, lookback_start, end_date):
        base = f"{self._base_dir}/daily/stock_valuation"
        if not self._path_exists(base):
            return

        import glob as _glob
        all_files = sorted(_glob.glob(f"{base}/**/*.parquet", recursive=True))
        all_files = [f for f in all_files if "part_remaining" not in f]
        if not all_files:
            logger.warning("No stock_valuation parquet files found")
            return

        sym_filter = self._symbol_filter(symbols)
        con = duckdb.connect()
        try:
            cols = ", ".join(VALUATION_COLS)
            paths = ", ".join(f"'{p}'" for p in all_files)
            sql = f"""SELECT {cols} FROM read_parquet([{paths}], hive_partitioning=true, union_by_name=true)
                       WHERE date >= '{lookback_start}' AND date <= '{end_date}'
                         AND symbol IN ({sym_filter})
                       ORDER BY symbol, date"""
            df = con.execute(sql).fetchdf()
        except Exception as e:
            logger.error("Session preload stock_valuation failed: %s", e)
            return
        finally:
            con.close()

        if df.empty:
            return

        for sym, group in df.groupby("symbol", sort=False):
            group = group.reset_index(drop=True)
            group = group.drop_duplicates(subset="date", keep="last")
            group.index = pd.to_datetime(group["date"])
            group.index.name = None
            self._valuation[str(sym)] = group

        logger.info(
            "Cached stock_valuation: %d symbols (%d rows, %.1f MB)",
            len(self._valuation), len(df),
            df.memory_usage(deep=True).sum() / 1024 / 1024,
        )

    # ── 缓存读取 ──────────────────────────────────────────────────────

    def get_stock_daily(
        self,
        symbol,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        count: Optional[int] = None,
        adjust: str = "qfq",
    ) -> pd.DataFrame:
        if isinstance(symbol, list):
            return {s: self.get_stock_daily(s, start_date, end_date, count, adjust)
                    for s in symbol}

        sym_str = str(symbol)
        cached = self._daily.get(sym_str)
        if cached is not None:
            df = cached.copy()
            if count is not None and len(df) > count:
                df = df.tail(count)
            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            return df
        return self._ds.get_stock_daily(symbol, start_date, end_date, count, adjust)

    def get_valuation(
        self,
        symbol,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        if isinstance(symbol, list):
            return {s: self.get_valuation(s, start_date, end_date) for s in symbol}

        sym_str = str(symbol)
        cached = self._valuation.get(sym_str)
        if cached is not None:
            df = cached.copy()
            if end_date:
                df = df[df.index <= pd.Timestamp(end_date)]
            if start_date:
                df = df[df.index >= pd.Timestamp(start_date)]
            return df
        return self._ds.get_valuation(symbol, start_date, end_date)

    def get_stock_industry(self, symbol: str) -> dict:
        """get_stock_industry 返回 dict，不缓存"""
        return self._ds.get_stock_industry(symbol)

    # ── 其余方法透传 ──────────────────────────────────────────────────

    def __getattr__(self, name):
        return getattr(self._ds, name)

    @staticmethod
    def _path_exists(base: str) -> bool:
        from pathlib import Path
        p = Path(base)
        if not p.exists():
            logger.debug("Data path not found: %s", base)
            return False
        return True
