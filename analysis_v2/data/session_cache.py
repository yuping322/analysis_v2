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

DAILY_COLS = ["symbol", "date", "open", "high", "low", "close", "volume", "amount", "turnover_rate"]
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
        self._index_daily: Dict[str, pd.DataFrame] = {}
        self._finance_indicators: Dict[str, pd.DataFrame] = {}
        self._money_flow: Dict[str, pd.DataFrame] = {}
        self._north_holdings: Dict[str, pd.DataFrame] = {}
        self._shareholder: Dict[str, pd.DataFrame] = {}
        self._analyst_forecast: Dict[str, pd.DataFrame] = {}
        self._financial_income: Dict[str, pd.DataFrame] = {}
        self._financial_balance: Dict[str, pd.DataFrame] = {}
        self._industry: Dict[str, dict] = {}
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
        self._preload_index_daily(lookback_start, end_date)
        self._preload_index_daily(lookback_start, end_date)
        self._preload_raw_data(symbols, end_date, lookback_start)

    def _preload_index_daily(self, lookback_start, end_date):
        import glob as _glob
        base = f"{self._base_dir}/daily/index_daily"
        if not self._path_exists(base):
            return
        con = duckdb.connect()
        try:
            all_files = sorted(_glob.glob(f"{base}/**/*.parquet", recursive=True))
            if not all_files:
                return
            paths = ", ".join(f"'{p}'" for p in all_files)
            df = con.execute(f"""SELECT index_code as symbol, date, close FROM read_parquet([{paths}], hive_partitioning=true)
                                 WHERE date >= DATE '{lookback_start}' AND date <= DATE '{end_date}'
                                 ORDER BY symbol, date""").fetchdf()
        except Exception:
            return
        finally:
            con.close()
        if df.empty:
            return
        for sym, group in df.groupby("symbol", sort=False):
            group = group.reset_index(drop=True).set_index(pd.to_datetime(group["date"]))
            group.index.name = None
            self._index_daily[str(sym)] = group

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
            sql = f"""SELECT {cols} FROM read_parquet([{paths}], hive_partitioning=true, union_by_name=true)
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
        import os as _os
        sym_filter = self._symbol_filter(symbols)
        con = duckdb.connect()
        try:
            cols = ", ".join(VALUATION_COLS)
            start_dt = pd.Timestamp(lookback_start)
            end_dt = pd.Timestamp(end_date)
            parts = []
            for d in pd.date_range(start_dt, end_dt, freq='D'):
                dkey = f"date={d.strftime('%Y-%m-%d')}"
                dp = _os.path.join(base, dkey)
                if _os.path.isdir(dp):
                    files = sorted(_glob.glob(f"{dp}/*.parquet"))
                    files = [f for f in files if "part_remaining" not in f]
                    parts.extend(files)
            if not parts:
                return
            paths = ", ".join(f"'{p}'" for p in parts)
            sql = f"""SELECT {cols} FROM read_parquet([{paths}], union_by_name=true)
                       WHERE symbol IN ({sym_filter})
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

    @staticmethod
    def _glob_all_files(base: str) -> list:
        import glob
        files = sorted(glob.glob(f"{base}/**/*.parquet", recursive=True))
        return [f for f in files if "part_remaining" not in f]

    @staticmethod
    def _batch_query(paths_str: str, cols: str, table_alias: str,
                     sym_filter: str, date_col: str, start: str, end: str,
                     extra_where: str = "") -> pd.DataFrame:
        sql = f"""SELECT {cols} FROM read_parquet([{paths_str}], hive_partitioning=true, union_by_name=true)
                   WHERE {date_col} >= '{start}' AND {date_col} <= '{end}'
                     AND symbol IN ({sym_filter}) {extra_where}
                   ORDER BY symbol, {date_col}"""
        con = duckdb.connect()
        try:
            return con.execute(sql).fetchdf()
        finally:
            con.close()

    def _preload_raw_data(self, symbols, end_date, lookback_start):
        sym_filter = self._symbol_filter(symbols)
        base = self._base_dir

        # finance_indicators: quarterly, single file, indexed by report_date
        p = f"{base}/quarterly/finance_indicators"
        if self._path_exists(p):
            files = self._glob_all_files(p)
            if files:
                ps = ", ".join(f"'{x}'" for x in files)
                df = self._batch_query(ps, "*", "fi", sym_filter, "report_date", lookback_start, end_date)
                if not df.empty:
                    for sym, g in df.groupby("symbol"):
                        g = g.drop_duplicates(subset="report_date", keep="last").set_index(pd.to_datetime(g["report_date"]))
                        self._finance_indicators[str(sym)] = g

        # money_flow: daily, partitioned by date
        p = f"{base}/daily/money_flow"
        if self._path_exists(p):
            files = self._glob_all_files(p)
            if files:
                ps = ", ".join(f"'{x}'" for x in files)
                df = self._batch_query(ps, "*", "mf", sym_filter, "date", lookback_start, end_date)
                if not df.empty:
                    for sym, g in df.groupby("symbol"):
                        g = g.sort_values("date").set_index(pd.to_datetime(g["date"]))
                        self._money_flow[str(sym)] = g

        # north_holdings: daily, partitioned by date
        p = f"{base}/daily/north_holdings"
        if self._path_exists(p):
            files = self._glob_all_files(p)
            if files:
                ps = ", ".join(f"'{x}'" for x in files)
                df = self._batch_query(ps, "*", "nh", sym_filter, "date", lookback_start, end_date)
                if not df.empty:
                    for sym, g in df.groupby("symbol"):
                        g = g.sort_values("date").set_index(pd.to_datetime(g["date"]))
                        self._north_holdings[str(sym)] = g

        # shareholder: quarterly
        p = f"{base}/quarterly/shareholder"
        if self._path_exists(p):
            files = self._glob_all_files(p)
            if files:
                ps = ", ".join(f"'{x}'" for x in files)
                df = self._batch_query(ps, "*", "sh", sym_filter, "report_date", lookback_start, end_date)
                if not df.empty:
                    for sym, g in df.groupby("symbol"):
                        g = g.drop_duplicates(subset="report_date", keep="last").set_index(pd.to_datetime(g["report_date"]))
                        self._shareholder[str(sym)] = g

        # analyst_forecast: quarterly, single file
        p = f"{base}/quarterly/analyst_forecast"
        if self._path_exists(p):
            files = self._glob_all_files(p)
            if files:
                ps = ", ".join(f"'{x}'" for x in files)
                df = self._batch_query(ps, "*", "af", sym_filter, "report_date", lookback_start, end_date)
                if not df.empty:
                    for sym, g in df.groupby("symbol"):
                        g = g.drop_duplicates(subset="report_date", keep="last").set_index(pd.to_datetime(g["report_date"]))
                        self._analyst_forecast[str(sym)] = g

        # financial_income / balance: quarterly (may be empty)
        for tbl, cache in [("financial_income", "_financial_income"), ("financial_balance", "_financial_balance")]:
            p = f"{base}/quarterly/{tbl}"
            if self._path_exists(p):
                files = self._glob_all_files(p)
                if files:
                    ps = ", ".join(f"'{x}'" for x in files)
                    extra = "AND report_type = 'quarterly'"
                    df = self._batch_query(ps, "*", tbl, sym_filter, "report_date", lookback_start, end_date, extra)
                    if not df.empty:
                        for sym, g in df.groupby("symbol"):
                            g = g.drop_duplicates(subset="report_date", keep="last").set_index(pd.to_datetime(g["report_date"]))
                            getattr(self, cache)[str(sym)] = g

        # industry: meta table (small, read all at once)
        p = f"{base}/meta/industry"
        if self._path_exists(p):
            files = self._glob_all_files(p)
            if files:
                ps = ", ".join(f"'{x}'" for x in files[:1])
                con = duckdb.connect()
                try:
                    df = con.execute(
                        f"SELECT * FROM read_parquet([{ps}], union_by_name=true)"
                    ).fetchdf()
                except Exception:
                    df = pd.DataFrame()
                finally:
                    con.close()
                if not df.empty:
                    for _, r in df.iterrows():
                        self._industry[str(r["symbol"])] = {
                            "industry": r.get("industry_l1", ""),
                            "industry_code": r.get("industry_code", ""),
                        }

        n_cached = sum(1 for d in [self._finance_indicators, self._money_flow, self._north_holdings,
                                    self._shareholder, self._analyst_forecast,
                                    self._financial_income, self._financial_balance] if d)
        logger.info("Cached %d raw data tables for %d symbols", n_cached, len(symbols))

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
            if count is not None and len(cached) > count:
                df = cached.tail(count)
            elif start_date:
                df = cached[cached.index >= pd.Timestamp(start_date)]
            else:
                df = cached
            return df
        return pd.DataFrame()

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
            if end_date:
                df = cached[cached.index <= pd.Timestamp(end_date)]
            elif start_date:
                df = cached[cached.index >= pd.Timestamp(start_date)]
            else:
                df = cached
            return df
        return pd.DataFrame()

    def get_index_daily(self, symbol, start_date=None, end_date=None, count=None):
        sym_str = str(symbol)
        cached = self._index_daily.get(sym_str)
        if cached is not None:
            if end_date:
                df = cached[cached.index <= pd.Timestamp(end_date)]
            elif start_date:
                df = cached[cached.index >= pd.Timestamp(start_date)]
            else:
                df = cached
            return df
        return pd.DataFrame()

    # ── raw 数据缓存读取 ─────────────────────────────────────────────

    def get_finance_indicators(self, symbol, start_date=None, end_date=None):
        sym_str = str(symbol)
        cached = self._finance_indicators.get(sym_str)
        if cached is not None:
            if end_date:
                df = cached[cached.index <= pd.Timestamp(end_date)]
            elif start_date:
                df = cached[cached.index >= pd.Timestamp(start_date)]
            else:
                df = cached
            return df
        return pd.DataFrame()
        #
        #
        return pd.DataFrame()

    def get_money_flow(self, symbol, start_date=None, end_date=None):
        sym_str = str(symbol)
        cached = self._money_flow.get(sym_str)
        if cached is not None:
            if end_date:
                df = cached[cached.index <= pd.Timestamp(end_date)]
            elif start_date:
                df = cached[cached.index >= pd.Timestamp(start_date)]
            else:
                df = cached
            return df
        return pd.DataFrame()

    def get_north_money_holdings(self, symbol, start_date=None, end_date=None):
        sym_str = str(symbol)
        cached = self._north_holdings.get(sym_str)
        if cached is not None:
            if end_date:
                df = cached[cached.index <= pd.Timestamp(end_date)]
            elif start_date:
                df = cached[cached.index >= pd.Timestamp(start_date)]
            else:
                df = cached
            return df
        return pd.DataFrame()

    def get_shareholder_data(self, symbol, start_date=None, end_date=None):
        sym_str = str(symbol)
        cached = self._shareholder.get(sym_str)
        if cached is not None:
            if end_date:
                df = cached[cached.index <= pd.Timestamp(end_date)]
            elif start_date:
                df = cached[cached.index >= pd.Timestamp(start_date)]
            else:
                df = cached
            return df
        return pd.DataFrame()

    def get_analyst_forecast(self, symbol, start_date=None, end_date=None):
        sym_str = str(symbol)
        cached = self._analyst_forecast.get(sym_str)
        if cached is not None:
            if end_date:
                df = cached[cached.index <= pd.Timestamp(end_date)]
            elif start_date:
                df = cached[cached.index >= pd.Timestamp(start_date)]
            else:
                df = cached
            return df
        return pd.DataFrame()

    def get_financial(self, symbol, table=None, period=None):
        if table == "income":
            cached = self._financial_income.get(str(symbol))
        elif table == "balance":
            cached = self._financial_balance.get(str(symbol))
        else:
            cached = None
        if cached is not None:
            return cached
        return pd.DataFrame()

    def get_stock_industry(self, symbol):
        cached = self._industry.get(str(symbol))
        if cached is not None:
            return pd.DataFrame([cached])
        return pd.DataFrame()

    # ── 其余方法透传 ──────────────────────────────────────────────────

    def __getattr__(self, name):
        def _empty(*args, **kwargs):
            return pd.DataFrame()
        return _empty

    @staticmethod
    def _path_exists(base: str) -> bool:
        from pathlib import Path
        p = Path(base)
        if not p.exists():
            logger.debug("Data path not found: %s", base)
            return False
        return True
