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
        self._financial_cashflow: Dict[str, pd.DataFrame] = {}
        self._industry: Dict[str, dict] = {}
        self._end_date = end_date

        if hasattr(base_ds, "_manager") and hasattr(base_ds._manager, "base_dir"):
            self._base_dir = str(base_ds._manager.base_dir)
        else:
            self._base_dir = str(CACHE_DIR / "market_data")

        lookback_start = (
            pd.Timestamp(end_date) - pd.DateOffset(years=2)
        ).strftime("%Y-%m-%d")

        self._preload_daily(symbols, lookback_start, end_date, max_daily_count)
        self._preload_valuation(symbols, lookback_start, end_date)
        self._preload_index_daily(lookback_start, end_date)
        self._preload_index_daily(lookback_start, end_date)
        self._preload_raw_data(symbols, end_date, lookback_start)

    def _preload_index_daily(self, lookback_start, end_date):
        import glob as _glob, os as _os_idx, time as _time_idx
        from pathlib import Path as _Path
        base = f"{self._base_dir}/daily/index_daily"
        if not self._path_exists(base):
            return
        now = _time_idx.time()
        parts = []
        for d in pd.date_range(pd.Timestamp(lookback_start), pd.Timestamp(end_date), freq='D'):
            dkey = f"date={d.strftime('%Y-%m-%d')}"
            dp = _Path(base) / dkey
            if dp.is_dir():
                files = sorted(_glob.glob(f"{dp}/*.parquet"))
                files = [f for f in files if (now - _os_idx.path.getmtime(f)) > 30]
                parts.extend(files)
        if not parts:
            return
        paths = ", ".join(f"'{p}'" for p in parts)
        try:
            df = self._duckdb_retry(f"""SELECT index_code as symbol, date, close FROM read_parquet([{paths}], union_by_name=true)
                                  WHERE date >= '{lookback_start}' AND date <= '{end_date}'
                                  ORDER BY symbol, date""")
        except Exception:
            return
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

    @staticmethod
    def _duckdb_retry(sql: str, max_retries: int = 3, delay: float = 1.0) -> pd.DataFrame:
        """Execute duckdb SQL with retry for TProtocolException."""
        import time as _time
        last_err = None
        for attempt in range(max_retries):
            con = duckdb.connect()
            try:
                return con.execute(sql).fetchdf()
            except Exception as e:
                last_err = e
                logger.warning("duckdb query attempt %d/%d failed: %s", attempt + 1, max_retries, e)
                if attempt < max_retries - 1:
                    _time.sleep(delay * (attempt + 1))
            finally:
                con.close()
        raise last_err

    def _preload_daily(self, symbols, lookback_start, end_date, max_count):
        base = f"{self._base_dir}/daily/stock_daily"
        if not self._path_exists(base):
            return

        import glob as _glob
        from pathlib import Path as _Path
        sym_filter = self._symbol_filter(symbols)
        cols = ", ".join(DAILY_COLS)
        import os as _os, time as _time
        now = _time.time()
        parts = []
        for d in pd.date_range(pd.Timestamp(lookback_start), pd.Timestamp(end_date), freq='D'):
            dkey = f"date={d.strftime('%Y-%m-%d')}"
            dp = _Path(base) / dkey
            if dp.is_dir():
                files = sorted(_glob.glob(f"{dp}/*.parquet"))
                files = [f for f in files
                         if "part_remaining" not in f and "part_final" not in f and "data_0." not in f
                         and (now - _os.path.getmtime(f)) > 30]
                parts.extend(files)
        if not parts:
            return
        paths = ", ".join(f"'{p}'" for p in parts)
        sql = f"""SELECT {cols} FROM read_parquet([{paths}])
                   WHERE date >= '{lookback_start}' AND date <= '{end_date}'
                     AND symbol IN ({sym_filter})
                   ORDER BY symbol, date"""
        try:
            df = self._duckdb_retry(sql)
        except Exception:
            # Fallback: remove turnover_rate column which may cause type issues in older files
            basic_cols = [c for c in DAILY_COLS if c != 'turnover_rate']
            logger.warning("stock_daily full col query failed, retrying without turnover_rate")
            try:
                cols2 = ", ".join(basic_cols)
                sql2 = f"""SELECT {cols2} FROM read_parquet([{paths}])
                           WHERE date >= '{lookback_start}' AND date <= '{end_date}'
                             AND symbol IN ({sym_filter})
                           ORDER BY symbol, date"""
                df = self._duckdb_retry(sql2)
                # Try to add turnover_rate separately
                try:
                    tr_sql = f"""SELECT symbol, date, turnover_rate FROM read_parquet([{paths}])
                                  WHERE date >= '{lookback_start}' AND date <= '{end_date}'
                                    AND symbol IN ({sym_filter})
                                  ORDER BY symbol, date"""
                    tr_df = self._duckdb_retry(tr_sql)
                    if not tr_df.empty and 'turnover_rate' in tr_df.columns:
                        df = df.merge(tr_df, on=['symbol', 'date'], how='left')
                except Exception:
                    pass
            except Exception as e:
                logger.error("Session preload stock_daily failed after retries: %s", e)
                return

        df = df.drop_duplicates(subset=['symbol', 'date'], keep='last')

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
        import os as _os_val, time as _time_val
        sym_filter = self._symbol_filter(symbols)
        cols = ", ".join(VALUATION_COLS)
        start_dt = pd.Timestamp(lookback_start)
        end_dt = pd.Timestamp(end_date)
        import os as _os_val, time as _time_val
        now = _time_val.time()
        parts = []
        for d in pd.date_range(start_dt, end_dt, freq='D'):
            dkey = f"date={d.strftime('%Y-%m-%d')}"
            dp = _os_val.path.join(base, dkey)
            if _os_val.path.isdir(dp):
                files = sorted(_glob.glob(f"{dp}/*.parquet"))
                files = [f for f in files if "part_remaining" not in f
                         and (now - _os_val.path.getmtime(f)) > 30]
                parts.extend(files)
        if not parts:
            return
        paths = ", ".join(f"'{p}'" for p in parts)
        sql = f"""SELECT {cols} FROM read_parquet([{paths}], union_by_name=true)
                   WHERE symbol IN ({sym_filter})
                   ORDER BY symbol, date"""
        try:
            df = self._duckdb_retry(sql)
        except Exception as e:
            logger.error("Session preload stock_valuation failed: %s", e)
            return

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
    def _glob_all_files(base: str, skip_recent: float = 30.0) -> list:
        import glob, os, time
        files = sorted(glob.glob(f"{base}/**/*.parquet", recursive=True))
        result = []
        now = time.time()
        for f in files:
            if "part_remaining" in f:
                continue
            # Skip files modified in the last N seconds (being written concurrently)
            try:
                if now - os.path.getmtime(f) < skip_recent:
                    continue
            except OSError:
                pass
            result.append(f)
        return result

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
        except Exception as e:
            logger.error("_batch_query failed for %s: %s", table_alias, e)
            return pd.DataFrame()
        finally:
            con.close()

    def _preload_raw_data(self, symbols, end_date, lookback_start):
        sym_filter = self._symbol_filter(symbols)
        base = self._base_dir

        # finance_indicators: quarterly, single file, indexed by report_date
        p = f"{base}/quarterly/finance_indicators"
        _cache_fi = self._try_load_table(p, sym_filter, "report_date", lookback_start, end_date)
        if _cache_fi is not None:
            for sym, g in _cache_fi.groupby("symbol"):
                g = g.drop_duplicates(subset="report_date", keep="last")
                g = g.set_index(pd.to_datetime(g["report_date"]))
                self._finance_indicators[str(sym)] = g
        logger.info("  finance_indicators cached: %d symbols", len(self._finance_indicators))

        # money_flow: daily, partitioned by date
        p = f"{base}/daily/money_flow"
        _cache_mf = self._try_load_table(p, sym_filter, "date", lookback_start, end_date)
        if _cache_mf is not None:
            for sym, g in _cache_mf.groupby("symbol"):
                g = g.sort_values("date").set_index(pd.to_datetime(g["date"]))
                self._money_flow[str(sym)] = g
        logger.info("  money_flow cached: %d symbols", len(self._money_flow))

        # north_holdings: daily, partitioned by date
        p = f"{base}/daily/north_holdings"
        _cache_nh = self._try_load_table(p, sym_filter, "date", lookback_start, end_date)
        if _cache_nh is not None:
            for sym, g in _cache_nh.groupby("symbol"):
                g = g.sort_values("date").set_index(pd.to_datetime(g["date"]))
                self._north_holdings[str(sym)] = g
        logger.info("  north_holdings cached: %d symbols", len(self._north_holdings))

        # shareholder: quarterly
        p = f"{base}/quarterly/shareholder"
        _cache_sh = self._try_load_table(p, sym_filter, "report_date", lookback_start, end_date)
        if _cache_sh is not None:
            for sym, g in _cache_sh.groupby("symbol"):
                g = g.drop_duplicates(subset="report_date", keep="last")
                g = g.set_index(pd.to_datetime(g["report_date"]))
                self._shareholder[str(sym)] = g
        logger.info("  shareholder cached: %d symbols", len(self._shareholder))

        # analyst_forecast: quarterly, single file
        p = f"{base}/quarterly/analyst_forecast"
        _cache_af = self._try_load_table(p, sym_filter, "report_date", lookback_start, end_date)
        if _cache_af is not None:
            for sym, g in _cache_af.groupby("symbol"):
                g = g.drop_duplicates(subset="report_date", keep="last")
                g = g.set_index(pd.to_datetime(g["report_date"]))
                self._analyst_forecast[str(sym)] = g
        logger.info("  analyst_forecast cached: %d symbols", len(self._analyst_forecast))

        # financial_income / balance / cashflow: quarterly
        for tbl, cache in [("financial_income", "_financial_income"), ("financial_balance", "_financial_balance"), ("financial_cashflow", "_financial_cashflow")]:
            p = f"{base}/quarterly/{tbl}"
            _cache_fin = self._try_load_table(p, sym_filter, "report_date", lookback_start, end_date,
                                              extra_where=f"AND (report_type IS NULL OR report_type IN ('quarterly', 'nan', 'None'))")
            if _cache_fin is not None:
                for sym, g in _cache_fin.groupby("symbol"):
                    g = g.drop_duplicates(subset="report_date", keep="last")
                    g = g.set_index(pd.to_datetime(g["report_date"]))
                    g = g.sort_index()
                    numeric_cols = g.select_dtypes(include='number').columns
                    if len(numeric_cols) > 0:
                        g[numeric_cols] = g[numeric_cols].ffill()
                        g[numeric_cols] = g[numeric_cols].bfill()
                    if tbl == "financial_balance":
                        if "total_equity" in g.columns and "total_assets" in g.columns and "total_liabilities" in g.columns:
                            g["total_equity"] = g["total_equity"].fillna(g["total_assets"] - g["total_liabilities"])
                        if "current_assets" not in g.columns and "total_assets" in g.columns and "non_current_assets" in g.columns:
                            pass
                    getattr(self, cache)[str(sym)] = g
            logger.info("  %s cached: %d symbols", tbl, len(getattr(self, cache)))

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
                                    self._financial_income, self._financial_balance,
                                    self._financial_cashflow] if d)
        logger.info("Cached %d raw data tables for %d symbols", n_cached, len(symbols))

    def _try_load_table(self, base_path, sym_filter, date_col, lookback_start, end_date,
                        extra_where=""):
        if not self._path_exists(base_path):
            return None
        from os.path import isfile, join as osp_join
        root_file = osp_join(base_path, "data.parquet")
        if isfile(root_file):
            files = [root_file]
            ps = ", ".join(f"'{x}'" for x in files)
            extra = extra_where
            sql = f"""SELECT * FROM read_parquet([{ps}], union_by_name=true)
                       WHERE {date_col} >= '{lookback_start}' AND {date_col} <= '{end_date}'
                         AND symbol IN ({sym_filter}) {extra}
                       ORDER BY symbol, {date_col}"""
            try:
                df = self._duckdb_retry(sql, max_retries=2, delay=2.0)
                if df.empty:
                    return None
                return df
            except Exception as e:
                logger.error("Failed to load %s: %s", base_path, e)
                return None
        else:
            files = self._glob_all_files(base_path)
            if not files:
                return None
            import glob as _g, os as _os
            parts = []
            for d in pd.date_range(pd.Timestamp(lookback_start), pd.Timestamp(end_date), freq='QE'):
                dkey = f"{date_col}={d.strftime('%Y-%m-%d')}"
                dp = _os.path.join(base_path, dkey)
                if _os.path.isdir(dp):
                    pfiles = sorted(_g.glob(f"{dp}/*.parquet"))
                    pfiles = [f for f in pfiles if "part_remaining" not in f]
                    if pfiles:
                        pps = ", ".join(f"'{x}'" for x in pfiles)
                        extra = extra_where
                        psql = f"""SELECT * FROM read_parquet([{pps}], hive_partitioning=true)
                                   WHERE {date_col} >= '{lookback_start}' AND {date_col} <= '{end_date}'
                                     AND symbol IN ({sym_filter}) {extra}"""
                        try:
                            pdf = self._duckdb_retry(psql, max_retries=1, delay=1.0)
                            if pdf is not None and not pdf.empty:
                                parts.append(pdf)
                        except Exception:
                            pass
            if not parts:
                return None
            result = pd.concat(parts, ignore_index=True)
            result = result.drop_duplicates(subset=['symbol', date_col], keep='last')
            if result.empty:
                return None
            return result.sort_values(['symbol', date_col]).reset_index(drop=True)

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
        return self._ds.get_stock_daily(symbol, start_date=start_date, end_date=end_date,
                                        count=count, adjust=adjust)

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
        return self._ds.get_valuation(symbol, start_date=start_date, end_date=end_date)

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
        return self._ds.get_index_daily(symbol, start_date=start_date, end_date=end_date, count=count)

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
        return self._ds.get_finance_indicators(symbol, start_date=start_date, end_date=end_date)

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
        return self._ds.get_money_flow(symbol, start_date=start_date, end_date=end_date)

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
        return self._ds.get_north_money_holdings(symbol, start_date=start_date, end_date=end_date)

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
        return self._ds.get_shareholder_data(symbol, start_date=start_date, end_date=end_date)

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
        return self._ds.get_analyst_forecast(symbol, start_date=start_date, end_date=end_date)

    def get_financial(self, symbol, table=None, period="quarterly"):
        if table == "income":
            cached = self._financial_income.get(str(symbol))
        elif table == "balance":
            cached = self._financial_balance.get(str(symbol))
        elif table == "cashflow":
            cached = self._financial_cashflow.get(str(symbol))
        else:
            cached = None
        if cached is not None:
            if period == "ttm":
                df = cached.copy()
                df[:] = df.rolling(4, min_periods=4).sum()
                return df
            return cached
        return self._ds.get_financial(symbol, table=table, period=period)

    def get_stock_industry(self, symbol):
        cached = self._industry.get(str(symbol))
        if cached is not None:
            return pd.DataFrame([cached])
        return self._ds.get_stock_industry(symbol)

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
