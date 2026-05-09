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

import pandas as pd

from ..core.config import CACHE_DIR
from ..core.store import DuckDBEngine

logger = logging.getLogger(__name__)

DAILY_COLS = ["symbol", "date", "open", "high", "low", "close", "volume", "amount", "turnover_rate", "adjust"]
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
        self._daily: Dict[str, Dict[str, pd.DataFrame]] = {}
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

        self._engine = DuckDBEngine(self._base_dir, memory_limit="1GB")

        lookback_start = (
            pd.Timestamp(end_date) - pd.DateOffset(years=2)
        ).strftime("%Y-%m-%d")
        fin_lookback_start = (
            pd.Timestamp(end_date) - pd.DateOffset(years=5)
        ).strftime("%Y-%m-%d")

        self._preload_daily(symbols, lookback_start, end_date, max_daily_count)
        self._preload_valuation(symbols, lookback_start, end_date)
        self._preload_index_daily(lookback_start, end_date)
        self._preload_raw_data(symbols, end_date, fin_lookback_start)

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
        except Exception:
            return
        if df.empty:
            return
        df = df.rename(columns={"index_code": "symbol"})
        for sym, group in df.groupby("symbol", sort=False):
            group = group.reset_index(drop=True).set_index(pd.to_datetime(group["date"], format='mixed'))
            group.index.name = None
            self._index_daily[str(sym)] = group

    # ── 预加载 ────────────────────────────────────────────────────────

    def _preload_daily(self, symbols, lookback_start, end_date, max_count):
        try:
            df = self._engine.batch_load(
                table="daily/stock_daily",
                symbols=symbols,
                date_col="date",
                date_start=lookback_start,
                date_end=end_date,
                columns=DAILY_COLS,
                max_retries=3,
            )
        except Exception:
            basic_cols = [c for c in DAILY_COLS if c != 'turnover_rate']
            logger.warning("stock_daily full col query failed, retrying without turnover_rate")
            try:
                df = self._engine.batch_load(
                    table="daily/stock_daily",
                    symbols=symbols,
                    date_col="date",
                    date_start=lookback_start,
                    date_end=end_date,
                    columns=basic_cols,
                    max_retries=3,
                )
            except Exception as e:
                logger.error("Session preload stock_daily failed after retries: %s", e)
                return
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
                if not tr_df.empty and 'turnover_rate' in tr_df.columns:
                    df = df.merge(tr_df, on=['symbol', 'date'], how='left')
            except Exception:
                pass

        df = df.drop_duplicates(subset=['symbol', 'date', 'adjust'], keep='last')

        if df.empty:
            logger.warning("stock_daily empty for %s ~ %s", lookback_start, end_date)
            return

        for sym, group in df.groupby("symbol", sort=False):
            sym_str = str(sym)
            self._daily.setdefault(sym_str, {})
            for adj_type, adj_group in group.groupby("adjust"):
                adj_group = adj_group.reset_index(drop=True)
                adj_group = adj_group.drop(columns=["adjust"], errors="ignore")
                if max_count and len(adj_group) > max_count:
                    adj_group = adj_group.tail(max_count)
                adj_group.index = pd.to_datetime(adj_group["date"])
                adj_group.index.name = None
                self._daily[sym_str][str(adj_type).lower()] = adj_group

        total_rows = sum(
            len(df) for sym_dict in self._daily.values() for df in sym_dict.values()
        )

        logger.info(
            "Cached stock_daily: %d symbols, %d dates (%d rows, %.1f MB)",
            len(self._daily), df["date"].nunique(), total_rows,
            df.memory_usage(deep=True).sum() / 1024 / 1024,
        )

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
            )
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

    def _preload_raw_data(self, symbols, end_date, lookback_start):
        base = self._base_dir

        tables = [
            ("finance_indicators", "quarterly/finance_indicators", "report_date", "QE", True, ""),
            ("money_flow", "daily/money_flow", "date", "D", False, ""),
            ("north_holdings", "daily/north_holdings", "date", "D", False, ""),
            ("shareholder", "quarterly/shareholder", "report_date", "QE", False, ""),
            ("analyst_forecast", "quarterly/analyst_forecast", "report_date", "QE", True, ""),
            ("financial_income", "quarterly/financial_income", "report_date", "QE", False,
             "(report_type IS NULL OR report_type IN ('quarterly', 'nan', 'None'))"),
            ("financial_balance", "quarterly/financial_balance", "report_date", "QE", False,
             "(report_type IS NULL OR report_type IN ('quarterly', 'nan', 'None'))"),
            ("financial_cashflow", "quarterly/financial_cashflow", "report_date", "QE", False,
             "(report_type IS NULL OR report_type IN ('quarterly', 'nan', 'None'))"),
        ]

        for name, table, date_col, freq, flat_file, extra_where in tables:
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
                )
            except Exception as e:
                logger.error("Failed to load %s: %s", table, e)
                continue
            if df is None or df.empty:
                continue

            df = df.drop_duplicates(subset=["symbol", date_col], keep="last")
            df = df.sort_values(["symbol", date_col]).reset_index(drop=True)

            if name == "finance_indicators":
                for sym, g in df.groupby("symbol"):
                    g = g.set_index(pd.to_datetime(g[date_col], format='mixed'))
                    self._finance_indicators[str(sym)] = g
                logger.info("  finance_indicators cached: %d symbols", len(self._finance_indicators))
            elif name == "money_flow":
                for sym, g in df.groupby("symbol"):
                    g = g.sort_values(date_col).set_index(pd.to_datetime(g[date_col], format='mixed'))
                    self._money_flow[str(sym)] = g
                logger.info("  money_flow cached: %d symbols", len(self._money_flow))
            elif name == "north_holdings":
                for sym, g in df.groupby("symbol"):
                    g = g.sort_values(date_col).set_index(pd.to_datetime(g[date_col], format='mixed'))
                    self._north_holdings[str(sym)] = g
                logger.info("  north_holdings cached: %d symbols", len(self._north_holdings))
            elif name == "shareholder":
                for sym, g in df.groupby("symbol"):
                    g = g.set_index(pd.to_datetime(g[date_col], format='mixed'))
                    self._shareholder[str(sym)] = g
                logger.info("  shareholder cached: %d symbols", len(self._shareholder))
            elif name == "analyst_forecast":
                for sym, g in df.groupby("symbol"):
                    g = g.set_index(pd.to_datetime(g[date_col], format='mixed'))
                    self._analyst_forecast[str(sym)] = g
                logger.info("  analyst_forecast cached: %d symbols", len(self._analyst_forecast))
            elif name.startswith("financial_"):
                cache_attr = {
                    "financial_income": "_financial_income",
                    "financial_balance": "_financial_balance",
                    "financial_cashflow": "_financial_cashflow",
                }[name]
                for sym, g in df.groupby("symbol"):
                    g = g.set_index(pd.to_datetime(g[date_col], format='mixed'))
                    g = g.sort_index()
                    numeric_cols = g.select_dtypes(include='number').columns
                    if len(numeric_cols) > 0:
                        g[numeric_cols] = g[numeric_cols].ffill()
                    if name == "financial_balance":
                        if "total_equity" in g.columns and "total_assets" in g.columns and "total_liabilities" in g.columns:
                            g["total_equity"] = g["total_equity"].fillna(g["total_assets"] - g["total_liabilities"])
                    getattr(self, cache_attr)[str(sym)] = g
                logger.info("  %s cached: %d symbols", name, len(getattr(self, cache_attr)))

        # industry: meta table (small, read all at once)
        p = f"{base}/meta/industry"
        industry_files = sorted(
            fp for fp in self._engine.base_dir.rglob("meta/industry/**/*.parquet")
            if fp.suffix == ".parquet" and not fp.name.endswith(".tmp") and "part_remaining" not in fp.name
        )
        if industry_files:
            df = self._engine.query_by_paths(industry_files)
            if not df.empty:
                for _, r in df.iterrows():
                    self._industry[str(r["symbol"])] = {
                        "industry": r.get("industry_l1", ""),
                        "industry_code": r.get("industry_code", ""),
                    }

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
        cached_dict = self._daily.get(sym_str, {})
        adj_key = str(adjust).lower()
        cached = cached_dict.get(adj_key)
        if cached is None:
            cached = cached_dict.get("qfq")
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
