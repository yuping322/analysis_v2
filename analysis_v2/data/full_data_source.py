"""Full DataSource — loads ALL data types from local Parquet cache.

Replaces the empty BatchSource pattern with real data for:
- get_stock_daily (OHLCV, already working)
- get_valuation (market_cap, pe_ratio, etc.)
- get_financial (income, balance, cashflow statements)
- get_finance_indicators (pre-computed ROE, ROA, EPS, etc.)
- get_industry_classification (industry dummies)
"""

import glob
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .abstract_data_source import AbstractDataSource, AdjustType

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_CACHE = PROJECT_ROOT / "data_cache"


class FullDataSource(AbstractDataSource):
    """DataSource that loads ALL data from local Parquet cache.

    Supports: get_stock_daily, get_valuation, get_financial,
              get_finance_indicators, get_industry_classification
    """

    _IMPLEMENTED_METHODS = {
        "get_stock_daily",
        "get_valuation",
        "get_financial",
        "get_finance_indicators",
        "get_analyst_forecast",
        "get_industry_classification",
    }

    def __getattr__(self, name):
        if name.startswith("_") or name in self._IMPLEMENTED_METHODS:
            raise AttributeError(name)
        raise NotImplementedError(
            f"FullDataSource does not implement '{name}'. "
            f"Available methods: {sorted(self._IMPLEMENTED_METHODS)}"
        )

    def __init__(self, daily_df: pd.DataFrame, date: str, symbols: list[str]):
        self._daily = daily_df
        self._date = date
        self._symbols = set(symbols)

        # Pre-load valuation (daily snapshot for target date)
        self._valuation = self._load_valuation(date)

        # Pre-load financial data (all report dates for all symbols)
        self._income_all = self._load_financial_table("financial_income")
        self._balance_all = self._load_financial_table("financial_balance")
        self._cashflow_all = self._load_financial_table("financial_cashflow")
        self._indicators_all = self._load_financial_table("finance_indicators")

        # Pre-load analyst forecasts
        self._forecast_all = self._load_financial_table("analyst_forecast")

        # Pre-load industry classification (latest available)
        self._industry_series = self._load_industry()

        logger.info(
            "FullDataSource: %d symbols, val=%d, inc=%d, bal=%d, cf=%d, ind=%d, af=%d",
            len(symbols),
            len(self._valuation) if hasattr(self._valuation, "__len__") else 0,
            len(self._income_all),
            len(self._balance_all),
            len(self._cashflow_all),
            len(self._indicators_all),
            len(self._forecast_all),
        )

    # ── Data Loading ────────────────────────────────────────

    def _load_valuation(self, date: str) -> pd.DataFrame:
        path = (
            DATA_CACHE
            / "market_data"
            / "daily"
            / "stock_valuation"
            / f"date={date}"
            / "data.parquet"
        )
        if not path.exists():
            # Try parent dir with part files
            parent = (
                DATA_CACHE
                / "market_data"
                / "daily"
                / "stock_valuation"
                / f"date={date}"
            )
            if parent.exists():
                import glob

                part_files = sorted(glob.glob(f"{parent}/part_*.parquet"))
                if part_files:
                    dfs = []
                    for pf in part_files:
                        dfs.append(pd.read_parquet(pf))
                    df = pd.concat(dfs, ignore_index=True)
                else:
                    alt = parent / "data.parquet"
                    if alt.exists():
                        logger.info("Trying alternative path: %s", alt)
                        df = pd.read_parquet(alt)
                    else:
                        logger.warning("No parquet files in %s", parent)
                        return pd.DataFrame()
            else:
                logger.warning("Valuation data not found: %s", path)
                return pd.DataFrame()
        else:
            df = pd.read_parquet(path)
        logger.info(
            "Loaded valuation: %d rows, %d symbols matching",
            len(df),
            len(self._symbols & set(df["symbol"])),
        )
        df = df[df["symbol"].isin(self._symbols)]
        return df.set_index("symbol")

    def _load_financial_table(self, table: str) -> pd.DataFrame:
        base = DATA_CACHE / "market_data" / "quarterly" / table
        if not base.exists():
            logger.warning("Financial table not found: %s", base)
            return pd.DataFrame()
        parts = sorted(glob.glob(f"{base}/report_date=*"))

        # Handle flat parquet file (no report_date subdirs)
        if not parts:
            flat = base / "data.parquet"
            if flat.exists():
                df = pd.read_parquet(flat)
                if "symbol" in df.columns:
                    df = df[df["symbol"].isin(self._symbols)]
                if "report_date" in df.columns:
                    df["report_date"] = pd.to_datetime(df["report_date"])
                return df
            # Also try part_*.parquet in the base dir
            parts_flat = sorted(glob.glob(f"{base}/part_*.parquet"))
            if parts_flat:
                frames = []
                for pf in parts_flat:
                    seg = pd.read_parquet(pf)
                    if "symbol" in seg.columns:
                        seg = seg[seg["symbol"].isin(self._symbols)]
                    if not seg.empty:
                        frames.append(seg)
                if frames:
                    df = pd.concat(frames, ignore_index=True)
                    if "report_date" in df.columns:
                        df["report_date"] = pd.to_datetime(df["report_date"])
                    return df
            return pd.DataFrame()

        # Handle Hive-partitioned data (report_date=YYYY-MM-DD/data.parquet)
        cutoff = (pd.Timestamp(self._date) - pd.Timedelta(days=1460)).strftime(
            "%Y-%m-%d"
        )
        recent_parts = [p for p in parts if p.split("=")[-1] >= cutoff]
        if not recent_parts:
            recent_parts = parts[-8:]
        frames = []
        for p in recent_parts:
            seg = pd.read_parquet(f"{p}/data.parquet")
            seg = seg[seg["symbol"].isin(self._symbols)]
            if not seg.empty:
                frames.append(seg)
        if not frames:
            return pd.DataFrame()
        result = pd.concat(frames, ignore_index=True)
        result["report_date"] = pd.to_datetime(result["report_date"])
        return result

    def _load_industry(self) -> pd.Series | None:
        try:
            # Try loading from stock_valuation (most likely available)
            if not self._valuation.empty and "symbol" in self._valuation.columns:
                pass
            # Use industry classification parquet if available
            ind_dir = DATA_CACHE / "market_data" / "industry_classification"
            if ind_dir.exists():
                parts = sorted(glob.glob(f"{ind_dir}/date=*"))
                if parts:
                    ind_df = pd.read_parquet(f"{parts[-1]}/data.parquet")
                    if "symbol" in ind_df.columns and "industry" in ind_df.columns:
                        return ind_df.set_index("symbol")["industry"]
            return None
        except Exception as e:
            logger.warning("Failed to load industry: %s", e)
            return None

    # ── Public API ──────────────────────────────────────────

    def get_stock_daily(
        self,
        symbol: str | list[str],
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
        adjust: AdjustType = "qfq",
    ) -> pd.DataFrame | dict[str, pd.DataFrame]:
        """Aligned with :meth:`AbstractDataSource.get_stock_daily` (subset: local cache only)."""
        if adjust not in ("qfq", "hfq", "none"):
            raise ValueError(f"adjust must be 'qfq', 'hfq', or 'none', got {adjust!r}")
        symbols = [symbol] if isinstance(symbol, str) else list(symbol)
        df = self._daily[self._daily["symbol"].isin(symbols)].copy()
        if start_date is not None:
            df = df[df["date"] >= start_date]
        if end_date is not None:
            df = df[df["date"] <= end_date]
        if count is not None and count > 0:
            df = (
                df.sort_values(["symbol", "date"])
                .groupby("symbol", group_keys=False)
                .tail(int(count))
            )
        if isinstance(symbol, str):
            return df
        return {s: g for s, g in df.groupby("symbol")}

    def get_valuation(
        self,
        symbols: str | list[str] | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame | dict[str, pd.DataFrame]:
        if isinstance(symbols, str):
            return self._get_single_valuation(symbols, end_date)
        result = {}
        syms = symbols if symbols is not None else self._symbols
        for sym in syms:
            df = self._get_single_valuation(sym, end_date)
            if df is not None and not df.empty:
                result[sym] = df
        return result

    def _get_single_valuation(
        self, symbol: str, end_date: str | None = None
    ) -> pd.DataFrame:
        if symbol not in self._valuation.index:
            return pd.DataFrame()
        row = self._valuation.loc[symbol]
        idx = pd.DatetimeIndex([pd.Timestamp(end_date or self._date)])
        return pd.DataFrame(
            {
                "market_cap": [float(row["market_cap"])]
                if pd.notna(row.get("market_cap"))
                else [np.nan],
                "circulating_market_cap": [float(row["circulating_market_cap"])]
                if pd.notna(row.get("circulating_market_cap"))
                else [np.nan],
                "pe_ratio": [float(row["pe_ratio"])]
                if pd.notna(row.get("pe_ratio"))
                else [np.nan],
                "pb_ratio": [float(row["pb_ratio"])]
                if pd.notna(row.get("pb_ratio"))
                else [np.nan],
                "ps_ratio": [float(row["ps_ratio"])]
                if pd.notna(row.get("ps_ratio"))
                else [np.nan],
                "pcf_ratio": [float(row["pcf_ratio"])]
                if pd.notna(row.get("pcf_ratio"))
                else [np.nan],
            },
            index=idx,
        )

    @staticmethod
    def _drop_chinese_cols(df: pd.DataFrame) -> pd.DataFrame:
        """Drop Chinese-named columns — they confuse _normalize_* functions."""
        import re

        chinese = re.compile(r"[\u4e00-\u9fff]")
        cols = [c for c in df.columns if not chinese.search(str(c))]
        return df[cols]

    def get_financial(
        self, symbol: str, table: str, period: str = "quarterly"
    ) -> pd.DataFrame:
        if table == "income":
            df = self._income_all[self._income_all["symbol"] == symbol].copy()
        elif table == "balance":
            df = self._balance_all[self._balance_all["symbol"] == symbol].copy()
        elif table == "cashflow":
            df = self._cashflow_all[self._cashflow_all["symbol"] == symbol].copy()
        else:
            logger.warning("Unknown financial table: %s", table)
            return pd.DataFrame()
        if df.empty:
            return df
        df = self._drop_chinese_cols(df)
        df = df.set_index("report_date")
        return df

    def get_finance_indicators(
        self, symbol: str, start_date: str | None = None, end_date: str | None = None
    ) -> pd.DataFrame:
        df = self._indicators_all[self._indicators_all["symbol"] == symbol].copy()
        if df.empty:
            return df
        df = df.set_index("report_date")
        if start_date:
            df = df[df.index >= pd.Timestamp(start_date)]
        if end_date:
            df = df[df.index <= pd.Timestamp(end_date)]
        return df

    def get_analyst_forecast(
        self, symbol: str, end_date: str | None = None
    ) -> pd.DataFrame:
        df = self._forecast_all[self._forecast_all["symbol"] == symbol].copy()
        if df.empty:
            return df
        df = df.set_index("report_date")
        if end_date:
            df = df[df.index <= pd.Timestamp(end_date)]
        return df

    def get_industry_classification(
        self, symbols: list[str] | None = None
    ) -> pd.Series | None:
        if self._industry_series is None:
            return None
        if symbols:
            return self._industry_series[self._industry_series.index.isin(symbols)]
        return self._industry_series
