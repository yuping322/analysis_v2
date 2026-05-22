"""PanelStore — 统一面板数据提供方.

单次初始化，把所有需要的表按 (date, symbol) MultiIndex 一次性加载。
所有因子共享同一份面板数据，消除 N×M IO 重复.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.store import StoreManager
from analysis_v2.data.storage import _symbol_variants

logger = logging.getLogger(__name__)

OHLCV_FIELDS = frozenset({"open", "high", "low", "close", "volume", "amount"})
VALUATION_FIELDS = frozenset(
    {
        "market_cap",
        "circulating_market_cap",
        "pe_ratio",
        "pb_ratio",
        "ps_ratio",
        "pcf_ratio",
        "dv_ratio",
        "dv_ttm",
        "turnover_ratio",
    }
)


class PanelStore:
    """多表面板数据容器，按需加载并持有内存视图.

    Usage:
        panel = PanelStore(symbols, start, end, fields={"ohlcv", "valuation"})
        panel.ohlcv            # -> MultiIndex (date, symbol) DataFrame
        panel.valuation        # -> MultiIndex (date, symbol) DataFrame
        panel.as_of("2024-06-01")   # -> PIT 视图, O(1) 切片
        panel.window("2024-01", "2024-06")  # -> 时间窗口视图
    """

    def __init__(
        self,
        symbols: list[str],
        start: str,
        end: str,
        fields: set[str] | None = None,
        adjust: str = "qfq",
        store_manager: StoreManager | None = None,
    ):
        if fields is None:
            fields = {"ohlcv"}

        self.symbols = symbols
        self.start = start
        self.end = end
        self.adjust = adjust

        self._manager = store_manager or StoreManager(
            str(CACHE_DIR / "market_data"),
            table_registry=None,
        )

        self.ohlcv: pd.DataFrame = pd.DataFrame()
        self.valuation: pd.DataFrame = pd.DataFrame()
        self.financial: dict[str, pd.DataFrame] = {}
        self.macro: dict[str, pd.Series] = {}

        self._load(fields)

    def _load(self, fields: set[str]):
        if "ohlcv" in fields:
            self._load_ohlcv()
        if "valuation" in fields:
            self._load_valuation()
        if "financial" in fields:
            self._load_financial()
        if "macro" in fields:
            self._load_macro()

    def _build_where(self) -> dict[str, Any]:
        """Build symbol+date where clause, expanding all symbol variants."""
        all_vars = []
        for sym in self.symbols:
            all_vars.extend(_symbol_variants(sym))
        all_vars = list(dict.fromkeys(all_vars))
        return {"symbol": all_vars, "date": (self.start, self.end)}

    def _to_multiindex(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert flat DataFrame to (date, symbol) MultiIndex."""
        if df.empty:
            return df
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index(["date", "symbol"]).sort_index()
        df.index.names = ["date", "symbol"]
        return df

    def _load_ohlcv(self):
        cols = [
            "symbol",
            "date",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "amount",
            "adjust",
        ]
        df = self._manager.read("stock_daily", where=self._build_where(), columns=cols)
        if df.empty:
            logger.warning(
                "PanelStore: no OHLCV data for %d symbols [%s ~ %s]",
                len(self.symbols),
                self.start,
                self.end,
            )
            self.ohlcv = pd.DataFrame()
            return

        if "adjust" in df.columns:
            df = df[df["adjust"].fillna("").str.lower() == self.adjust.lower()]
        df = df.drop(columns=["adjust"], errors="ignore")
        df = df.drop_duplicates(subset=["symbol", "date"], keep="last")

        for c in OHLCV_FIELDS.intersection(df.columns):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32)

        self.ohlcv = self._to_multiindex(df)
        logger.debug(
            "PanelStore: loaded OHLCV %d rows x %d cols",
            len(self.ohlcv),
            len(self.ohlcv.columns),
        )

    def _load_valuation(self):
        df = self._manager.read("stock_valuation", where=self._build_where())
        if df.empty:
            logger.debug("PanelStore: no valuation data")
            return
        df = df.drop_duplicates(subset=["symbol", "date"], keep="last")
        for c in VALUATION_FIELDS.intersection(df.columns):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32)
        self.valuation = self._to_multiindex(df)

    def _load_financial(self):
        tables = {"financial_income", "financial_balance", "financial_cashflow"}
        for tbl in tables:
            try:
                df = self._manager.read(tbl, where={"symbol": self.symbols})
                if not df.empty:
                    df["report_date"] = pd.to_datetime(df["report_date"])
                    df = df.sort_values(["symbol", "report_date"])
                    self.financial[tbl.replace("financial_", "")] = df
            except Exception:
                logger.debug("PanelStore: failed to load %s", tbl, exc_info=True)

    def _load_macro(self):
        macro_tables = {"bond_yield", "cpi_data", "pmi_index", "shibor_rate"}
        for tbl in macro_tables:
            try:
                df = self._manager.read(tbl, where={"date": (self.start, self.end)})
                if not df.empty and "date" in df.columns:
                    df = df.set_index(pd.to_datetime(df["date"]))
                    for col in df.columns:
                        if col not in ("date", "_source"):
                            self.macro[f"{tbl}_{col}"] = df[col]
            except Exception:
                pass

    def as_of(self, date: str) -> PanelView:
        """返回截至该日期的 PIT 视图."""
        dt = pd.Timestamp(date)
        return PanelView(self, end=dt)

    def window(self, start: str, end: str) -> PanelView:
        """返回指定时间窗口的视图."""
        return PanelView(self, start=pd.Timestamp(start), end=pd.Timestamp(end))


class PanelView:
    """PanelStore 的切片视图（非拷贝，O(1) 引用）。"""

    def __init__(
        self,
        store: PanelStore,
        start: pd.Timestamp | None = None,
        end: pd.Timestamp | None = None,
    ):
        self._store = store
        self._start = start
        self._end = end

    def _slice(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        if self._start:
            df = df[df.index.get_level_values("date") >= self._start]
        if self._end:
            df = df[df.index.get_level_values("date") <= self._end]
        return df

    @property
    def ohlcv(self) -> pd.DataFrame:
        return self._slice(self._store.ohlcv)

    @property
    def valuation(self) -> pd.DataFrame:
        return self._slice(self._store.valuation)

    @property
    def symbols(self):
        return self._store.symbols

    @property
    def start(self):
        return self._start or pd.Timestamp(self._store.start)

    @property
    def end(self):
        return self._end or pd.Timestamp(self._store.end)
