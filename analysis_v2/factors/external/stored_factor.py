from __future__ import annotations

import logging

import pandas as pd

from analysis_v2.factors.base import FactorBase

logger = logging.getLogger(__name__)


class StoredValueFactor(FactorBase):
    """预计算值因子 — 表达式不透出或暂不支持，直接返回预存值。

    支持两种数据来源:
      1. 内联 dict: {date_str: {symbol: value, ...}, ...}
      2. parquet 文件: MultiIndex (date, symbol) 或 columns [date, symbol, value]
    """

    name: str = ""
    category: str = "expression"
    description: str = ""

    def __init__(
        self,
        name: str,
        values: pd.DataFrame | dict | str | None = None,
        description: str = "",
        category: str = "expression",
        detail: str = "",
        parquet_path: str | None = None,
    ):
        self.name = name
        self.description = description
        self.category = category
        self.detail = detail
        self._values: pd.DataFrame | None = None

        if isinstance(values, pd.DataFrame):
            self._values = self._normalize_df(values)
        elif isinstance(values, dict):
            self._values = self._normalize_dict(values)
        elif parquet_path:
            self._values = self._normalize_df(pd.read_parquet(parquet_path))

    @staticmethod
    def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
        if "date" in df.columns and "symbol" in df.columns:
            if "value" in df.columns:
                return df.pivot_table(index="date", columns="symbol", values="value")
            return df.set_index(["date", "symbol"]).unstack(level="symbol")
        if (
            isinstance(df.index, pd.MultiIndex)
            and "date" in df.index.names
            and "symbol" in df.index.names
        ):
            return df.unstack(level="symbol")
        return df

    @staticmethod
    def _normalize_dict(d: dict) -> pd.DataFrame:
        rows = []
        for date_str, symbols in d.items():
            for sym, val in symbols.items():
                rows.append(
                    {"date": pd.Timestamp(date_str), "symbol": sym, "value": val}
                )
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        return df.pivot_table(index="date", columns="symbol", values="value")

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        if self._values is None or self._values.empty:
            return pd.Series(dtype=float)
        if symbol not in self._values.columns:
            return pd.Series(dtype=float)
        series = self._values[symbol].dropna().sort_index()
        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]
        return series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        if self._values is None or self._values.empty:
            return pd.DataFrame()

        result = self._values.copy()
        avail = [s for s in symbols if s in result.columns]
        result = result[avail]
        if start_date:
            result = result.loc[result.index >= pd.Timestamp(start_date)]
        if end_date:
            result = result.loc[result.index <= pd.Timestamp(end_date)]
        return result.sort_index()
