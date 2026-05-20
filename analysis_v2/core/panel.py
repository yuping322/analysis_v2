"""
PanelData — 统一多标的多字段面板数据容器。

这是所有组件的唯一数据交换契约。因子计算、信号检测、回测、评估
的输入输出都应是 PanelData，而非原始的 pd.Series / Dict / np.ndarray。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any, overload

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class PanelData:
    """多标的多字段面板数据容器。

    内部存储 long-format DataFrame，固定列 date, symbol 加任意数量字段。
    所有组件通过此容器交换数据，无需猜测形状或自行对齐。

    Parameters
    ----------
    data : pd.DataFrame | pl.DataFrame | pl.LazyFrame
        面板数据。必须包含 symbol_col 和 date_col 列。
    symbol_col : str, default="symbol"
        标的代码列名。
    date_col : str, default="date"
        日期列名。
    copy : bool, default=True
        是否拷贝输入数据（设为 False 可减少内存开销，但需确保输入不被复用）。
    """

    def __init__(
        self,
        data: pd.DataFrame,
        symbol_col: str = "symbol",
        date_col: str = "date",
        *,
        copy: bool = True,
    ):
        # ── 输入规范化：Polars → Pandas ──
        if hasattr(data, "to_pandas"):
            data = data.to_pandas()
        elif hasattr(data, "collect"):
            data = data.collect().to_pandas()
        if not isinstance(data, pd.DataFrame):
            raise TypeError(f"Unsupported data type: {type(data)}")

        if copy:
            data = data.copy()

        # ── 从 MultiIndex 恢复列 ──
        if date_col not in data.columns or symbol_col not in data.columns:
            if isinstance(data.index, pd.MultiIndex):
                data = data.reset_index()

        if date_col not in data.columns:
            raise ValueError(f"PanelData: missing date column '{date_col}'")
        if symbol_col not in data.columns:
            raise ValueError(f"PanelData: missing symbol column '{symbol_col}'")

        data[date_col] = pd.to_datetime(data[date_col], errors="coerce")
        data = data.sort_values([date_col, symbol_col]).reset_index(drop=True)

        self._data: pd.DataFrame = data
        self._date_col: str = date_col
        self._symbol_col: str = symbol_col

    # ── 属性 ──

    @property
    def symbols(self) -> list[str]:
        return sorted(self._data[self._symbol_col].unique().tolist())

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(
            self._data[self._date_col].unique()
        ).sort_values()

    @property
    def fields(self) -> list[str]:
        return [
            c for c in self._data.columns
            if c not in (self._date_col, self._symbol_col)
        ]

    @property
    def shape(self) -> tuple[int, int]:
        return self._data.shape

    @property
    def empty(self) -> bool:
        return self._data.empty

    @property
    def n_symbols(self) -> int:
        return len(self.symbols)

    @property
    def n_dates(self) -> int:
        return len(self.dates)

    @property
    def n_fields(self) -> int:
        return len(self.fields)

    @property
    def date_col(self) -> str:
        return self._date_col

    @property
    def symbol_col(self) -> str:
        return self._symbol_col

    # ── 转换 ──

    def to_pandas(self) -> pd.DataFrame:
        """返回内部 DataFrame 拷贝。"""
        return self._data.copy()

    def to_polars(self) -> Any:
        """转换为 Polars DataFrame（需安装 polars）。"""
        try:
            import polars as pl
        except ImportError:
            raise ImportError("polars is required for to_polars()") from None
        return pl.from_pandas(self._data)

    def to_wide(self, field: str) -> pd.DataFrame:
        """将指定字段展开为 date × symbol 宽表。"""
        if field not in self.fields:
            raise KeyError(f"Field '{field}' not found in PanelData")
        return self._data.pivot_table(
            index=self._date_col,
            columns=self._symbol_col,
            values=field,
            aggfunc="first",
        )

    # ── 访问 ──

    def get(self, field: str) -> pd.Series:
        """获取字段的原始列。"""
        return self._data[field]

    @overload
    def __getitem__(self, key: str) -> PanelData: ...

    @overload
    def __getitem__(self, key: list[str]) -> PanelData: ...

    def __getitem__(self, key: str | list[str]) -> PanelData:
        """按字段名选取子集，返回新的 PanelData。"""
        if isinstance(key, str):
            key = [key]
        cols = [self._date_col, self._symbol_col] + list(key)
        subset = self._data[cols].copy()
        return PanelData(
            subset,
            symbol_col=self._symbol_col,
            date_col=self._date_col,
            copy=False,
        )

    def select_dates(
        self, start: str | None = None, end: str | None = None
    ) -> PanelData:
        """按日期范围筛选。"""
        d = self._data
        if start:
            d = d[d[self._date_col] >= pd.Timestamp(start)]
        if end:
            d = d[d[self._date_col] <= pd.Timestamp(end)]
        return PanelData(
            d, symbol_col=self._symbol_col, date_col=self._date_col, copy=False
        )

    def select_symbols(self, symbols: list[str]) -> PanelData:
        """按标的筛选。"""
        d = self._data[self._data[self._symbol_col].isin(symbols)]
        return PanelData(
            d, symbol_col=self._symbol_col, date_col=self._date_col, copy=False
        )

    # ── 运算 ──

    def pipe(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> PanelData:
        """管道操作。"""
        result = func(self, *args, **kwargs)
        if isinstance(result, PanelData):
            return result
        raise TypeError(
            f"pipe function must return PanelData, got {type(result)}"
        )

    def assign(self, field: str, value: pd.Series | np.ndarray) -> PanelData:
        """添加或更新字段。"""
        df = self._data.copy()
        if isinstance(value, np.ndarray):
            if len(value) != len(df):
                raise ValueError(
                    f"Length mismatch: {len(value)} vs {len(df)}"
                )
            df[field] = value
        elif isinstance(value, pd.Series):
            df[field] = value.to_numpy()
        else:
            raise TypeError(f"Unsupported value type: {type(value)}")
        return PanelData(
            df,
            symbol_col=self._symbol_col,
            date_col=self._date_col,
            copy=False,
        )

    def drop_fields(self, fields: list[str]) -> PanelData:
        """删除指定字段。"""
        keep = [c for c in self._data.columns if c not in fields]
        return PanelData(
            self._data[keep],
            symbol_col=self._symbol_col,
            date_col=self._date_col,
            copy=False,
        )

    def merge(self, other: PanelData, how: str = "inner") -> PanelData:
        """按 date + symbol 合并两个 PanelData。"""
        merged = self._data.merge(
            other._data,
            on=[self._date_col, self._symbol_col],
            how=how,
            suffixes=("", "_dup"),
        )
        drop_cols = [c for c in merged.columns if c.endswith("_dup")]
        if drop_cols:
            merged = merged.drop(columns=drop_cols)
        return PanelData(
            merged,
            symbol_col=self._symbol_col,
            date_col=self._date_col,
            copy=False,
        )

    def groupby_symbol(self) -> pd.core.groupby.DataFrameGroupBy:
        """按标的分组。"""
        return self._data.groupby(self._symbol_col)

    def sort(self) -> PanelData:
        """按 date, symbol 排序。"""
        return PanelData(
            self._data.sort_values([self._date_col, self._symbol_col]),
            symbol_col=self._symbol_col,
            date_col=self._date_col,
            copy=False,
        )

    # ── I/O ──

    @classmethod
    def from_parquet(cls, path: str | Path, **kwargs) -> PanelData:
        return cls(pd.read_parquet(str(path), **kwargs))

    def to_parquet(self, path: str | Path, **kwargs: Any) -> None:
        self._data.to_parquet(str(path), **kwargs)

    # ── 显示 ──

    def __repr__(self) -> str:
        return (
            f"PanelData({self.shape[0]} rows, {self.n_symbols} symbols, "
            f"{self.n_dates} dates, {self.n_fields} fields)"
        )

    def head(self, n: int = 5) -> pd.DataFrame:
        return self._data.head(n)
