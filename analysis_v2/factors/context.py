"""
DataContext — 统一因子计算用数据上下文

单股: group_labels 全相同，_group_rolling 可走单组快速路径。
批量: group_labels 按行标注 symbol。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataContext:
    """封装列向量、逐行 group 标签与模式。"""

    def __init__(
        self,
        data: dict[str, np.ndarray],
        group_labels: np.ndarray,
        mode: str = "single",
    ):
        self._data = data
        self.group_labels = group_labels
        self.mode = mode

    @property
    def n_groups(self) -> int:
        if self.mode == "single":
            return 1
        return int(len(np.unique(self.group_labels)))

    def __getattr__(self, name: str) -> np.ndarray:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(f"DataContext has no field '{name}'") from None

    def __getitem__(self, name: str) -> np.ndarray:
        return self._data[name]

    def __iter__(self):
        return iter(self._data)

    def keys(self) -> list[str]:
        return list(self._data.keys())

    def get_field(self, name: str) -> np.ndarray | None:
        """取列向量，不存在则 None（供桥接层读取 __date__ 等元数据）。"""
        return self._data.get(name)

    @classmethod
    def from_df(
        cls,
        df: pd.DataFrame,
        inputs: dict[str, tuple[str, str, str]],
        mode: str = "batch",
        symbol_col: str = "symbol",
    ) -> DataContext:
        """从已排序面板 DataFrame 构造上下文。"""
        data: dict[str, np.ndarray] = {}
        n_rows = len(df)
        for name, (_src, field, _adj) in inputs.items():
            if field in df.columns:
                data[name] = df[field].to_numpy(dtype=np.float32, copy=False)
            else:
                logger.warning(
                    "DataContext.from_df: field '%s' missing, filling NaN", field
                )
                data[name] = np.full(n_rows, np.nan, dtype=np.float32)

        if symbol_col in df.columns:
            group_labels = df[symbol_col].to_numpy(copy=False)
        else:
            group_labels = np.array([])

        if n_rows > 0 and "date" in df.columns:
            data["__date__"] = pd.to_datetime(df["date"], errors="coerce").to_numpy(
                dtype="datetime64[ns]"
            )
            if symbol_col in df.columns:
                data["__symbol__"] = df[symbol_col].astype(str).to_numpy(copy=False)
            else:
                data["__symbol__"] = np.array(["__single__"] * n_rows, dtype=object)

        return cls(data=data, group_labels=group_labels, mode=mode)
