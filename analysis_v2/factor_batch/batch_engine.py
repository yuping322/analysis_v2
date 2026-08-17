"""批处理工具模块

提供 _BatchCollector（延迟 concat 避免 pandas 碎片化）和
_compute_fallback_context_from_daily（测试用 DataContext 构造）。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# _BatchCollector — 延迟 concat 避免 pandas 碎片化
# ═══════════════════════════════════════════════════════════════


class _BatchCollector:
    """收集列赋值，最后一次性 concat，避免 pandas 碎片化。"""

    def __init__(self, base_df: pd.DataFrame):
        self._base = base_df
        self._data: dict[str, np.ndarray] = {}
        self._idx = base_df.index

    @property
    def index(self):
        return self._idx

    @property
    def columns(self):
        return self._base.columns.tolist() + list(self._data.keys())

    def __contains__(self, key: object) -> bool:
        return key in self._data or key in self._base.columns

    def __getitem__(self, key: str):
        if key in self._data:
            return pd.Series(self._data[key], index=self._idx, name=key)
        return self._base[key]

    def __setitem__(self, key: str, value):
        if isinstance(value, pd.Series):
            if not value.index.equals(self._idx):
                n_incoming = len(value.index)
                n_target = len(self._idx)
                n_common = len(value.index.intersection(self._idx))
                if n_common == 0:
                    raise ValueError(
                        f"_BatchCollector reindexing '{key}': "
                        f"no rows in common ({n_incoming} incoming vs {n_target} target)"
                    )
                logger.warning(
                    "_BatchCollector reindexing '%s': "
                    "%d/%d incoming rows aligned to %d target rows",
                    key,
                    n_incoming,
                    n_target,
                    n_common,
                )
                value = value.reindex(self._idx)
            self._data[key] = value.to_numpy(copy=False)
        elif isinstance(value, np.ndarray):
            if len(value) != len(self._idx):
                raise ValueError(
                    f"Length of values ({len(value)}) does not match "
                    f"length of index ({len(self._idx)})"
                )
            self._data[key] = value
        else:
            arr = np.asarray(value)
            if arr.ndim == 0:
                arr = np.full(len(self._idx), arr.item())
            elif len(arr) != len(self._idx):
                raise ValueError(
                    f"Length of values ({len(arr)}) does not match "
                    f"length of index ({len(self._idx)})"
                )
            self._data[key] = arr

    def get(self, key: str, default=None):
        if key in self._data:
            return pd.Series(self._data[key], index=self._idx, name=key)
        if key in self._base.columns:
            return self._base[key]
        return default

    def build(self) -> pd.DataFrame:
        base = self._base.reset_index(drop=True)
        if not self._data:
            return base
        data_df = pd.DataFrame(
            {k: pd.Series(v, index=self._idx) for k, v in self._data.items()},
        ).reset_index(drop=True)
        return pd.concat([base, data_df], axis=1)


def _compute_fallback_context_from_daily(daily: pd.DataFrame):
    """从 OHLCV 面板构造 ``DataContext``（供 compute fallback 测试/调试）。"""
    from ..factors.context import DataContext

    panel = daily.reset_index(drop=True)
    data: dict[str, np.ndarray] = {}
    for col in panel.columns:
        if col in ("date", "symbol"):
            continue
        if pd.api.types.is_numeric_dtype(panel[col]):
            data[col] = panel[col].to_numpy(dtype=np.float32, copy=False)
    data["__date__"] = pd.to_datetime(panel["date"], errors="coerce").to_numpy(
        dtype="datetime64[ns]"
    )
    data["__symbol__"] = panel["symbol"].astype(str).to_numpy(copy=False)
    return DataContext(
        data=data,
        group_labels=panel["symbol"].to_numpy(copy=False),
        mode="batch",
    )
