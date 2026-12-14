"""把新栈 `data/sources/` 的 Source 包成 data_quality 期待的旧 adapter 形状。

## 为什么需要这一层

`data_quality/` 的多源交叉对拍（`compare`/`trust`/`validation`/`spot_check`）
是按旧栈 adapter 的接口写的：拿一个对象，调它的 `get_stock_daily(symbol,
start_date=..., end_date=...)` 这类**按方法名区分表**的接口。

新栈 Source 的接口形状不同——`fetch(table, start, end, symbols)`，**表名是
参数**，一个方法覆盖全部表。

## 方法名 → 表名怎么来的

复用 `schemas` 契约层已有的 `CacheTable.provider_method`，按表名排序稳定派生。
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)


def _method_to_table() -> dict[str, str]:
    """`provider_method` → 表名。由 schemas 契约层按表名排序稳定派生，不手写。"""
    from analysis_v2.schemas import TABLES

    out: dict[str, str] = {}
    for name, table in sorted(TABLES.list_all().items()):
        if table.provider_method:
            out.setdefault(table.provider_method, name)
    return out


def _infer_start_date(end_date: str | None, count: int) -> str:
    """根据 end_date 和 count 推算一个足够覆盖 count 个交易日的起始日期。"""
    if end_date:
        try:
            end_dt = datetime.strptime(end_date[:10], "%Y-%m-%d").replace(
                tzinfo=timezone.utc
            )
        except ValueError:
            end_dt = datetime.now(timezone.utc)
    else:
        end_dt = datetime.now(timezone.utc)
    lookback_days = max(int(count) * 3, 14)
    return (end_dt - timedelta(days=lookback_days)).strftime("%Y-%m-%d")


class _SourceAdapter:
    """把一个新栈 Source 包成"有一堆 get_xxx 方法"的对象。"""

    def __init__(self, name: str, source: Any) -> None:
        self.name = name
        self._source = source

    def is_available(self) -> bool:
        probe = getattr(self._source, "validate_token", None)
        if probe is None:
            return True
        try:
            probe()
        except Exception as e:
            logger.debug("%s unavailable: %s", self.name, e)
            return False
        return True

    def __getattr__(self, method: str) -> Callable[..., pd.DataFrame]:
        if not method.startswith("get_"):
            raise AttributeError(method)
        table = _method_to_table().get(method)
        if table is None:
            msg = f"{self.name}: 没有表声明 provider_method={method!r}"
            raise NotImplementedError(msg)

        def _call(
            symbol: str | None = None,
            *,
            start_date: str | None = None,
            end_date: str | None = None,
            count: int | None = None,
            adjust: str | None = None,
            **_ignored: Any,
        ) -> pd.DataFrame:
            effective_start = start_date
            if effective_start is None and count is not None and count > 0:
                effective_start = _infer_start_date(end_date, count)
            symbols = [symbol] if symbol else None
            df = self._source.fetch(table, effective_start, end_date, symbols, adjust)
            if df is None:
                return pd.DataFrame()
            if count is not None and count > 0 and len(df) > count:
                return df.tail(count)
            return df

        _call.__name__ = method
        return _call


def build_new_stack_sources() -> dict[str, Callable[[], Any]]:
    """新栈可用源的构造器表：`{源名: () -> _SourceAdapter}`。"""
    from analysis_v2.data.sources.akshare import (
        AKShareSinaSource,
    )
    from analysis_v2.data.sources.tushare import TushareSource

    return {
        "akshare": lambda: _SourceAdapter("akshare", AKShareSinaSource()),
        "tushare": lambda: _SourceAdapter("tushare", TushareSource()),
    }
