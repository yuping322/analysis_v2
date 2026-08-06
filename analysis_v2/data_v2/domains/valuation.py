"""估值域的例外——方法名不等于表名的历史遗留：调用方一律叫
`get_valuation`，实际读的是 `stock_valuation` 表（`get_stock_valuation`
才是 TableDef 名字派生出的默认方法名）。`stock_valuation` 的主键
`[symbol, date]` 本身完全符合通用 default reader 的形状，这里不重新实现
where/去重/日期索引，只是把名字接上。

见 docs/design/data_v2_and_data_download_v2_20260803.md §2.2、§6.1。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..mixin import DomainMixin, _default_reader, _index_code_variants

if TYPE_CHECKING:
    import pandas as pd


class ValuationDataMixin(DomainMixin):
    """估值域的例外。"""

    def get_valuation(
        self: Any,
        symbol: str | list[str] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        from ...schemas.contracts.valuation import TABLES  # noqa: PLC0415

        td = next(t for t in TABLES if t.name == "stock_valuation")
        return _default_reader(td)(
            self, symbol, start_date, end_date, count=count, **kwargs
        )

    def get_index_valuation(
        self: Any,
        index_symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """指数估值——按 index_code 变体过滤，不是标准 symbol 实体列，照抄旧
        `data/storage.py::get_index_valuation`。"""
        import pandas as pd  # noqa: PLC0415

        where: dict[str, Any] = {"index_code": _index_code_variants(index_symbol)}
        if end_date:
            where["date"] = (None, end_date)
        if start_date:
            where["date"] = (start_date, end_date) if end_date else (start_date, None)
        df = self.manager.read("index_valuation", where=where, order_by=["date DESC"])
        if df.empty or "date" not in df.columns:
            return df
        return df.set_index(pd.to_datetime(df["date"]))
