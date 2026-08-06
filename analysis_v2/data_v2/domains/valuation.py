"""估值域的例外——方法名不等于表名的历史遗留：调用方一律叫
`get_valuation`，实际读的是 `stock_valuation` 表（`get_stock_valuation`
才是 TableDef 名字派生出的默认方法名）。`stock_valuation` 的主键
`[symbol, date]` 本身完全符合通用 default reader 的形状，这里不重新实现
where/去重/日期索引，只是把名字接上。

见 docs/design/data_v2_and_data_download_v2_20260803.md §2.2、§6.1。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..mixin import DomainMixin, _default_reader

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
