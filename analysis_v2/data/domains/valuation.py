"""估值域的例外。

`get_valuation`（历史遗留：调用方一律叫 `get_valuation`，实际读的是
`stock_valuation` 表）已于 2026-09-02 删除——`stock_valuation.
provider_method="get_valuation"` 且没有第二张表共用这个名字（唯一对应），
`View._provider_method_index` 的兜底解析本来就会把 `get_valuation` 直接
路由到通用 `_default_reader(stock_valuation)`，这里的覆盖只是把默认解析
路径重新实现了一遍、结果完全等价（2026-09-02 实测 `df.equals()` 为
True，含 `count=` 参数），是可证明的死代码。见
docs/design/table_contract_dispatch_consolidation_20260902.md Step 6a。

见 docs/design/data_v2_and_data_download_v2_20260803.md §2.2、§6.1。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..mixin import DomainMixin, _index_code_variants

if TYPE_CHECKING:
    import pandas as pd


class ValuationDataMixin(DomainMixin):
    """估值域的例外。"""

    def get_index_valuation(
        self: Any,
        index_symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """指数估值——按 index_code 变体过滤，不是标准 symbol 实体列，照抄旧
        `data/storage.py::get_index_valuation`。"""
        import pandas as pd

        where: dict[str, Any] = {"index_code": _index_code_variants(index_symbol)}
        if end_date:
            where["date"] = (None, end_date)
        if start_date:
            where["date"] = (start_date, end_date) if end_date else (start_date, None)
        df = self.manager.read("index_valuation", where=where, order_by=["date DESC"])
        if df.empty or "date" not in df.columns:
            return df
        return df.set_index(pd.to_datetime(df["date"]))
