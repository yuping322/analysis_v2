"""财务域的例外——`get_financial(symbol, table, period)` 有两条通用
default reader 表达不了的表级语义（照抄 `data/storage.py::get_financial`）：

1. 表名不是 TableDef.name 本身，是 `financial_{table}` 拼出来的
   （`table` 参数取值 income/balance/cashflow）。
2. `period` 不是单纯的等值过滤：非 "ttm" 时先按 `report_type == period`
   过滤，过滤后为空则退化成不过滤的全量结果（同一份数据可能只有另一种
   report_type，不能因为请求的 period 没数据就直接判"没有"）。

见 docs/design/data_v2_and_data_download_v2_20260803.md §2.2、§6.1。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..mixin import DomainMixin, _symbol_variants, _warn_if_never_downloaded

if TYPE_CHECKING:
    import pandas as pd


class FinancialDataMixin(DomainMixin):
    """财务域的例外。"""

    def get_financial(
        self: Any,
        symbol: str | None = None,
        table: str = "income",
        period: str = "quarterly",
    ) -> pd.DataFrame:
        import pandas as pd  # noqa: PLC0415

        from ...schemas.contracts.financial import TABLES  # noqa: PLC0415

        tbl_name = f"financial_{table}"
        td = next(t for t in TABLES if t.name == tbl_name)

        where: dict[str, Any] = {}
        if symbol is not None:
            where["symbol"] = _symbol_variants(symbol)
        if period != "ttm":
            where["report_type"] = period
        df = self.manager.read(td.name, where=where)
        if df.empty and period != "ttm":
            where.pop("report_type", None)
            df = self.manager.read(td.name, where=where)
        if df.empty:
            _warn_if_never_downloaded(self.manager, td)
            return df

        dedup_cols = [c for c in td.primary_key if c in df.columns]
        df = df.sort_values("report_date").drop_duplicates(
            subset=dedup_cols or ["report_date"], keep="last"
        )
        return df.set_index(pd.to_datetime(df["report_date"]))

    def get_financial_batch(
        self: Any,
        symbols: list[str],
        table: str = "income",
        period: str = "quarterly",
    ) -> dict[str, pd.DataFrame]:
        """多 symbol 批量版 `get_financial`，返回 dict[symbol, DataFrame]——
        照抄旧 `data/storage.py::get_financial_batch`，跟 `get_valuation`/
        `get_stock_daily` 的扁平面板返回约定不同，是这张表历史上的既有形状，
        不在这次迁移里统一。"""
        from ...schemas.contracts.financial import TABLES  # noqa: PLC0415

        tbl_name = f"financial_{table}"
        td = next(t for t in TABLES if t.name == tbl_name)

        all_variants: list[str] = []
        for sym in symbols:
            all_variants.extend(_symbol_variants(sym))
        where: dict[str, Any] = {"symbol": list(dict.fromkeys(all_variants))}
        if period != "ttm":
            where["report_type"] = period
        df = self.manager.read(td.name, where=where, order_by=["report_date DESC"])
        if df.empty and period != "ttm":
            where.pop("report_type", None)
            df = self.manager.read(td.name, where=where, order_by=["report_date DESC"])
        if df.empty:
            return {}
        result: dict[str, pd.DataFrame] = {}
        for sym in symbols:
            sym_df = df[df["symbol"].isin(_symbol_variants(sym))]
            if not sym_df.empty:
                result[sym] = sym_df
        return result
