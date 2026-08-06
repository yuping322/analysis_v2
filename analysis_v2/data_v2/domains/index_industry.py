"""行业/指数域的例外——方法名不等于表名、或返回类型不是标准 DataFrame 的
读取覆盖，逐个照抄旧 `data/storage.py` 对应方法的语义（P5 读取切换，
2026-08-06）。见 docs/plans/data_v2_migration_plan_20260803.md P5。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..mixin import (
    DomainMixin,
    _index_code_variants,
    _symbol_variants,
    _warn_if_never_downloaded,
)

if TYPE_CHECKING:
    import pandas as pd


class IndexIndustryDataMixin(DomainMixin):
    """行业/指数域的例外。"""

    def get_industry_classification(
        self: Any, symbols: list[str], level: str = "sw_l1"
    ) -> pd.DataFrame:
        from ...schemas.contracts.index_industry import TABLES  # noqa: PLC0415

        td = next(t for t in TABLES if t.name == "industry")
        df = self.manager.read(td.name)
        if df.empty:
            _warn_if_never_downloaded(self.manager, td)
            return df
        all_variants: list[str] = []
        for sym in symbols:
            all_variants.extend(_symbol_variants(sym))
        matched = df[df["symbol"].isin(all_variants)].copy()
        if matched.empty:
            return matched
        cols = ["symbol", "industry_l1", "industry_l2", "industry_l3", "source"]
        available = [c for c in cols if c in matched.columns]
        return matched[available]

    def get_industry_list(self: Any, level: str = "sw_l1") -> list[str]:
        from ...schemas.contracts.index_industry import TABLES  # noqa: PLC0415

        td = next(t for t in TABLES if t.name == "industry")
        df = self.manager.read(td.name)
        if df.empty:
            _warn_if_never_downloaded(self.manager, td)
            return []
        col = {"sw_l1": "industry_l1", "sw_l2": "industry_l2", "sw_l3": "industry_l3"}.get(
            level, "industry_l1"
        )
        if col not in df.columns:
            return []
        result: list[str] = df[col].unique().tolist()
        return result

    def get_stock_industry(self: Any, symbol: str) -> dict:
        from ...schemas.contracts.index_industry import TABLES  # noqa: PLC0415

        td = next(t for t in TABLES if t.name == "industry")
        df = self.manager.read(td.name, where={"symbol": _symbol_variants(symbol)})
        if df.empty:
            _warn_if_never_downloaded(self.manager, td)
            return {}
        row = df.iloc[0]
        return {
            "industry": row.get("industry_l1", ""),
            "industry_l2": row.get("industry_l2", ""),
            "industry_l3": row.get("industry_l3", ""),
        }

    def get_index_components(self: Any, index_symbol: str, date: str) -> list[str]:
        index_codes = [index_symbol]
        if "." not in index_symbol:
            index_codes.extend([f"{index_symbol}.SH", f"{index_symbol}.SZ"])

        def _read_for_date(query_date: str) -> list[str]:
            for code in index_codes:
                df = self.manager.read(
                    "index_components", where={"index_code": code, "date": query_date}
                )
                if not df.empty:
                    matched: list[str] = df["symbol"].tolist()
                    return matched
            return []

        if date:
            result = _read_for_date(date)
            if result:
                return result

        latest_date = self.manager.latest_partition_value("index_components")
        if latest_date and latest_date != date:
            result = _read_for_date(latest_date)
            if result:
                return result
        return []

    def get_index_weight(self: Any, index_symbol: str, date: str) -> pd.DataFrame:
        """指数成分权重——单点日期 + index_code 过滤，不是 start/end 区间，
        照抄旧 `storage.py::get_index_weight`。"""
        where: dict[str, Any] = {"index_code": _index_code_variants(index_symbol)}
        if date:
            where["date"] = date
        return self.manager.read("index_weight", where=where, order_by=["date DESC"])

    def get_industry_daily(
        self: Any,
        industry_name: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        import pandas as pd  # noqa: PLC0415

        where: dict[str, Any] = {"industry_name": industry_name}
        if end_date:
            where["date"] = (None, end_date)
        if start_date:
            where["date"] = (start_date, end_date) if end_date else (start_date, None)
        df = self.manager.read("industry_daily", where=where, order_by=["date DESC"])
        if df.empty:
            return df
        df = df.sort_values("date").drop_duplicates(subset="date", keep="last")
        return df.set_index(pd.to_datetime(df["date"]))
