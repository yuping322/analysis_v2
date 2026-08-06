"""交易事件域的例外——方法名不等于表名、或单点日期/回退查询不是通用
default reader 形状的读取覆盖，逐个照抄旧 `data/storage.py` 对应方法的
语义（P5 读取切换，2026-08-06）。
见 docs/plans/data_v2_migration_plan_20260803.md P5。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..mixin import DomainMixin, _infer_exchange_suffix, _symbol_variants

if TYPE_CHECKING:
    import pandas as pd


class TradingEventDataMixin(DomainMixin):
    """交易事件域的例外。"""

    def get_dragon_tiger_list(self: Any, date: str) -> pd.DataFrame:
        df = self.manager.read("dragon_tiger", where={"date": date})
        if df.empty:
            return df
        df = df.copy()
        if "symbol" in df.columns:
            df["symbol"] = df["symbol"].apply(_infer_exchange_suffix)
        return df

    def get_block_deal(
        self: Any,
        symbol: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        where: dict[str, Any] = {}
        if symbol is not None:
            where["symbol"] = _symbol_variants(symbol)
        if end_date:
            where["date"] = (None, end_date)
        if start_date:
            where["date"] = (start_date, end_date) if end_date else (start_date, None)
        try:
            df = self.manager.read("block_trade", where=where, order_by=["date DESC"])
        except Exception:
            import pandas as pd  # noqa: PLC0415

            return pd.DataFrame()
        if df.empty:
            return df
        df = df.copy()
        if "symbol" in df.columns:
            df["symbol"] = df["symbol"].apply(_infer_exchange_suffix)
        return df

    def get_block_deal_summary(self: Any, date: str) -> pd.DataFrame:
        return self.manager.read("block_trade", where={"date": date})

    def get_call_auction(self: Any, symbol: str, date: str) -> pd.DataFrame:
        """`call_auction` 表当前无任何真实数据源（Tushare 权限不足、AKShare
        无对应实现，见 docs/plans/data_v2_migration_plan_20260803.md P4），
        旧 `StorageDataSource` 本身也一直硬编码返回空——这里维持同样的
        "无数据"语义，不是本次引入的缺口。"""
        import pandas as pd  # noqa: PLC0415

        return pd.DataFrame()

    def get_limit_up_pool(self: Any, date: str, pool_type: str = "today") -> pd.DataFrame:
        try:
            df = self.manager.read("limit_up_pool", where={"date": date})
            if not df.empty:
                return df
        except Exception:
            pass
        df = self.manager.read("limit_data", where={"date": date})
        if df.empty:
            return df
        return df[df["limit_type"].fillna("").str.lower().isin(["up", "涨停", ""])]

    def get_limit_down_pool(self: Any, date: str) -> pd.DataFrame:
        try:
            df = self.manager.read("limit_down_pool", where={"date": date})
            if not df.empty:
                return df
        except Exception:
            pass
        df = self.manager.read("limit_data", where={"date": date})
        if df.empty:
            return df
        return df[df["limit_type"].fillna("").str.lower().isin(["down", "跌停", ""])]
