"""公司事件域的例外——`get_repurchase_data` 带 symbol 后缀归一化 transform，
照抄旧 `data/storage.py::get_repurchase_data` 的语义（P5 读取切换，
2026-08-06）。见 docs/plans/data_v2_migration_plan_20260803.md P5。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..mixin import DomainMixin, _infer_exchange_suffix, _symbol_variants

if TYPE_CHECKING:
    import pandas as pd


class CorporateEventDataMixin(DomainMixin):
    """公司事件域的例外。"""

    def get_repurchase_data(
        self: Any,
        symbol: str | None = None,
        end_date: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        import pandas as pd  # noqa: PLC0415

        where: dict[str, Any] = {}
        if symbol is not None:
            where["symbol"] = _symbol_variants(symbol)
        if end_date:
            where["announce_date"] = (None, end_date)
        try:
            df = self.manager.read(
                "repurchase", where=where, order_by=["announce_date DESC"]
            )
        except Exception:
            return pd.DataFrame()
        if df.empty:
            return df
        if "symbol" in df.columns:
            df["symbol"] = df["symbol"].apply(_infer_exchange_suffix)
        if "announce_date" in df.columns:
            return df.set_index(pd.to_datetime(df["announce_date"]))
        return df
