"""宏观域的例外——`get_macro_indicator`/`get_macro_series` 的入参用
`indicator_type`/`indicator` 语义过滤而不是标准 symbol 实体列，不是通用
default reader 形状，照抄旧 `data/storage.py` 对应方法的语义（P5 读取切换，
2026-08-06）。域内其余表（cpi_data/gdp_data/bond_yield 等）都是纯日期区间
读取、且方法名要么等于表名要么已由 `View` 的 provider_method 兜底解析，
不需要覆盖。见 docs/plans/data_v2_migration_plan_20260803.md P5。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..mixin import DomainMixin

if TYPE_CHECKING:
    import pandas as pd


class MacroDataMixin(DomainMixin):
    """宏观域的例外。"""

    def get_macro_indicator(
        self: Any,
        indicator_type: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        import pandas as pd  # noqa: PLC0415

        where: dict[str, Any] = {"indicator": indicator_type}
        if end_date:
            where["date"] = (None, end_date)
        if start_date:
            where["date"] = (start_date, end_date) if end_date else (start_date, None)
        df = self.manager.read("macro_indicator", where=where, order_by=["date DESC"])
        if df.empty or "date" not in df.columns:
            return df
        return df.set_index(pd.to_datetime(df["date"]))

    def get_macro_series(
        self: Any,
        indicators: list[str],
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        import pandas as pd  # noqa: PLC0415

        frames = []
        for ind in indicators:
            df = self.get_macro_indicator(ind, start_date, end_date)
            if not df.empty:
                df = df.rename(columns={"value": ind})
                frames.append(df[[ind]])
        if frames:
            return pd.concat(frames, axis=1, join="outer").sort_index()
        return pd.DataFrame()
