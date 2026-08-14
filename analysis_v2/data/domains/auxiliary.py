"""辅助域的例外：两张表的返回类型不是 DataFrame（`TableDef.result_type`
标了 `datetime_index`/`list`），且都有方法名不等于表名派生名字的问题
（`get_st_stocks` 读的是 `st_history` 表）。两条都不是通用 default reader
的形状，照抄 `data/storage.py` 里对应方法的语义。

见 docs/design/data_v2_and_data_download_v2_20260803.md §2.2、§6.1。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from ..mixin import DomainMixin, _symbol_variants, _warn_if_never_downloaded

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import pandas as pd


class AuxiliaryDataMixin(DomainMixin):
    """辅助域的例外。"""

    def get_trading_calendar(
        self: Any,
        start_date: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
    ) -> pd.DatetimeIndex:
        import pandas as pd  # noqa: PLC0415

        from ...schemas.contracts.auxiliary import TABLES  # noqa: PLC0415

        td = next(t for t in TABLES if t.name == "trading_calendar")
        df = self.manager.read(td.name)
        if df.empty:
            _warn_if_never_downloaded(self.manager, td)
            return pd.DatetimeIndex([])

        # 只保留开市日。2026-08-14 修：这里原来把每一行的 date 都返回，**完全
        # 不看 `is_trading_day` 这一列**——而两个源都老老实实写了它
        # （tushare `is_open == 1`，akshare 按新浪开市日列表补齐 True/False）。
        # 于是这个叫 `get_trading_calendar` 的函数会把周末和节假日一起返回：
        # 实测 `get_trading_calendar("2026-01-01", "2026-01-31")` 返回 **31 天**，
        # 含 9 个周末和元旦。
        #
        # 十几个调用点（signals/calendar.py、market_breadth.py、factor_batch
        # 的日期门控等）都把返回值当交易日用。旧因子缓存里存在 `2025-01-01`
        # （元旦）这个日期目录，就是这条路径喂出来的。
        #
        # 老数据可能没有这一列，那种情况维持原样（返回全部）并留一条日志，
        # 不静默降级。
        if "is_trading_day" in df.columns:
            open_flag = df["is_trading_day"].astype("boolean").fillna(value=False)
            df = df[open_flag]
        else:
            logger.warning(
                "trading_calendar 没有 is_trading_day 列，无法区分开市/休市，"
                "返回的是区间内全部日期（含周末）；重新同步该表可修复："
                "analysis-v2 data sync --tables trading_calendar"
            )
        if start_date:
            df = df[df["date"] >= pd.Timestamp(start_date)]
        if end_date:
            df = df[df["date"] <= pd.Timestamp(end_date)]
        result = pd.DatetimeIndex(df["date"]).sort_values().unique()
        if count is not None:
            result = result[-count:]
        return result

    def get_st_stocks(self: Any) -> list[str]:
        from ...schemas.contracts.concept import TABLES  # noqa: PLC0415

        td = next(t for t in TABLES if t.name == "st_history")
        df = self.manager.read(td.name)
        if df.empty:
            _warn_if_never_downloaded(self.manager, td)
            return []
        result: list[str] = df[df["is_st"]]["symbol"].unique().tolist()
        return result

    def get_stock_info(self: Any, symbol: str) -> dict:
        """返回 dict 而不是 DataFrame——照抄旧 `storage.py::get_stock_info`
        （含其字段缺口：`industry`/`delist_date`/`special_name` 本就是硬编码
        空值，不是这次迁移引入的缺失）。"""
        from ...schemas.contracts.auxiliary import TABLES  # noqa: PLC0415

        td = next(t for t in TABLES if t.name == "stock_info")
        df = self.manager.read(td.name, where={"symbol": _symbol_variants(symbol)})
        if df.empty:
            _warn_if_never_downloaded(self.manager, td)
            return {}
        row = df.iloc[0]
        return {
            "name": row.get("name", ""),
            "industry": "",
            "list_date": row.get("list_date", None),
            "delist_date": None,
            "special_name": None,
        }
