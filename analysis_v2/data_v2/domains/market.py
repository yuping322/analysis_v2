"""行情域的例外——默认编排覆盖不了的部分。

见 docs/design/data_v2_and_data_download_v2_20260803.md §2.2、§6.1。
`stock_daily` 的 schema/主键仍在 `schemas/contracts/market_data.py`（双跑期的
必要妥协，见设计文档 §2.2.1）；这里只放 `TableDef` 表达不了的取数编排。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...data_download_v2.writer import write_table
from ..mixin import DomainMixin

if TYPE_CHECKING:
    from ...core.store.manager import StoreManager
    from ...data_download_v2.context import FetchContext
    from ...data_download_v2.source import DownloadSource

_STOCK_DAILY_ADJUST_TYPES = ("none", "qfq", "hfq")


class MarketDataMixin(DomainMixin):
    """行情域的例外。"""

    @staticmethod
    def fetch_stock_daily(
        source: DownloadSource, manager: StoreManager, ctx: FetchContext
    ) -> int:
        """三种复权都要——默认编排（单次 fetch + write）不够用。

        每种复权对 Source 发一次请求（qfq/hfq 走 pro_bar，见
        data_v2/sources/tushare.py），分别写入同一张表（主键含 adjust，
        互不覆盖）。真实凭证验证：none/qfq 通过；hfq 与 qfq 走同一段代码、
        只有 adjust 字面量不同，未独立发起真实请求验证（当次会话撞上
        Tushare 账号 IP 配额），见
        docs/plans/data_v2_migration_plan_20260803.md P2 执行记录。
        """
        from ...schemas.contracts.market_data import TABLES  # noqa: PLC0415

        td = next(t for t in TABLES if t.name == "stock_daily")
        total = 0
        for adjust in _STOCK_DAILY_ADJUST_TYPES:
            raw = source.fetch(
                "stock_daily", ctx.start, ctx.end, ctx.symbols, adjust=adjust
            )
            total += write_table(manager, td, raw)
        return total
