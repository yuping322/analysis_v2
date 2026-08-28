"""AShareStatus — `SecurityStatusProvider` 协议的 as-of 实现（T5）。

只对**真正具备历史 PIT 语义**的字段建模：某 symbol 在给定日期是否已经
上市 / 已经退市（来自 `stock_info.list_date` / `delist_date`，这两个
日期是静态事实，不随查询日期变化，用它们判定任意历史日期的上市状态不
构成前视偏差）。

ST / *ST / 停牌状态**不在这里**：`stock_info.special_name` 只是抓取那
一刻（fetch_date）的当前状态，没有逐日历史版本——拿它去回答"某支股票在
2023-05-10 是不是 ST"本身就是一次伪造的 as-of 查询，会静默引入前视偏差，
这正是本任务要杜绝的问题（见
`docs/plans/backend_tasks/T5_pit_providers.md` §3.2 规则 1/2）。数据源
接入前，`AShareUniverse` 的 `exclude_st`/`exclude_suspended` 排除项遇到
就直接抛 `ProviderDataMissing`，不会假装可用——见 `universe.py` 模块
docstring。
"""

from __future__ import annotations

from enum import IntEnum

import pandas as pd

from analysis_v2.core.exceptions import ProviderDataMissing

from ._store import ReadableStore, default_store


class SecurityStatus(IntEnum):
    """`AShareStatus.at()` 返回的状态码——只覆盖有真实 PIT 数据源支撑的维度。"""

    LISTED = 0
    PRE_LISTING = 1
    DELISTED = 2


class AShareStatus:
    """As-of 上市/退市状态查询（`SecurityStatusProvider` 实现）。"""

    def __init__(self, store: ReadableStore | None = None) -> None:
        self._store = store or default_store()

    def at(self, date: pd.Timestamp) -> pd.Series:
        d = pd.Timestamp(date)
        info = self._store.read("stock_info")
        if info.empty:
            msg = "stock_info 无数据，无法计算上市/退市状态"
            raise ProviderDataMissing(msg)
        info = info.sort_values("fetch_date").drop_duplicates("symbol", keep="last")

        earliest = info["list_date"].min()
        if pd.isna(earliest):
            msg = "stock_info.list_date 全部缺失"
            raise ProviderDataMissing(msg)
        today = pd.Timestamp.today().normalize()
        if d < earliest or d > today:
            raise ProviderDataMissing(
                f"date={d.date()} 超出可判定范围 [{earliest.date()}, {today.date()}]"
            )

        idx = info.set_index("symbol")
        status = pd.Series(int(SecurityStatus.LISTED), index=idx.index, dtype="int64")
        status[idx["list_date"] > d] = int(SecurityStatus.PRE_LISTING)
        status[idx["delist_date"].notna() & (idx["delist_date"] <= d)] = int(
            SecurityStatus.DELISTED
        )
        status.index.name = "symbol"
        return status


__all__ = ["AShareStatus", "SecurityStatus"]
