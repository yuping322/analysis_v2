"""MultiIndustry — `IndustryProvider` 协议的 as-of 实现（T5）。

任务要求支持 sw_l1/sw_l2/citic_l1，但仓库目前只有申万（sw）行业分类表
（`industry` 表，schema 里只有 `industry_l1`/`l2`/`l3` 三列，来源固定为
sw），没有中信（citic）行业分类的任何数据源。`MultiIndustry` 因此按
`scheme` 构造参数分流：

  scheme="sw"     真实数据，`level` ∈ {1,2,3} 对应 industry_l1/l2/l3
  scheme="citic"  无数据源，任何调用都抛 `ProviderDataMissing`——不伪造

`industry` 表以 `fetch_date` 分区，一次同步落一份"当时抓到的"快照
（`sync plan=bulk`，不是逐日同步）；as-of 查询按 `fetch_date` 精确匹配，
不在快照之间做插值/前向填充——查询的日期没有落过快照就是真的没有覆盖，
直接失败（任务文档 §3.2 规则 1/2）。
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.core.exceptions import ProviderDataMissing

from ._store import ReadableStore, default_store, to_date_str

_SUPPORTED_SCHEMES = ("sw",)


class MultiIndustry:
    """As-of 行业分类查询（`IndustryProvider` 实现）。"""

    def __init__(self, scheme: str = "sw", store: ReadableStore | None = None) -> None:
        self.scheme = scheme
        self._store = store or default_store()

    def at(self, date: pd.Timestamp, level: int) -> pd.Series:
        if self.scheme not in _SUPPORTED_SCHEMES:
            raise ProviderDataMissing(
                f"scheme={self.scheme!r} 无数据源：仅接入申万(sw)行业分类，"
                "中信(citic)分类未接入，也没有历史版本"
            )
        if level not in (1, 2, 3):
            raise ValueError(f"level 必须是 1/2/3，收到 {level!r}")

        d = pd.Timestamp(date)
        df = self._store.read("industry", where={"fetch_date": to_date_str(d)})
        if df.empty:
            raise ProviderDataMissing(
                f"industry 表在 fetch_date={d.date()} 无快照——超出数据覆盖范围"
            )
        col = f"industry_l{level}"
        result = df.set_index("symbol")[col]
        result.index.name = "symbol"
        return result


__all__ = ["MultiIndustry"]
