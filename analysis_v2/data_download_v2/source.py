"""DownloadSource：一个外部数据源的稳定抽象。

见 docs/design/data_v2_and_data_download_v2_20260803.md §4。只做远程调用，
不读写 data_cache/，不做跨源 fallback、增量判断、派生列计算——那些是引擎
（engine.py）和 domains/ 例外的职责。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd


@runtime_checkable
class DownloadSource(Protocol):
    """`data_v2/sources/<source>.py` 里的具体源实现这个协议。"""

    name: str

    def fetch(
        self,
        table: str,
        start: str | None,
        end: str | None,
        symbols: Sequence[str] | None,
        adjust: str | None = None,
    ) -> pd.DataFrame:
        """返回供应商原样字段的 DataFrame；不做字段重命名以外的业务变换。

        `adjust` 是通用维度（不是表名），只有价格类表需要——供应商是否支持、
        怎么请求由具体 Source 决定；不需要复权维度的表忽略这个参数。
        """
        ...
