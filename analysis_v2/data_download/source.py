"""DownloadSource：一个外部数据源的稳定抽象。

见 docs/design/data_v2_and_data_download_v2_20260803.md §4。只做远程调用，
不读写 data_cache/，不做跨源 fallback、增量判断、派生列计算——那些是引擎
（engine.py）和 domains/ 例外的职责。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd


@runtime_checkable
class DownloadSource(Protocol):
    """`data/sources/<source>.py` 里的具体源实现这个协议。"""

    name: str

    def fetch(
        self,
        table: str,
        start: str | None,
        end: str | None,
        symbols: Sequence[str] | None,
        adjust: str | None = None,
        manager: Any = None,
    ) -> pd.DataFrame:
        """返回供应商原样字段的 DataFrame；不做字段重命名以外的业务变换。

        `adjust` 是通用维度（不是表名），只有价格类表需要——供应商是否支持、
        怎么请求由具体 Source 决定；不需要复权维度的表忽略这个参数。

        `manager` 是**只读**的 `StoreManager`，给少数需要"先读已落盘的上游表
        才知道该请求什么"的表用：symbols 为空时，从上游表里读出真正要遍历的
        代码列表，再逐个请求。这类跨表依赖是取数的输入解析，不是本地计算，
        不违反"Source 只做远程调用"的约定；Source 不得用它写入。绝大多数表
        用不到，忽略即可。具体哪些表属于这类，由 Source 侧对应的 fetcher
        自己声明（签名里带不带 `manager`），本文件不认识任何表名。

        2026-08-12 补：这个参数此前不存在，而已经有 32 个 fetcher 在签名里
        写了 `manager`——于是它们永远收到默认值 None，需要跨表依赖的那张表
        因此每次同步静默写 0 行（symbols 为空、又没有 manager 可回退）。

        向后兼容：这是可选扩展参数。`engine.py` 按 Source 的 `fetch` 签名
        决定传不传，签名里没有它的老实现照旧工作。
        """
        ...
