"""FetchContext：一次下载任务的范围参数。

刻意精简：`symbol_batches`/`trading_days` 等编排 helper 留给 P4 迁移真实
domain（例如某张行情表按复权类型拆多次请求、大批量 symbol 分批）时按需
补上，不在骨架阶段预先实现未经真实表验证的规则。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class FetchContext:
    start: str | None = None
    end: str | None = None
    symbols: Sequence[str] | None = None
