"""一个源一个文件——见 docs/design/data_v2_and_data_download_v2_20260803.md §4。"""

from __future__ import annotations

import inspect
from functools import lru_cache
from typing import Any


@lru_cache(maxsize=None)
def _accepts_manager(fn: Any) -> bool:
    """这个 fetcher 的签名里有没有 `manager` 参数。

    `_DOMAIN_FETCHERS` 里的函数签名并不统一：绝大多数是
    `(source, [pro,] start, end, symbols, adjust)`，少数需要"先读已落盘的
    上游表才知道该请求什么"的表（`concept_member`/`convert_bond_hist`）
    额外声明 `manager`。分发时按签名决定传不传，避免给不接受这个参数的
    函数硬塞 kwarg。
    """
    try:
        return "manager" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
