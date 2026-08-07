"""股票池解析——已迁到 `analysis_v2.core.stock_pools`（P6，2026-08-07）。

原来放在 `data/` 是为了避开 `core → data` 的反向依赖（`get_stock_pool()`
当时要靠 `analysis_v2.data` 的便捷 API 拉指数成份股）。P6 把
`DataSourceContext` 搬进 `core/data_context.py` 后，这个理由已经不成立
——`core.stock_pools` 现在直接用 `core.data_context.DataSourceContext`，
不再需要绕道 `analysis_v2.data` 包。这里保留 re-export，11 处
`from analysis_v2.data.stock_pools import ...`/`from analysis_v2.data
import get_stock_pool` 等调用点不需要跟着改。
"""

from __future__ import annotations

from ..core.stock_pools import (
    get_commercial_symbols,
    get_stock_pool,
    resolve_symbol_scope,
)

__all__ = ["get_commercial_symbols", "get_stock_pool", "resolve_symbol_scope"]
