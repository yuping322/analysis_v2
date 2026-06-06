"""股票池 — 常用 universe 过滤。"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def list_pools() -> list[str]:
    return ["HS300", "ZZ500", "ZZ1000", "ALL", "SMALL"]


def _load_pool_symbols_from_csv() -> dict[str, set[str]] | None:
    """尝试从 data_cache 读取已知池成分股。

    失败时回退到按 market_cap 大致划分的简单启发式。
    """
    return None


def get_pool_symbols(
    pool: str,
    panel: pd.DataFrame | None = None,
    factors_root: Path | None = None,
) -> set[str]:
    """获取股票池的成分股集合。

    简化实现：
    - HS300 / ZZ500 / ZZ1000 / SMALL: 按全 A 池按 market_cap 分位近似划分
    - ALL: 不做过滤

    真实生产环境应接入 stock_pool.py 的池数据。这里提供 80/20 近似分位
    以便 alpha_lab 独立运行。
    """
    if pool.upper() == "ALL":
        if panel is not None:
            return set(panel.index.get_level_values(1).unique())
        return set()

    if panel is None or "market_cap" not in panel.columns:
        logger.warning("No panel or no market_cap, pool filter falls back to all symbols")
        return (
            set(panel.index.get_level_values(1).unique())
            if panel is not None
            else set()
        )

    syms = panel.index.get_level_values(1).unique()
    cap_median = (
        panel["market_cap"].groupby(level=1).median().reindex(syms).dropna()
    )
    if cap_median.empty:
        return set(syms)

    cap_median_sorted = cap_median.sort_values(ascending=False)
    sorted_idx = cap_median_sorted.index
    n = len(sorted_idx)

    if pool.upper() == "HS300":
        return set(sorted_idx[: min(300, n // 4)])
    if pool.upper() == "ZZ500":
        if n < 800:
            return set(sorted_idx[n // 4 : n // 4 + min(500, n // 2)])
        return set(sorted_idx[300:800])
    if pool.upper() == "ZZ1000":
        if n < 1300:
            return set(sorted_idx[n // 4 : 3 * n // 4])
        return set(sorted_idx[300:1300])
    if pool.upper() == "SMALL":
        cutoff = max(1, n * 3 // 4)
        return set(sorted_idx[cutoff:])

    return set(syms)


POOL_SYMBOLS = list_pools()
