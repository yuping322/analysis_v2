"""Unified OHLCV loader — delegates to FactorCache for all OHLCV data."""

from __future__ import annotations

import pandas as pd

from analysis_v2.core.factor_cache import FactorCache

_CACHE: FactorCache | None = None


def list_available_pools() -> list[str]:
    from analysis_v2.ml.platform.data.universe import list_pools

    return list_pools()


def load_ohlcv_panel(
    start="2021-01-01", end="2026-07-01", *, pool=None, include_turnover=True
):
    global _CACHE
    if _CACHE is None:
        _CACHE = FactorCache()
    panels = _CACHE.load_market_panel(start, end)
    if not include_turnover:
        panels.pop("turnover_rate", None)
    if pool is not None and pool.upper() not in ("ALL", "NONE", ""):
        from analysis_v2.data.stock_pools import get_stock_pool

        pm = {
            "HS300": "HS300",
            "CSI300": "HS300",
            "ZZ500": "ZZ500",
            "CSI500": "ZZ500",
            "ZZ800": "ZZ800",
            "ZZ1000": "ZZ1000",
            "CSI1000": "ZZ1000",
            "SZ50": "SZ50",
        }
        code = pm.get(pool.upper(), pool.upper())
        syms = {s.lower() for s in get_stock_pool(code, date=None)}
        panels = {
            k: v[v.columns.intersection(syms)]
            for k, v in panels.items()
            if isinstance(v, pd.DataFrame)
        }
    return panels


__all__ = ["list_available_pools", "load_ohlcv_panel"]
