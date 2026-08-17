"""股票池 — 常用 universe 过滤。"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from analysis_v2.data.stock_pools import get_stock_pool as _get_real_pool

logger = logging.getLogger(__name__)


def list_pools() -> list[str]:
    return ["HS300", "ZZ500", "ZZ800", "ZZ1000", "SZ50", "A", "AA", "SMALL", "ALL"]


_POOL_REAL_CODES = {
    "HS300": "HS300",
    "ZZ500": "ZZ500",
    "ZZ800": "ZZ800",
    "ZZ1000": "ZZ1000",
    "SZ50": "SZ50",
    "A": "A",
    "AA": "AA",
    "SMALL": "SMALL",
}


def _normalize_factorall_symbol(s: str) -> str:
    """factors_all 里的 instrument 是 .XSHE/.XSHG,转成 core.symbols 的 .SH/.SZ。

    - 600xxx.XSHG → 600xxx.SH
    - 000xxx/002xxx/300xxx/688xxx.XSHE → 000xxx.SZ
    """
    if not isinstance(s, str):
        return s
    base = s.split(".", 1)[0]
    if s.upper().endswith(".XSHG"):
        return f"{base}.SH"
    if s.upper().endswith(".XSHE"):
        return f"{base}.SZ"
    if s.upper().endswith(".SH"):
        return s
    if s.upper().endswith(".SZ"):
        return s
    return f"{base}.SH" if base.startswith("6") else f"{base}.SZ"


def _denormalize_to_factorall(s: str) -> str:
    """core.symbols 的 .SH/.SZ → factors_all 的 .XSHG/.XSHE。"""
    if not isinstance(s, str):
        return s
    base = s.split(".", 1)[0]
    if s.upper().endswith(".SH"):
        return f"{base}.XSHG"
    if s.upper().endswith(".SZ"):
        return f"{base}.XSHE"
    if s.upper().endswith(".XSHG") or s.upper().endswith(".XSHE"):
        return s
    return f"{base}.XSHG" if base.startswith("6") else f"{base}.XSHE"


def _denormalize_for_panel(symbols: set[str], panel: pd.DataFrame) -> set[str]:
    """把 .SH/.SZ 符号转回 panel 索引里的 .XSHE/.XSHG。"""
    if panel is None or len(panel.index) == 0:
        return symbols
    panel_syms = set(panel.index.get_level_values(1).unique())
    out: set[str] = set()
    for s in symbols:
        candidate = _denormalize_to_factorall(s)
        if candidate in panel_syms:
            out.add(candidate)
    return out


def get_pool_symbols(
    pool: str,
    panel: pd.DataFrame | None = None,
    factors_root: Path | None = None,
) -> set[str]:
    """获取股票池的成分股集合(对齐 panel 索引格式)。

    接入 ``analysis_v2.core.symbols.get_stock_pool`` 真实成分数据
    (data_cache/market_data/snapshot/index_components/...)。
    找不到回退到按 market_cap 分位启发式(仅 panel 非空且有 market_cap 时)。
    """
    pool_upper = pool.upper()
    if pool_upper == "ALL":
        if panel is not None:
            return set(panel.index.get_level_values(1).unique())
        return set()

    panel_syms: set[str] = set()
    if panel is not None and isinstance(panel.index, pd.MultiIndex):
        panel_syms = set(panel.index.get_level_values(1).unique())

    real_code = _POOL_REAL_CODES.get(pool_upper)
    if real_code is not None:
        try:
            real_syms = _get_real_pool(real_code, date=None)
        except Exception as e:
            logger.warning(
                "get_stock_pool(%s) failed: %s — fallback to cap quantiles",
                real_code,
                e,
            )
            real_syms = []
        if real_syms:
            normalized = {_normalize_factorall_symbol(s) for s in real_syms}
            if panel_syms:
                return _denormalize_for_panel(normalized, panel)
            return normalized

    if not panel_syms or "market_cap" not in panel.columns:
        return panel_syms

    cap_median = (
        panel["market_cap"].groupby(level=1).median().reindex(list(panel_syms)).dropna()
    )
    if cap_median.empty:
        return panel_syms

    sorted_idx = cap_median.sort_values(ascending=False).index
    n = len(sorted_idx)
    if pool_upper == "HS300":
        return set(sorted_idx[: min(300, n // 4)])
    if pool_upper == "ZZ500":
        return (
            set(sorted_idx[300:800])
            if n >= 800
            else set(sorted_idx[n // 4 : 3 * n // 4])
        )
    if pool_upper == "ZZ1000":
        return (
            set(sorted_idx[300:1300])
            if n >= 1300
            else set(sorted_idx[n // 4 : 3 * n // 4])
        )
    if pool_upper == "SMALL":
        return set(sorted_idx[max(1, n * 3 // 4) :])
    return panel_syms
