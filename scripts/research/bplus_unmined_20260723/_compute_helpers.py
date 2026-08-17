"""为 phase_a_chip / phase_a_cpv 等无缓存目标因子提供现场算 helper。"""

from __future__ import annotations

import pandas as pd

from analysis_v2.core import FactorCache


def _hs300_sample(n: int = 100) -> list[str]:
    """HS300 前 n 只 (按字母序, 确定性可复现)."""
    from _universes import _hs300_symbols

    return _hs300_symbols()[:n]


def load_market_subset(
    symbols: list[str], start: str, end: str
) -> dict[str, pd.DataFrame]:
    """从 cache.load_market_panel 取 symbols 子集, 全部 lowercase 对齐。"""
    cache = FactorCache()
    panel = cache.load_market_panel(start, end)
    keep = [
        s for s in symbols if s.lower() in {c.lower() for c in panel["close"].columns}
    ]
    keep_lc = [s.lower() for s in keep]
    return {k: df.reindex(columns=keep_lc) for k, df in panel.items()}


def compute_cgo_batch(
    symbols_lc: list[str], end_date: str, start_date: str, window: int = 100
) -> pd.DataFrame:
    """现场算 CGO (panel: date × symbol). 调 CGOComputeBatchFactor._cgo_for_series."""
    from analysis_v2.factors.capital_gain_overhang import CGOComputeBatchFactor

    cache = FactorCache()
    panel = cache.load_market_panel(start_date, end_date)
    keep = [s for s in symbols_lc if s in {c.lower() for c in panel["close"].columns}]
    closes = panel["close"].reindex(columns=keep)
    amounts = panel["amount"].reindex(columns=keep) if "amount" in panel else None
    vols = panel["volume"].reindex(columns=keep) if "volume" in panel else None
    turns = (
        panel["turnover_rate"].reindex(columns=keep)
        if "turnover_rate" in panel
        else None
    )
    if any(x is None for x in (amounts, vols, turns)):
        msg = "缺少 amount/volume/turnover_rate, 无法算 CGO"
        raise RuntimeError(msg)

    factor = CGOComputeBatchFactor()
    out: dict[str, pd.Series] = {}
    for sym in keep:
        c = closes[sym].dropna()
        if len(c) < window:
            continue
        idx = c.index
        s = factor._cgo_for_series(
            c.astype(float),
            amounts[sym].reindex(idx).astype(float),
            vols[sym].reindex(idx).astype(float),
            turns[sym].reindex(idx).astype(float),
            window=window,
        )
        out[sym] = s
    if not out:
        return pd.DataFrame()
    return pd.concat(out, axis=1).loc[:end_date]
