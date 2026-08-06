"""Windowed VPT (Volume Price Trend) factor — cross-sectional panel function.

VPT(window) = rolling_sum(ΔP/P × volume) / rolling_sum(volume) over ``window`` days.
Best-performing alpha factor from research/etf_to_stock_beta_alpha/ (v19 conclusion).

Registered in FactorRegistry so FactorCache can compute and cache it.

Usage:
    from analysis_v2.core import FactorCache
    cache = FactorCache()
    vpt20 = cache.get("vpt_windowed_20", "2026-01-01", "2026-07-01")
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import pandas as pd

from .base import DEFAULT_COUNT, FactorBase, FactorRegistry


def _compute_vpt_windowed(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    window: int,
) -> pd.DataFrame:
    """Compute windowed VPT = rolling sum of (pct_chg × volume) / rolling sum of volume."""
    pct_chg = close.pct_change().fillna(0)
    vpt = pct_chg * volume
    numerator = vpt.rolling(window).sum()
    denominator = volume.rolling(window).sum().replace(0, np.nan)
    result = numerator / denominator
    return result.rank(axis=1, pct=True).fillna(0.5)


def _make_vpt_factor(
    close: pd.DataFrame, volume: pd.DataFrame, window: int
) -> pd.DataFrame:
    """Wrapper: handles MultiIndex panel or separate DataFrames."""
    if isinstance(close.columns, pd.MultiIndex):
        close_df = (
            close.xs("close", axis=1, level=1)
            if "close" in close.columns.get_level_values(1)
            else close
        )
        volume_df = (
            close.xs("volume", axis=1, level=1)
            if "volume" in close.columns.get_level_values(1)
            else volume
        )
    else:
        close_df = close
        volume_df = volume
    return _compute_vpt_windowed(close_df, volume_df, window)


class _VptWindowedFactor(FactorBase):
    """Cross-sectional VPT factor — wide (date × symbol) PanelContext path.

    Note: 不再用 ``IndicatorFactor + lambda`` 包装，因为：
    1) ``_make_vpt_factor`` 期望宽表 ``DataFrame``（要 ``rank(axis=1)``）
    2) ``IndicatorFactor.compute`` 在 non-talib 分支走 ``_COLS[c](df)``，把 ``df["close"]``
       退化成单只 ``Series``，与宽表签名不兼容（见 2026-07-21 factor-batch P0 调查）
    """

    window: int = 20  # 每个子类覆盖

    def _load_wide_panels(
        self,
        symbols: list[str],
        end_date: str | None,
        start_date: str | None,
        count: int,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        raw = self.data_source.get_stock_daily(symbols, end_date=end_date, count=count)
        from ._vectorize import coerce_symbol_panel_to_dict  # noqa: PLC0415

        raw_dict = coerce_symbol_panel_to_dict(raw)
        if raw_dict is None:
            return pd.DataFrame(), pd.DataFrame()
        closes: dict[str, pd.Series] = {}
        vols: dict[str, pd.Series] = {}
        for sym, df in raw_dict.items():
            if df is None or df.empty or "close" not in df.columns:
                continue
            if "date" in df.columns and not pd.api.types.is_datetime64_any_dtype(
                df["date"]
            ):
                df = df.copy()
                df["date"] = pd.to_datetime(df["date"])
            if "date" in df.columns:
                df = df.set_index("date")
            df = df[~df.index.duplicated(keep="last")].sort_index()
            if "volume" not in df.columns:
                df = df.copy()
                df["volume"] = 0.0
            closes[str(sym)] = df["close"].astype(float)
            vols[str(sym)] = df["volume"].astype(float)
        if not closes:
            return pd.DataFrame(), pd.DataFrame()
        close_wide = pd.DataFrame(closes).sort_index()
        vol_wide = pd.DataFrame(vols).reindex(close_wide.index)
        return close_wide, vol_wide

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=DEFAULT_COUNT
        )
        if df.empty or "close" not in df.columns or "volume" not in df.columns:
            return pd.Series(dtype=float)
        close_wide = df["close"].to_frame(name=symbol)
        vol_wide = df["volume"].to_frame(name=symbol)
        out = _compute_vpt_windowed(close_wide, vol_wide, self.window)
        return out.iloc[:, 0].rename(self.name)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        if isinstance(symbols, str):
            symbols = [symbols]
        if not symbols:
            return pd.DataFrame()
        if start_date:
            start = pd.Timestamp(start_date)
            end = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
            estimated = max(int((end - start).days * 0.7), 252)
            count = estimated + max(self.min_history, self.window + 50)
        else:
            count = max(self.window + 60, DEFAULT_COUNT)
        close_wide, vol_wide = self._load_wide_panels(
            symbols, end_date, start_date, count
        )
        if close_wide.empty or vol_wide.empty:
            return pd.DataFrame()
        result = _compute_vpt_windowed(close_wide, vol_wide, self.window)
        if start_date:
            result = result[result.index >= pd.Timestamp(start_date)]
        return result


_REG_LOCK = threading.Lock()


def _register_window(window: int) -> None:
    name = f"vpt_windowed_{window}"
    aliases = [f"VPT{window}", f"vpt{window}"]
    if window == 20:
        aliases.extend(["VPT_20", "vpt_20"])

    with _REG_LOCK:
        # 优先 get_meta 避免不存在的 factor 触发 ValueError
        meta = FactorRegistry.get_meta(name)
        if meta is not None:
            existing = FactorRegistry.get(name)
            if type(existing) is _VptWindowedFactor:
                return

    factor = _VptWindowedFactor()
    factor.name = name
    factor.category = "momentum"
    factor.description = f"Windowed Volume Price Trend, {window}-day window"
    factor.window = window
    factor.aliases = list(aliases)
    factor.detail = (
        f"VPT({window}) = rolling_sum(pct_chg × volume) / rolling_sum(volume)，"
        f"窗口 {window} 天；按日横截面 pct-rank 到 [0,1]。"
    )

    FactorRegistry.register(name, factor, aliases=aliases)


for _w in (10, 15, 20, 25, 60):
    _register_window(_w)
