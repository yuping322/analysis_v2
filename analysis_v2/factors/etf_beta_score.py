"""ETF Beta layer factors — vol+trnd composite score for ETF rotation.

VPT(20d) works for stocks but NOT for ETFs (v19 finding).
The optimal ETF Beta layer uses: vol(50%) + trend-R²(50%) on 20d window.
Top-3 ETFs selected monthly, rest go to cash.

Registered as FactorBase subclasses so ``FactorCache`` can compute the
cross-sectional rank on a wide (date × symbol) panel. The previous
``IndicatorFactor + lambda`` registration was dropped in 2026-07-21:
``IndicatorFactor.compute`` in its non-talib branch extracts ``df["close"]``
as a Series, breaking functions that expect a wide DataFrame.

Usage:
    from analysis_v2.factors.etf_beta_score import compute_etf_scores
    scores = compute_etf_scores(close_panel, volume_panel)
"""

from __future__ import annotations

import threading

import numpy as np
import pandas as pd

from .base import DEFAULT_COUNT, FactorBase, FactorRegistry

# ── 纯函数：宽表 → 因子值宽表 ──────────────────────────────────


def compute_etf_vol_rank(close: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """ETF volatility rank: lower vol = higher rank (preserve NaNs before ranking)."""
    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(window).std() * np.sqrt(250)
    return vol.rank(axis=1, pct=True, ascending=False)


def compute_etf_trend_r2(
    close: pd.DataFrame, window: int = 20, signed: bool = True
) -> pd.DataFrame:
    """ETF trend-R²: positive-slope trend strength (signed=True prevents rewarding downtrends)."""
    n = len(close)
    x_idx = np.arange(n, dtype=float)
    result = close.copy() * np.nan
    for col in close.columns:
        vals = close[col].values
        ci = result.columns.get_loc(col)
        for i in range(window, n):
            y = vals[i - window : i]
            mask = np.isfinite(y) & (y > 0)
            if mask.sum() < 5:
                continue
            ly = np.log(y[mask])
            yc = ly - ly.mean()
            xc = x_idx[i - window : i][mask] - x_idx[i - window : i][mask].mean()
            xc2 = np.sum(xc**2)
            denom = xc2 * np.sum(yc**2)
            if denom < 1e-12:
                continue
            cov_xy = np.sum(xc * yc)
            r2 = (cov_xy ** 2) / denom
            if signed:
                slope = cov_xy / xc2
                result.iloc[i, ci] = r2 if slope > 0 else 0.0
            else:
                result.iloc[i, ci] = r2
    return result.rank(axis=1, pct=True)


def compute_etf_composite(close: pd.DataFrame, vol_weight: float = 0.5) -> pd.DataFrame:
    """ETF composite score: vol(50%) + trend-R²(50%), ranked."""
    vol_r = compute_etf_vol_rank(close)
    trnd_r = compute_etf_trend_r2(close)
    composite = vol_r * vol_weight + trnd_r * (1 - vol_weight)
    return composite.rank(axis=1, pct=True).fillna(0.5)


# ── 通用宽面板加载器 ─────────────────────────────────────────────


def _load_close_wide(
    data_source,
    symbols: list[str],
    end_date: str | None,
    start_date: str | None,
    count: int,
) -> pd.DataFrame:
    """从 data_source 拉所有 symbols 的 close，并 pivot 成 wide (date × symbol)。"""
    raw = data_source.get_stock_daily(symbols, end_date=end_date, count=count)
    from ._vectorize import coerce_symbol_panel_to_dict

    raw_dict = coerce_symbol_panel_to_dict(raw)
    if raw_dict is None:
        return pd.DataFrame()
    series: dict[str, pd.Series] = {}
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
        series[str(sym)] = df["close"].astype(float)
    if not series:
        return pd.DataFrame()
    return pd.DataFrame(series).sort_index()


# ── FactorBase 子类 ─────────────────────────────────────────────


class _EtfVolRankFactor(FactorBase):
    name = "etf_vol_rank"
    category = "momentum"
    description = "ETF volatility rank (lower = better)"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=DEFAULT_COUNT
        )
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)
        out = compute_etf_vol_rank(df["close"].to_frame(name=symbol))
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
            count = max(int((end - start).days * 0.7), 252) + self.min_history
        else:
            count = max(DEFAULT_COUNT, 80)
        wide = _load_close_wide(self.data_source, symbols, end_date, start_date, count)
        if wide.empty:
            return pd.DataFrame()
        result = compute_etf_vol_rank(wide)
        if start_date:
            result = result[result.index >= pd.Timestamp(start_date)]
        return result


class _EtfTrendR2Factor(FactorBase):
    name = "etf_trend_r2"
    category = "momentum"
    description = "ETF trend R² rank (higher = better)"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=DEFAULT_COUNT
        )
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)
        out = compute_etf_trend_r2(df["close"].to_frame(name=symbol))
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
            count = max(int((end - start).days * 0.7), 252) + self.min_history
        else:
            count = max(DEFAULT_COUNT, 80)
        wide = _load_close_wide(self.data_source, symbols, end_date, start_date, count)
        if wide.empty:
            return pd.DataFrame()
        result = compute_etf_trend_r2(wide)
        if start_date:
            result = result[result.index >= pd.Timestamp(start_date)]
        return result


class _EtfVolTrndScoreFactor(FactorBase):
    """ETF rotation composite: vol(50%) + trend-R²(50%), ranked."""

    name = "etf_vol_trnd_score"
    category = "momentum"
    description = "ETF rotation score: vol(50%) + trend-R²(50%), cross-sectional ranked"
    aliases: list[str] = ["ETF_VOL_TRND", "etf_beta_score"]

    vol_weight: float = 0.5

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=DEFAULT_COUNT
        )
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)
        out = compute_etf_composite(df["close"].to_frame(name=symbol), self.vol_weight)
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
            count = max(int((end - start).days * 0.7), 252) + self.min_history
        else:
            count = max(DEFAULT_COUNT, 80)
        wide = _load_close_wide(self.data_source, symbols, end_date, start_date, count)
        if wide.empty:
            return pd.DataFrame()
        result = compute_etf_composite(wide, self.vol_weight)
        if start_date:
            result = result[result.index >= pd.Timestamp(start_date)]
        return result


# ── 注册 ────────────────────────────────────────────────────────


_REG_LOCK = threading.Lock()


def _register(name: str, factor: FactorBase, aliases: list[str] | None = None) -> None:
    with _REG_LOCK:
        if FactorRegistry.get_meta(name) is not None:
            existing = FactorRegistry.get(name)
            if type(existing) is type(factor):
                return
    FactorRegistry.register(name, factor, aliases=aliases or [])


_register("etf_vol_rank", _EtfVolRankFactor())
_register("etf_trend_r2", _EtfTrendR2Factor())
_register(
    "etf_vol_trnd_score",
    _EtfVolTrndScoreFactor(),
    aliases=["ETF_VOL_TRND", "etf_beta_score"],
)
