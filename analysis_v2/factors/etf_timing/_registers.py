"""集中注册 23 个 ETF 择时因子（@FactorRegistry.register 类）。

设计原则：
- 各因子的 *计算逻辑* 留在原模块的 ``compute_xxx`` 兼容函数中（不动）；
- 本文件用 ``@FactorRegistry.register`` 装饰_factor 类，把 ``compute`` /
  ``_compute_macro`` 委托给原 ``compute_xxx``，**避免散落多处被 ruff 误删**。
- Symbol 类用代理标的（默认 510300.SH），Market 类直接调 compat 函数。
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from analysis_v2.factors.base import FactorRegistry

from ._base import ETFTimingMarketFactor, ETFTimingSymbolFactor
from .breadth.industry_breadth import compute_industry_breadth
from .etf_specific.ah_premium import compute_ah_premium_signal
from .etf_specific.etf_dispersion import compute_etf_dispersion
from .industry_rotation.industry_crowding import compute_industry_crowding
from .industry_rotation.industry_mansfield import compute_industry_mansfield_rs
from .industry_rotation.industry_momentum import compute_industry_mom_12m1m
from .industry_rotation.large_small_rotation import (
    compute_large_small_rotation,
)
from .macro.usd_index_trend import compute_usd_index_trend
from .money_flow.margin_change import compute_margin_balance_change
from .money_flow.north_money import compute_north_money_signal
from .money_flow.super_large_inflow import compute_super_large_inflow_ratio
from .sentiment.dragon_tiger_activity import compute_dragon_tiger_activity
from .sentiment.limit_up_ratio import compute_limit_up_ratio
from .trend.adx import compute_adx
from .trend.donchian_breakout import compute_donchian_breakout
from .trend.ma_alignment import compute_ma_alignment
from .trend.macd_cross import compute_macd_cross_signal
from .trend.trend_r2 import compute_trend_r2_score
from .valuation.dividend_yield_premium import compute_div_yield_premium
from .valuation.eyby import compute_eyby
from .valuation.index_pe_percentile import compute_index_pe_percentile
from .volatility.realized_vol import compute_realized_vol_percentile
from .volatility.vol_target import compute_vol_target_weight

PROXY = "510300.SH"


def _today_minus(end_date: str | None, days: int = 0) -> str:
    if end_date is None:
        return ""
    return (pd.Timestamp(end_date) - pd.Timedelta(days=days)).strftime("%Y-%m-%d")


def _ensure_start(end_date: str | None, years: int = 4) -> str:
    if end_date is None:
        end_date = pd.Timestamp.today().strftime("%Y-%m-%d")
    return (pd.Timestamp(end_date) - pd.Timedelta(days=365 * years)).strftime(
        "%Y-%m-%d"
    )


def _series_tail(series: pd.Series, end_date: str | None) -> pd.Series:
    if series.empty or end_date is None:
        return series
    return series[series.index <= pd.Timestamp(end_date)]


# ───────────────────────────── D1  trend ────────────────────────────────


@FactorRegistry.register(
    "etf_donchian_breakout",
    aliases=["donchian_breakout_20"],
)
class DonchianBreakoutFactor(ETFTimingSymbolFactor):
    name = "etf_donchian_breakout"
    description = "Donchian 20 日通道突破 → 0/1"
    detail = "收盘价 > 前 N 日最高 → 1，否则 0。"

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        *,
        window: int = 20,
        lookback_years: int = 2,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        try:
            df = self.data_source.get_etf_hist(
                symbol, start_date=start, end_date=end_date
            )
        except Exception:
            return pd.Series(dtype=float)
        if df is None or df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)
        close = df["close"].sort_index().to_frame()
        out = compute_donchian_breakout(close, window=window)
        if out.empty:
            return pd.Series(dtype=float)
        return _series_tail(out.iloc[:, 0], end_date).fillna(0.0)


@FactorRegistry.register(
    "etf_adx_trend",
    aliases=["adx_trend_14_25"],
)
class ADXTrendFactor(ETFTimingSymbolFactor):
    name = "etf_adx_trend"
    description = "ADX > 25 且 DI+ > DI- → 趋势开启 0/1"
    detail = "标准 DMSR 实现，threshold=25。"

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        *,
        window: int = 14,
        threshold: float = 25.0,
        lookback_years: int = 2,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        try:
            df = self.data_source.get_etf_hist(
                symbol, start_date=start, end_date=end_date
            )
        except Exception:
            return pd.Series(dtype=float)
        if df is None or df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)
        df = df.sort_index()
        close = df[["close"]]
        high = df[["high"]]
        low = df[["low"]]
        out = compute_adx(high, low, close, window=window, threshold=threshold)
        if out.empty:
            return pd.Series(dtype=float)
        return _series_tail(out.iloc[:, 0], end_date).fillna(0.0)


@FactorRegistry.register(
    "etf_ma_alignment",
    aliases=["ma_alignment_20_60_120"],
)
class MAAlignmentFactor(ETFTimingSymbolFactor):
    name = "etf_ma_alignment"
    description = "MA20 ≥ MA60 ≥ MA120 多头排列 0/1"
    detail = "收盘价同时位于 MA20/MA60/MA120 之上，且 MA 序列升序对齐。"

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        *,
        windows: tuple[int, ...] = (20, 60, 120),
        lookback_years: int = 2,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        try:
            df = self.data_source.get_etf_hist(
                symbol, start_date=start, end_date=end_date
            )
        except Exception:
            return pd.Series(dtype=float)
        if df is None or df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)
        close = df[["close"]].sort_index()
        out = compute_ma_alignment(close, windows=windows)
        if out.empty:
            return pd.Series(dtype=float)
        return _series_tail(out.iloc[:, 0], end_date).fillna(0.0)


@FactorRegistry.register(
    "etf_macd_cross_signal",
    aliases=["macd_cross_12_26_9"],
)
class MACDCrossSignalFactor(ETFTimingSymbolFactor):
    name = "etf_macd_cross_signal"
    description = "MACD 金叉=1 / 死叉=-1 / 其它=0"
    detail = "fast=12, slow=26, signal=9 标准 MACD histogram 转折。"

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        *,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9,
        lookback_years: int = 2,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        try:
            df = self.data_source.get_etf_hist(
                symbol, start_date=start, end_date=end_date
            )
        except Exception:
            return pd.Series(dtype=float)
        if df is None or df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)
        close = df[["close"]].sort_index()
        out = compute_macd_cross_signal(close, fast=fast, slow=slow, signal=signal)
        if out.empty:
            return pd.Series(dtype=float)
        return _series_tail(out.iloc[:, 0], end_date).fillna(0.0)


@FactorRegistry.register(
    "etf_trend_r2_60d",
    aliases=["trend_r2_60"],
)
class TrendR2_60dFactor(ETFTimingSymbolFactor):
    name = "etf_trend_r2_60d"
    description = "60 日线性回归 R² → [0,1]"
    detail = "R² 越接近 1 表示趋势越线性、稳定。"

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        *,
        window: int = 60,
        lookback_years: int = 2,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        try:
            df = self.data_source.get_etf_hist(
                symbol, start_date=start, end_date=end_date
            )
        except Exception:
            return pd.Series(dtype=float)
        if df is None or df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)
        close = df[["close"]].sort_index()
        out = compute_trend_r2_score(close, window=window)
        if out.empty:
            return pd.Series(dtype=float)
        return _series_tail(out.iloc[:, 0], end_date).fillna(0.0)


# ───────────────────────────── D2  volatility ────────────────────────────


@FactorRegistry.register(
    "etf_realized_vol_pct_60d",
    aliases=["realized_vol_pct_60d"],
)
class RealizedVolPct60dFactor(ETFTimingMarketFactor):
    name = "etf_realized_vol_pct_60d"
    description = "60d 年化波动率在 252*3d 历史窗口内的分位 [0,1]"

    def _compute_macro(
        self,
        end_date: str | None = None,
        *,
        window: int = 60,
        ann_factor: float = 252.0,
        rank_window: int = 252 * 3,
        lookback_years: int = 5,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        try:
            df = self.data_source.get_etf_hist(
                PROXY, start_date=start, end_date=end_date
            )
        except Exception:
            return pd.Series(dtype=float)
        if df is None or df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)
        close = df[["close"]].sort_index()
        out = compute_realized_vol_percentile(
            close, window=window, ann_factor=ann_factor, rank_window=rank_window
        )
        if out.empty:
            return pd.Series(dtype=float)
        return _series_tail(out.iloc[:, 0], end_date).fillna(0.5)


@FactorRegistry.register(
    "etf_vol_target_weight",
    aliases=["vol_target_weight_20_15"],
)
class VolTargetWeightFactor(ETFTimingMarketFactor):
    name = "etf_vol_target_weight"
    description = "Vol Targeting 仓位: realized_vol → weight ∈ [0, 1]"

    def _compute_macro(
        self,
        end_date: str | None = None,
        *,
        window: int = 20,
        target_vol: float = 0.15,
        ann_factor: float = 252.0,
        lookback_years: int = 2,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        try:
            df = self.data_source.get_etf_hist(
                PROXY, start_date=start, end_date=end_date
            )
        except Exception:
            return pd.Series(dtype=float)
        if df is None or df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)
        close = df[["close"]].sort_index()
        out = compute_vol_target_weight(
            close, window=window, target_vol=target_vol, ann_factor=ann_factor
        )
        if out.empty:
            return pd.Series(dtype=float)
        return _series_tail(out.iloc[:, 0], end_date).fillna(0.0)


# ───────────────────────────── D3  breadth ──────────────────────────────


@FactorRegistry.register(
    "etf_industry_breadth_chg_pct",
    aliases=["industry_breadth_chg_pct"],
)
class IndustryBreadthChgPctFactor(ETFTimingMarketFactor):
    name = "etf_industry_breadth_chg_pct"
    description = "上涨行业数占比 5d 变化"

    def _compute_macro(
        self,
        end_date: str | None = None,
        *,
        threshold: float = 0.0,
        lookback_years: int = 5,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        out = compute_industry_breadth(start, end_date or "", threshold=threshold)
        return _series_tail(out, end_date)


# ───────────────────────────── D4  money_flow ────────────────────────────


@FactorRegistry.register(
    "etf_north_money_signal_z",
    aliases=["north_money_signal_z"],
)
class NorthMoneySignalZFactor(ETFTimingMarketFactor):
    name = "etf_north_money_signal_z"
    description = "北向 10d 累计净流入 z-score"

    def _compute_macro(
        self,
        end_date: str | None = None,
        *,
        lookback: int = 10,
        z_window: int = 252,
        lookback_years: int = 5,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        out = compute_north_money_signal(
            start, end_date or "", lookback=lookback, z_window=z_window
        )
        return _series_tail(out, end_date)


@FactorRegistry.register(
    "etf_super_large_inflow_z",
    aliases=["super_large_inflow_z"],
)
class SuperLargeInflowZFactor(ETFTimingMarketFactor):
    name = "etf_super_large_inflow_z"
    description = "全市场超大单净流入 20d MA z-score"

    def _compute_macro(
        self,
        end_date: str | None = None,
        *,
        ma_window: int = 20,
        z_window: int = 252,
        lookback_years: int = 5,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        out = compute_super_large_inflow_ratio(
            start, end_date or "", ma_window=ma_window, z_window=z_window
        )
        return _series_tail(out, end_date)


@FactorRegistry.register(
    "etf_margin_balance_chg_5d",
    aliases=["margin_balance_chg_5d"],
)
class MarginBalanceChg5dFactor(ETFTimingMarketFactor):
    name = "etf_margin_balance_chg_5d"
    description = "全市场融资余额 5d 变化率"

    def _compute_macro(
        self,
        end_date: str | None = None,
        *,
        lookback: int = 5,
        z_window: int = 60,
        lookback_years: int = 5,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        out = compute_margin_balance_change(
            start, end_date or "", lookback=lookback, z_window=z_window
        )
        return _series_tail(out, end_date)


# ───────────────────────────── D5  industry_rotation ────────────────────


@FactorRegistry.register(
    "etf_large_small_rotation",
    aliases=["large_small_rotation_60d"],
)
class LargeSmallRotationFactor(ETFTimingMarketFactor):
    name = "etf_large_small_rotation"
    description = "HS300 / CSI1000 比率 60d z-score"

    def _compute_macro(
        self,
        end_date: str | None = None,
        *,
        hs300_code: str = "000300.SH",
        csi1000_code: str = "000852.SH",
        z_window: int = 60,
        lookback_years: int = 5,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        out = compute_large_small_rotation(
            start,
            end_date or "",
            hs300_code=hs300_code,
            csi1000_code=csi1000_code,
            z_window=z_window,
        )
        return _series_tail(out, end_date)


@FactorRegistry.register(
    "etf_ind_mom_12m1m",
    aliases=["ind_mom_12m1m"],
)
class IndMom12m1mFactor(ETFTimingMarketFactor):
    name = "etf_ind_mom_12m1m"
    description = "行业 12M-1M 动量"

    def _compute_macro(
        self,
        end_date: str | None = None,
        *,
        lookback_years: int = 5,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        out = compute_industry_mom_12m1m(start, end_date or "")
        return _series_tail(out, end_date)


@FactorRegistry.register(
    "etf_ind_mansfield_rs_240d",
    aliases=["ind_mansfield_rs_240d"],
)
class IndMansfieldRS240dFactor(ETFTimingMarketFactor):
    name = "etf_ind_mansfield_rs_240d"
    description = "Mansfield RS on industry index, 240d"

    def _compute_macro(
        self,
        end_date: str | None = None,
        *,
        lookback_years: int = 5,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        out = compute_industry_mansfield_rs(start, end_date or "")
        return _series_tail(out, end_date)


@FactorRegistry.register(
    "etf_ind_crowding_5_60",
    aliases=["ind_crowding_5_60"],
)
class IndCrowding5_60Factor(ETFTimingMarketFactor):
    name = "etf_ind_crowding_5_60"
    description = "行业拥挤度 = 短期 (5d) / 长期 (60d) 成交额比"

    def _compute_macro(
        self,
        end_date: str | None = None,
        *,
        lookback_years: int = 5,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        out = compute_industry_crowding(start, end_date or "")
        return _series_tail(out, end_date)


# ───────────────────────────── D6  sentiment ────────────────────────────


@FactorRegistry.register(
    "etf_dt_activity_5_60",
    aliases=["dt_activity_5_60"],
)
class DTActivity5_60Factor(ETFTimingMarketFactor):
    name = "etf_dt_activity_5_60"
    description = "龙虎榜活跃度 5d/60d z-score"

    def _compute_macro(
        self,
        end_date: str | None = None,
        *,
        lookback_years: int = 2,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        out = compute_dragon_tiger_activity(start, end_date or "")
        return _series_tail(out, end_date)


@FactorRegistry.register(
    "etf_limit_up_ratio_5d_ma",
    aliases=["limit_up_ratio_5d_ma"],
)
class LimitUpRatio5dMAFactor(ETFTimingMarketFactor):
    name = "etf_limit_up_ratio_5d_ma"
    description = "涨停比例 5d MA"

    def _compute_macro(
        self,
        end_date: str | None = None,
        *,
        ma_window: int = 5,
        lookback_years: int = 2,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        out = compute_limit_up_ratio(start, end_date or "", ma_window=ma_window)
        return _series_tail(out, end_date)


# ───────────────────────────── D7/D8 valuation ─────────────────────────


@FactorRegistry.register(
    "etf_index_pe_percentile",
    aliases=["index_pe_percentile"],
)
class IndexPEPercentileFactor(ETFTimingMarketFactor):
    name = "etf_index_pe_percentile"
    description = "全市场指数 PE 中位数历史分位 [0,1]"

    def _compute_macro(
        self,
        end_date: str | None = None,
        *,
        rank_window: int = 252 * 3,
        lookback_years: int = 8,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        out = compute_index_pe_percentile(
            start, end_date or "", rank_window=rank_window
        )
        return _series_tail(out, end_date)


@FactorRegistry.register(
    "etf_eyby",
    aliases=["eyby"],
)
class EYBYFactor(ETFTimingMarketFactor):
    name = "etf_eyby"
    description = "EYBY = 1/PE - 10Y_Yield 历史分位 [0,1]"

    def _compute_macro(
        self,
        end_date: str | None = None,
        *,
        z_window: int = 252 * 3,
        lookback_years: int = 8,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        out = compute_eyby(start, end_date or "", z_window=z_window)
        return _series_tail(out, end_date)


@FactorRegistry.register(
    "etf_div_yield_premium",
    aliases=["div_yield_premium"],
)
class DivYieldPremiumFactor(ETFTimingMarketFactor):
    name = "etf_div_yield_premium"
    description = "股息率溢价: index dividend_yield - 10Y bond yield"

    def _compute_macro(
        self,
        end_date: str | None = None,
        *,
        z_window: int = 252 * 3,
        lookback_years: int = 5,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        out = compute_div_yield_premium(start, end_date or "", z_window=z_window)
        return _series_tail(out, end_date)


# ───────────────────────────── D8  macro ────────────────────────────────


@FactorRegistry.register(
    "etf_usd_index_trend_z",
    aliases=["usd_index_trend_z"],
)
class USDIndexTrendZFactor(ETFTimingMarketFactor):
    name = "etf_usd_index_trend_z"
    description = "USD/CNY 60d z-score (取反，美元强 → A股弱)"

    def _compute_macro(
        self,
        end_date: str | None = None,
        *,
        lookback: int = 60,
        lookback_years: int = 5,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        out = compute_usd_index_trend(start, end_date or "", lookback=lookback)
        return _series_tail(out, end_date)


# ───────────────────────────── D9/D10 etf_specific ──────────────────────


@FactorRegistry.register(
    "etf_ah_premium_z_60d",
    aliases=["ah_premium_z_60d"],
)
class AHPremiumZ60dFactor(ETFTimingMarketFactor):
    name = "etf_ah_premium_z_60d"
    description = "AH 溢价指数 60d z-score"

    def _compute_macro(
        self,
        end_date: str | None = None,
        *,
        z_window: int = 60,
        lookback_years: int = 5,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        out = compute_ah_premium_signal(start, end_date or "", z_window=z_window)
        return _series_tail(out, end_date)


@FactorRegistry.register(
    "etf_dispersion_20d",
    aliases=["dispersion_20d"],
)
class ETFDispersion20dFactor(ETFTimingMarketFactor):
    name = "etf_dispersion_20d"
    description = "全市场 ETF 20d 收益离散度（截面 std）"

    def _compute_macro(
        self,
        end_date: str | None = None,
        *,
        ret_window: int = 20,
        lookback_years: int = 5,
        **kwargs: Any,
    ) -> pd.Series:
        start = _ensure_start(end_date, lookback_years)
        out = compute_etf_dispersion(start, end_date or "", ret_window=ret_window)
        return _series_tail(out, end_date)


__all__ = [
    "ADXTrendFactor",
    "AHPremiumZ60dFactor",
    "DTActivity5_60Factor",
    "DivYieldPremiumFactor",
    "DonchianBreakoutFactor",
    "ETFDispersion20dFactor",
    "EYBYFactor",
    "IndCrowding5_60Factor",
    "IndMansfieldRS240dFactor",
    "IndMom12m1mFactor",
    "IndexPEPercentileFactor",
    "IndustryBreadthChgPctFactor",
    "LargeSmallRotationFactor",
    "LimitUpRatio5dMAFactor",
    "MAAlignmentFactor",
    "MACDCrossSignalFactor",
    "MarginBalanceChg5dFactor",
    "NorthMoneySignalZFactor",
    "RealizedVolPct60dFactor",
    "SuperLargeInflowZFactor",
    "TrendR2_60dFactor",
    "USDIndexTrendZFactor",
    "VolTargetWeightFactor",
]
