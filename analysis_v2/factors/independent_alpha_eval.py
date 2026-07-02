"""
独立 alpha 评估指标 — 判断因子是否真正独立于股票 beta

核心指标：因子收益与股票 beta 的滚动相关性。
独立 alpha 要求 |corr(factor_ret, equity_ret)| <= 0.2（或显著低于0.3）。

所有因子广播到全部 stock symbol。
"""

from __future__ import annotations

import logging

import pandas as pd

from .base import FactorRegistry
from .macro_base import MacroFactorBase

logger = logging.getLogger(__name__)


def _read_series(
    df: pd.DataFrame | None, column: str
) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype=float)
    if column in df.columns:
        if "date" in df.columns:
            return df.set_index("date")[column].sort_index()
        return df[column].sort_index()
    if "indicator" in df.columns and "value" in df.columns:
        return df.set_index("date")["value"].sort_index()
    return pd.Series(dtype=float)


@FactorRegistry.register(
    "independent_alpha_corr",
    aliases=["独立alpha相关性", "ia_corr"],
)
class IndependentAlphaCorrFactor(MacroFactorBase):
    """独立 alpha 相关性指标：因子 vs 沪深300的 60 日滚动相关性

    正值=与股票同向波动（非独立），负值=与股票反向（有独立 alpha 潜力），
    接近 0 = 真正的独立 alpha 来源。
    系统已构建的独立 alpha 因子（cross_asset_momentum 等）预期该值接近 0。
    """

    name = "independent_alpha_corr"
    _frequency = "daily"
    _publish_lag_days = 0
    _broadcast_to_all = True
    description = "因子收益 vs 沪深300收益的 60 日滚动相关性"
    detail = (
        "计算：因子日变化率 vs 沪深300日收益率的 60 日滚动 Spearman 相关性。\n"
        "值域 [-1, 1]，0 附近表示完全独立，|值|<0.2 为优秀的独立 alpha。\n"
        "使用方式：构建组合时过滤掉 corr > 0.3 的因子。"
    )

    def _compute_macro(self, end_date=None, **kwargs) -> pd.Series:
        eq_ret = self._get_equity_return(end_date)
        if eq_ret.empty:
            return pd.Series(dtype=float)

        sub_factors = [
            "cross_asset_momentum",
            "gold_ts_momentum",
            "oil_ts_momentum",
            "bond_price_momentum",
            "fx_ts_momentum",
            "cross_asset_vol",
            "safe_haven_flow",
            "ah_premium_spread",
            "bond_stock_ratio",
        ]
        corrs: list[pd.Series] = []
        for name in sub_factors:
            try:
                f = FactorRegistry.get(name)
                if f is None:
                    continue
                ser = f.compute("", end_date=end_date)
                if ser.empty:
                    continue
                f_ret = ser.diff()
                df = pd.DataFrame(
                    {"eq": eq_ret, "f": f_ret}
                ).dropna()
                if len(df) < 120:
                    continue
                rolling_corr = df["eq"].rolling(60).corr(df["f"])
                corrs.append(rolling_corr.rename(name))
            except Exception:
                logger.debug("ia_corr: skipping %s", name)

        if not corrs:
            return pd.Series(dtype=float)
        aligned = pd.concat(corrs, axis=1)
        if aligned.empty:
            return pd.Series(dtype=float)
        composite = aligned.abs().mean(axis=1, skipna=True)
        return composite.dropna()

    def _get_equity_return(self, end_date=None) -> pd.Series:
        try:
            eq_df = self.data_source.get_index_daily(
                "000300.SH", end_date=end_date, count=500
            )
            if eq_df is None or eq_df.empty:
                return pd.Series(dtype=float)
            close = _read_series(eq_df, "close")
            return close.pct_change(fill_method=None).dropna()
        except Exception:
            return pd.Series(dtype=float)


@FactorRegistry.register(
    "independent_alpha_score",
    aliases=["独立alpha得分", "ia_score"],
)
class IndependentAlphaScoreFactor(MacroFactorBase):
    """独立 alpha 综合得分：综合多个独立 alpha 因子得分

    等权合成 cross_asset_momentum, safe_haven_flow, ah_premium_spread,
    bond_stock_ratio, cross_asset_reversal。
    正值=独立 alpha 信号偏多，负值=偏空。

    该因子本身也应与股票 beta 低相关（self-consistent）。
    """

    name = "independent_alpha_score"
    _frequency = "daily"
    _publish_lag_days = 0
    _broadcast_to_all = True
    description = "独立 alpha 综合得分（5 个独立因子等权合成）"
    detail = (
        "合成因子：cross_asset_momentum, safe_haven_flow, "
        "ah_premium_spread, bond_stock_ratio, cross_asset_reversal。\n"
        "每个子因子 z-score 标准化后等权平均。\n"
        "经济含义：综合反映跨资产趋势、避险情绪、跨市场定价、"
        "股债比价和统计套利的联合信号。\n"
        "独立 alpha 特征：该因子完全基于非股票资产，"
        "预期与沪深300的相关性 < 0.15。"
    )

    def _compute_macro(self, end_date=None, **kwargs) -> pd.Series:
        components = [
            "cross_asset_momentum",
            "safe_haven_flow",
            "ah_premium_spread",
            "bond_stock_ratio",
            "cross_asset_reversal",
        ]
        signals: list[pd.Series] = []
        for name in components:
            try:
                f = FactorRegistry.get(name)
                if f is None:
                    continue
                ser = f.compute("", end_date=end_date)
                if not ser.empty and ser.std() > 0:
                    z = (ser - ser.mean()) / ser.std()
                    signals.append(z)
            except Exception:
                logger.debug("ia_score: skipping %s", name)

        if not signals:
            return pd.Series(dtype=float)
        aligned = pd.concat(signals, axis=1).dropna()
        if aligned.empty or aligned.shape[1] < 3:
            return pd.Series(dtype=float)
        return aligned.mean(axis=1, skipna=True)
