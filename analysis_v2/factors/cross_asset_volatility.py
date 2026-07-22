"""
跨资产波动率因子 — 独立 alpha 来源

衡量跨资产的波动率状态、相关性和避险情绪。
纯宏观信号，广播到全部 stock symbol，与股票 beta 正交。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .base import FactorRegistry
from .macro_base import MacroFactorBase

logger = logging.getLogger(__name__)


def _camel_name(name: str) -> str:
    return "".join(word.title() for word in name.split("_")) + "Factor"


def _read_series(df: pd.DataFrame | None, column: str) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype=float)
    if column in df.columns:
        if "date" in df.columns:
            result = df.set_index("date")[column].sort_index()
            if result.index.duplicated().any():
                result = result[~result.index.duplicated(keep="last")]
            return result
        result = df[column].sort_index()
        if result.index.duplicated().any():
            result = result[~result.index.duplicated(keep="last")]
        return result
    if "indicator" in df.columns and "value" in df.columns:
        result = df.set_index("date")["value"].sort_index()
        if result.index.duplicated().any():
            result = result[~result.index.duplicated(keep="last")]
        return result
    return pd.Series(dtype=float)


def _daily_vol(price: pd.Series, window: int = 60) -> pd.Series:
    ret = price.pct_change(fill_method=None)
    vol = ret.rolling(window).std() * np.sqrt(252)
    return vol.dropna()


# ── 单资产波动率因子 ──

_ASSET_VOL_DEFS: list[tuple] = [
    (
        "gold_vol",
        "get_gold_price",
        "gold_price_usd",
        ["黄金波动率", "gold_volatility"],
        "COMEX 黄金的 60 日年化波动率",
        "黄金波动率反映避险需求。波动上升=市场恐慌=风险偏好下降，通常与股票负相关。",
    ),
    (
        "oil_vol",
        "get_crude_oil",
        "crude_oil_price",
        ["原油波动率", "oil_volatility"],
        "WTI 原油的 60 日年化波动率",
        "原油波动率反映增长不确定性和地缘风险。",
    ),
    (
        "bond_vol",
        "get_bond_yield",
        "yield_10y",
        ["债券波动率", "bond_volatility"],
        "10Y 国债收益率的 60 日年化波动率（债券价格视图）",
        "债券波动率上升=利率预期分歧加大=宏观不确定性。",
    ),
    (
        "fx_vol",
        "get_currency_exchange_rate",
        "usd_cny",
        ["汇率波动率", "fx_volatility"],
        "USD/CNY 汇率的 60 日年化波动率",
        "汇率波动率上升=资本流动不稳定=新兴市场承压。",
    ),
]


def _register_vol_factor(name, method, column, aliases, desc, detail):  # noqa: PLR0913
    def _compute(self, end_date=None, **kwargs) -> pd.Series:  # noqa: ARG001
        df = getattr(self.data_source, method)()
        price = _read_series(df, column)
        if price.empty:
            return pd.Series(dtype=float)
        return _daily_vol(price)

    cls = type(
        _camel_name(name),
        (MacroFactorBase,),
        {
            "name": name,
            "_frequency": "daily",
            "_publish_lag_days": 0,
            "_broadcast_to_all": True,
            "description": desc,
            "detail": detail,
            "_compute_macro": _compute,
        },
    )
    FactorRegistry.register(name, cls, aliases=aliases)
    logger.debug("Registered cross-asset vol factor: %s", name)


for _args in _ASSET_VOL_DEFS:
    _register_vol_factor(*_args)


# ── 跨资产波动率复合 ──


@FactorRegistry.register(
    "cross_asset_vol",
    aliases=["跨资产波动率", "ca_vol"],
)
class CrossAssetVolFactor(MacroFactorBase):
    """跨资产波动率复合：等权合成各资产的滚动波动率 z-score"""

    name = "cross_asset_vol"
    _frequency = "daily"
    _publish_lag_days = 0
    _broadcast_to_all = True
    description = "跨资产波动率复合指数（z-score 等权合成）"
    detail = (
        "等权合成 gold_vol, oil_vol, bond_vol, fx_vol 的滚动 z-score。"
        "数值高=跨资产波动率整体偏高=市场压力大。"
    )

    def _compute_macro(self, end_date=None, **kwargs) -> pd.Series:
        sub = ["gold_vol", "oil_vol", "bond_vol", "fx_vol"]
        vols: list[pd.Series] = []
        for name in sub:
            try:
                f = FactorRegistry.get(name)
                if f is None:
                    continue
                ser = f.compute("", end_date=end_date)
                if not ser.empty and ser.std() > 0:
                    z = (ser - ser.mean()) / ser.std()
                    vols.append(z)
            except Exception:
                logger.debug("cross_asset_vol: skipping %s", name)
        if not vols:
            return pd.Series(dtype=float)
        # 子因子 series 索引可能含重复日（macro 序列拼接常见），pd.concat axis=1
        # 会用第一个 series 的 index 当基准 reindex 其它列，重复索引会直接抛
        # "cannot reindex on an axis with duplicate labels"。先逐列 dedup。
        deduped = []
        for s in vols:
            if s.index.has_duplicates:
                s = s[~s.index.duplicated(keep="last")]
            deduped.append(s)
        aligned = pd.concat(deduped, axis=1).dropna()
        if aligned.empty or aligned.shape[1] < 2:
            return pd.Series(dtype=float)
        return aligned.mean(axis=1, skipna=True)


@FactorRegistry.register(
    "safe_haven_flow",
    aliases=["避险情绪", "flight_to_safety"],
)
class SafeHavenFlowFactor(MacroFactorBase):
    """避险情绪指标：综合金价上涨 + 债券收益率下行 + 汇率稳定

    正值=避险模式（金涨+债涨+汇率稳），负值=风险偏好模式。
    与股票 beta 通常负相关，是独立 alpha 的典型来源。
    """

    name = "safe_haven_flow"
    _frequency = "daily"
    _publish_lag_days = 0
    _broadcast_to_all = True
    description = "避险情绪指标（黄金涨+债券涨+汇率稳）"
    detail = (
        "构造：gold_ts_momentum + bond_price_momentum - fx_ts_momentum "
        "(人民币贬值=风险)。正值=避险，负值=风险偏好。"
    )

    def _compute_macro(self, end_date=None, **kwargs) -> pd.Series:
        components: dict[str, float] = {
            "gold_ts_momentum": 0.4,
            "bond_price_momentum": 0.4,
            "fx_ts_momentum": -0.2,
        }
        signals: list[pd.Series] = []
        for name, weight in components.items():
            try:
                f = FactorRegistry.get(name)
                if f is None:
                    continue
                ser = f.compute("", end_date=end_date)
                if not ser.empty:
                    signals.append(ser * weight)
            except Exception:
                logger.debug("safe_haven: skipping %s", name)
        if not signals:
            return pd.Series(dtype=float)
        # 子 macro 序列可能含重复索引（pd.concat axis=1 会 reindex 抛错）。
        deduped = []
        for s in signals:
            if s.index.has_duplicates:
                s = s[~s.index.duplicated(keep="last")]
            deduped.append(s)
        aligned = pd.concat(deduped, axis=1).dropna()
        if aligned.empty:
            return pd.Series(dtype=float)
        return aligned.sum(axis=1, skipna=True)


@FactorRegistry.register(
    "cross_asset_correlation",
    aliases=["跨资产相关性", "ca_corr"],
)
class CrossAssetCorrelationFactor(MacroFactorBase):
    """跨资产滚动相关性：股票 vs 黄金/债券的相关性变化

    当股票-黄金相关性变负时=黄金的避险功能增强。
    当股票-债券相关性变负时=债券的分散化功能增强。
    这些结构变化本身是可交易的独立 alpha 信号。
    """

    name = "cross_asset_correlation"
    _frequency = "daily"
    _publish_lag_days = 0
    _broadcast_to_all = True
    description = "股票 vs 债券/黄金的 60 日滚动相关性"
    detail = (
        "分别计算沪深300（000300.SH）与 10Y 国债收益率和黄金价格的 60 日滚动相关性。"
        "相关性的方向和变化率本身是跨资产配置的信号。"
    )

    def _compute_macro(self, end_date=None, **kwargs) -> pd.Series:
        try:
            eq_df = self.data_source.get_index_daily(
                "000300.SH", end_date=end_date, count=500
            )
            if eq_df is None or eq_df.empty:
                return pd.Series(dtype=float)
            eq_close = _read_series(eq_df, "close")
            eq_ret = eq_close.pct_change(fill_method=None)
        except Exception:
            return pd.Series(dtype=float)

        try:
            bond_df = self.data_source.get_bond_yield()
            bond_close = _read_series(bond_df, "yield_10y")
            if bond_close.empty:
                return pd.Series(dtype=float)
            bond_close = bond_close.max() - bond_close + bond_close.min()
            bond_ret = bond_close.pct_change(fill_method=None)
        except Exception:
            return pd.Series(dtype=float)

        try:
            gold_df = self.data_source.get_gold_price()
            gold_close = _read_series(gold_df, "gold_price_usd")
            gold_ret = gold_close.pct_change(fill_method=None)
        except Exception:
            return pd.Series(dtype=float)

        df = pd.DataFrame({"eq": eq_ret, "bond": bond_ret, "gold": gold_ret}).dropna()
        if len(df) < 120:
            return pd.Series(dtype=float)

        eq_bond_corr = df["eq"].rolling(60).corr(df["bond"])
        eq_gold_corr = df["eq"].rolling(60).corr(df["gold"])
        composite = -(eq_bond_corr + eq_gold_corr) / 2
        return composite.dropna()
