"""
跨资产时序动量因子 — 独立 alpha 来源

Hurst-Ooi-Pedersen (2017) 管理期货趋势跟踪逻辑：
对每个资产独立计算时序动量信号（非截面排名），归一化到 [-1, 1] 后等权合成。

所有因子广播到全部 stock symbol，不依赖个股信息，与股票 beta 正交。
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
    """从 DataFrame 提取单列时间序列，兼容宽格式和窄格式"""
    if df is None or df.empty:
        return pd.Series(dtype=float)
    if column in df.columns:
        if "date" in df.columns:
            return df.set_index("date")[column].sort_index()
        return df[column].sort_index()
    if "indicator" in df.columns and "value" in df.columns:
        return df.set_index("date")["value"].sort_index()
    logger.warning("Column '%s' not found, cols=%s", column, list(df.columns))
    return pd.Series(dtype=float)


def _ts_momentum_signal(price: pd.Series, lookback: int) -> pd.Series:
    """时序动量信号：sign * magnitude, normalized by vol

    Moskowitz-Ooi-Pedersen 2012:
        signal = r_t / sigma_t  (past return scaled by ex-ante vol)
    输出范围 [-1, 1]
    """
    if price.empty or len(price) < lookback + 10:
        return pd.Series(dtype=float)
    ret = price.pct_change(fill_method=None)
    vol = ret.rolling(lookback).std() * np.sqrt(252)
    cum_ret = ret.rolling(lookback).sum()
    signal = cum_ret / (vol + 1e-12)
    signal = signal.clip(-3, 3) / 3.0
    return signal.dropna()


# ── 因子定义 ──

_TS_MOMENTUM_DEFS: list[tuple] = [
    (
        "gold_ts_momentum",
        "get_gold_price",
        "gold_price_usd",
        252,
        ["黄金时序动量", "gold_ts_mom"],
        "黄金时序动量信号（252日）",
        "COMEX 黄金期货的趋势跟踪信号。正信号=黄金处于上升趋势，"
        "负信号=黄金处于下降趋势。黄金趋势与股票beta低相关。",
    ),
    (
        "oil_ts_momentum",
        "get_crude_oil",
        "crude_oil_price",
        252,
        ["原油时序动量", "oil_ts_mom"],
        "原油时序动量信号（252日）",
        "WTI 原油的趋势跟踪信号。原油趋势反映全球增长预期，"
        "与股票beta有一定相关性但受供给冲击驱动时独立。",
    ),
    (
        "bond_price_momentum",
        "get_bond_yield",
        "yield_10y",
        252,
        ["债券价格动量", "bond_ts_mom"],
        "国债价格动量信号（252日，收益率取反）",
        "十年期国债收益率下降=债券价格上涨=正信号。"
        "债券在股票危机时通常上涨，提供负相关的独立 alpha。",
    ),
    (
        "fx_ts_momentum",
        "get_currency_exchange_rate",
        "usd_cny",
        252,
        ["汇率时序动量", "fx_ts_mom"],
        "USD/CNY 汇率动量信号（252日）",
        "人民币汇率趋势。人民币升值信号利好进口和航空板块，"
        "但本身作为宏观变量与个股alpha正交。",
    ),
    (
        "shibor_ts_momentum",
        "get_shibor_rate",
        "shibor_1w",
        126,
        ["Shibor动量", "利率动量"],
        "Shibor 1周利率动量信号（126日）",
        "短期资金成本的趋势。资金成本上行趋势=紧缩信号（负值），"
        "下行趋势=宽松信号（正值）。与股市beta相关性极低。",
    ),
]


def _register_momentum_factor(name, method, column, lookback, aliases, desc, detail):  # noqa: PLR0913
    def _compute(self, end_date=None, **kwargs) -> pd.Series:  # noqa: ARG001
        try:
            df = getattr(self.data_source, method)()
        except Exception as e:
            logger.warning("%s: data source error: %s", name, e)
            return pd.Series(dtype=float)
        price = _read_series(df, column)
        if price.empty:
            return pd.Series(dtype=float)
        if name == "bond_price_momentum":
            price = 1.0 / price.replace(0, np.nan)
        return _ts_momentum_signal(price, lookback)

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
    logger.debug("Registered cross-asset momentum factor: %s", name)


for _args in _TS_MOMENTUM_DEFS:
    _register_momentum_factor(*_args)


# ── 复合跨资产动量 ──


@FactorRegistry.register(
    "cross_asset_momentum",
    aliases=["跨资产动量", "ca_momentum"],
)
class CrossAssetMomentumFactor(MacroFactorBase):
    """跨资产时序动量复合信号：

    等权合成 gold/oil/bond/fx/shibor 的时序动量信号，
    提供真正独立于个股 beta 的绝对收益来源。
    """

    name = "cross_asset_momentum"
    _frequency = "daily"
    _publish_lag_days = 0
    _broadcast_to_all = True
    description = "跨资产时序动量复合信号（黄金/原油/债券/汇率/Shibor 等权）"
    detail = (
        "构造方法：将 gold_ts_momentum, oil_ts_momentum, bond_price_momentum, "
        "fx_ts_momentum, shibor_ts_momentum 五个信号的 z-score 等权合成为单一信号。\n"
        "经济含义：当多数资产处于同向趋势时值较高，反映跨资产一致性信号。\n"
        "独立 alpha 特征：该信号完全基于非股票资产，与股票 beta 的正交性高。"
    )

    def _compute_macro(self, end_date=None, **kwargs) -> pd.Series:
        sub_factors = [
            "gold_ts_momentum",
            "oil_ts_momentum",
            "bond_price_momentum",
            "fx_ts_momentum",
            "shibor_ts_momentum",
        ]
        signals: list[pd.Series] = []
        for name in sub_factors:
            try:
                factor = FactorRegistry.get(name)
                if factor is None:
                    continue
                ser = factor.compute("", end_date=end_date)
                if not ser.empty:
                    signals.append(ser)
            except Exception:
                logger.debug("cross_asset_momentum: skipping %s", name)
        if not signals:
            return pd.Series(dtype=float)
        # deduplicate index before concat to avoid "cannot reindex on an axis with duplicate labels"
        cleaned = []
        for s in signals:
            if s.index.duplicated().any():
                s = s[~s.index.duplicated(keep="last")]
            cleaned.append(s)
        aligned = pd.concat(cleaned, axis=1).dropna()
        if aligned.empty or aligned.shape[1] < 3:
            return pd.Series(dtype=float)
        return aligned.mean(axis=1, skipna=True)
