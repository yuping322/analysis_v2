"""价量因子：动量、反转、换手率、波动率等。

所有因子均按 instrument 分组计算，使用历史数据（无未来信息）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.ml.v3.factors.factor_registry import FACTOR_REGISTRY, FactorMeta


def _rolling_return(df: pd.DataFrame, window: int) -> pd.Series:
    """N 日累计收益率（按 instrument 分组）。"""
    return (
        df.sort_values(["instrument", "trade_date"])
        .groupby("instrument")["close"]
        .transform(lambda s: s / s.shift(window) - 1)
    )


def _rolling_vol(df: pd.DataFrame, window: int) -> pd.Series:
    """N 日收益率标准差（历史波动率）。"""
    daily_ret = (
        df.sort_values(["instrument", "trade_date"])
        .groupby("instrument")["close"]
        .transform(lambda s: s.pct_change())
    )
    return (
        df.sort_values(["instrument", "trade_date"])
        .groupby("instrument")["close"]
        .transform(
            lambda s: s.pct_change().rolling(window, min_periods=window // 2).std()
        )
    )


def compute_mom_1m(df: pd.DataFrame) -> pd.Series:
    return _rolling_return(df, 21)


def compute_mom_3m(df: pd.DataFrame) -> pd.Series:
    return _rolling_return(df, 63)


def compute_mom_6m(df: pd.DataFrame) -> pd.Series:
    return _rolling_return(df, 126)


def compute_mom_12m(df: pd.DataFrame) -> pd.Series:
    """12 个月动量（跳过最近 1 个月，避免短期反转）。"""
    ret_12m = _rolling_return(df, 252)
    ret_1m = _rolling_return(df, 21)
    return ret_12m - ret_1m


def compute_reversal_1w(df: pd.DataFrame) -> pd.Series:
    """1 周短期反转（负动量）。"""
    return -_rolling_return(df, 5)


def compute_vol_20d(df: pd.DataFrame) -> pd.Series:
    """20 日历史波动率。"""
    return (
        df.sort_values(["instrument", "trade_date"])
        .groupby("instrument")["close"]
        .transform(lambda s: s.pct_change().rolling(20, min_periods=10).std())
    )


def compute_vol_60d(df: pd.DataFrame) -> pd.Series:
    """60 日历史波动率。"""
    return (
        df.sort_values(["instrument", "trade_date"])
        .groupby("instrument")["close"]
        .transform(lambda s: s.pct_change().rolling(60, min_periods=30).std())
    )


def compute_turnover_rate(df: pd.DataFrame) -> pd.Series:
    """换手率（volume / 流通股本，若无流通股本则用 volume 的 20 日均值归一化）。"""
    if "circulating_shares" in df.columns:
        return df["volume"] / df["circulating_shares"].replace(0, np.nan)
    # 退化：用 20 日均量归一化
    return (
        df.sort_values(["instrument", "trade_date"])
        .groupby("instrument")["volume"]
        .transform(lambda s: s / s.rolling(20, min_periods=5).mean())
    )


def compute_amihud_illiquidity(df: pd.DataFrame) -> pd.Series:
    """Amihud 非流动性指标：|return| / amount（20 日均值）。"""
    if "amount" not in df.columns:
        return pd.Series(np.nan, index=df.index)
    daily_ret = (
        df.sort_values(["instrument", "trade_date"])
        .groupby("instrument")["close"]
        .transform(lambda s: s.pct_change().abs())
    )
    illiq = daily_ret / df["amount"].replace(0, np.nan)
    return (
        df.sort_values(["instrument", "trade_date"])
        .groupby("instrument")
        .apply(lambda g: illiq.loc[g.index].rolling(20, min_periods=5).mean())
        .reset_index(level=0, drop=True)
    )


# 注册所有价量因子
_PRICE_VOLUME_FACTORS = [
    FactorMeta(
        "feat_mom_1m",
        "price_volume",
        "1个月动量",
        compute_mom_1m,
        requires_cols=["close"],
    ),
    FactorMeta(
        "feat_mom_3m",
        "price_volume",
        "3个月动量",
        compute_mom_3m,
        requires_cols=["close"],
    ),
    FactorMeta(
        "feat_mom_6m",
        "price_volume",
        "6个月动量",
        compute_mom_6m,
        requires_cols=["close"],
    ),
    FactorMeta(
        "feat_mom_12m",
        "price_volume",
        "12个月动量(跳过1月)",
        compute_mom_12m,
        requires_cols=["close"],
    ),
    FactorMeta(
        "feat_reversal_1w",
        "price_volume",
        "1周短期反转",
        compute_reversal_1w,
        requires_cols=["close"],
    ),
    FactorMeta(
        "feat_vol_20d",
        "price_volume",
        "20日历史波动率",
        compute_vol_20d,
        higher_is_better=False,
        requires_cols=["close"],
    ),
    FactorMeta(
        "feat_vol_60d",
        "price_volume",
        "60日历史波动率",
        compute_vol_60d,
        higher_is_better=False,
        requires_cols=["close"],
    ),
    FactorMeta(
        "feat_turnover_rate",
        "price_volume",
        "换手率",
        compute_turnover_rate,
        requires_cols=["volume"],
    ),
]

for _meta in _PRICE_VOLUME_FACTORS:
    FACTOR_REGISTRY.register(_meta)
