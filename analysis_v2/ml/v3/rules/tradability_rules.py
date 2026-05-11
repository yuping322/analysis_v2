"""
可交易性规则模块（L2 软规则）

负责流动性相关的规则过滤：
- ADV 百分比过滤
- 最小日均成交额过滤
- 波动率异常过滤
"""

from __future__ import annotations

import pandas as pd


def apply_tradability_rules(df: pd.DataFrame) -> pd.DataFrame:
    """基础可交易性规则：停牌/ST/无成交量/涨跌停。"""
    out = df[["trade_date", "instrument"]].copy()
    blocked = (
        (df["is_suspended"].fillna(0) == 1)
        | (df["is_st"].fillna(0) == 1)
        | (df["volume"].fillna(0) <= 0)
    )
    if "is_limit" in df.columns:
        blocked = blocked | (df["is_limit"].fillna(1) == 1)
    out["pass_flag"] = (~blocked).astype(int)
    out["reject_reason"] = ""
    out.loc[df["is_suspended"].fillna(0) == 1, "reject_reason"] = "suspended"
    out.loc[df["is_st"].fillna(0) == 1, "reject_reason"] = out["reject_reason"].mask(
        out["reject_reason"] == "", "st"
    )
    out.loc[df["volume"].fillna(0) <= 0, "reject_reason"] = out["reject_reason"].mask(
        out["reject_reason"] == "", "no_volume"
    )
    if "is_limit" in df.columns:
        out.loc[df["is_limit"].fillna(1) == 1, "reject_reason"] = out[
            "reject_reason"
        ].mask(out["reject_reason"] == "", "limit")
    out["rule_id"] = "tradability"
    out["rule_level"] = "L1"  # 硬规则
    return out


def liquidity_filter(
    df: pd.DataFrame,
    lookback_days: int = 20,
    adv_percentile: float = 0.10,
    min_adv: float = 1e6,
    volume_col: str = "volume",
) -> pd.DataFrame:
    """基于 ADV（Average Daily Volume）的流动性过滤（L2 软规则）。

    Args:
        df: 包含 trade_date, instrument, volume 列的数据
        lookback_days: 计算 ADV 的历史天数
        adv_percentile: ADV 分位数阈值（低于此分位数的股票被过滤）
        min_adv: 最小日均成交额（元），低于此值的股票被过滤
        volume_col: 成交量列名

    Returns:
        含 pass_flag, reject_reason 列的数据框
    """
    out = df[["trade_date", "instrument"]].copy()
    out["rule_id"] = "liquidity_adv"
    out["rule_level"] = "L2"

    if volume_col not in df.columns:
        out["pass_flag"] = 1
        out["reject_reason"] = ""
        return out

    # 计算每个股票的 ADV（最近 N 日平均成交量）
    adv_series = df.groupby("instrument")[volume_col].transform(
        lambda s: s.rolling(window=lookback_days, min_periods=10).mean()
    )

    # 计算 ADV 的分位数阈值
    adv_threshold = adv_series.quantile(adv_percentile)

    # 过滤条件：ADV 低于阈值 或 低于最小成交额
    low_liquidity = (adv_series < adv_threshold) | (adv_series < min_adv)

    out["pass_flag"] = (~low_liquidity).astype(int)
    out["reject_reason"] = ""
    out.loc[low_liquidity, "reject_reason"] = "low_adv"

    return out


def volatility_filter(
    df: pd.DataFrame,
    vol_col: str = "volatility_20d",
    max_vol: float = 0.5,
    min_vol: float = 0.001,
) -> pd.DataFrame:
    """波动率异常过滤：过滤波动率过高或过低的股票（L2 软规则）。

    Args:
        df: 包含 instrument 和波动率列的数据
        vol_col: 波动率列名
        max_vol: 最大波动率阈值，超过此值的股票被过滤
        min_vol: 最小波动率阈值，低于此值的股票被过滤

    Returns:
        含 pass_flag, reject_reason 列的数据框
    """
    out = df[["trade_date", "instrument"]].copy()
    out["rule_id"] = "volatility"
    out["rule_level"] = "L2"

    if vol_col not in df.columns:
        out["pass_flag"] = 1
        out["reject_reason"] = ""
        return out

    # 波动率异常：过高或过低
    abnormal_vol = (df[vol_col] > max_vol) | (df[vol_col] < min_vol)

    out["pass_flag"] = (~abnormal_vol).astype(int)
    out["reject_reason"] = ""
    out.loc[abnormal_vol, "reject_reason"] = "abnormal_volatility"

    return out


def price_filter(
    df: pd.DataFrame,
    min_price: float = 1.0,
    max_price: float = 1000.0,
    price_col: str = "close",
) -> pd.DataFrame:
    """价格异常过滤：过滤价格过低或过高的股票（L2 软规则）。

    Args:
        df: 包含 instrument 和价格列的数据
        min_price: 最低价格阈值，低于此值的股票被过滤
        max_price: 最高价格阈值，超过此值的股票被过滤
        price_col: 价格列名

    Returns:
        含 pass_flag, reject_reason 列的数据框
    """
    out = df[["trade_date", "instrument"]].copy()
    out["rule_id"] = "price"
    out["rule_level"] = "L2"

    if price_col not in df.columns:
        out["pass_flag"] = 1
        out["reject_reason"] = ""
        return out

    # 价格异常：过低或过高
    abnormal_price = (df[price_col] < min_price) | (df[price_col] > max_price)

    out["pass_flag"] = (~abnormal_price).astype(int)
    out["reject_reason"] = ""
    out.loc[abnormal_price, "reject_reason"] = "abnormal_price"

    return out


def apply_enhanced_tradability_rules(
    df: pd.DataFrame,
    include_liquidity: bool = True,
    include_volatility: bool = True,
    include_price: bool = True,
) -> pd.DataFrame:
    """增强的可交易性规则：基础规则 + 流动性 + 波动率 + 价格。

    所有规则均为 L2 软规则，可通过参数控制是否启用。

    Args:
        df: 原始数据
        include_liquidity: 是否启用 ADV 流动性过滤
        include_volatility: 是否启用波动率过滤
        include_price: 是否启用价格过滤

    Returns:
        合并后的规则结果
    """
    results = []

    # L1 基础规则
    results.append(apply_tradability_rules(df))

    # L2 增强规则
    if include_liquidity:
        results.append(liquidity_filter(df))

    if include_volatility and "volatility_20d" in df.columns:
        results.append(volatility_filter(df))

    if include_price and "close" in df.columns:
        results.append(price_filter(df))

    # 合并规则结果
    if not results:
        out = df[["trade_date", "instrument"]].copy()
        out["pass_flag"] = 1
        out["reject_reason"] = ""
        out["rule_id"] = "none"
        out["rule_level"] = "L0"
        return out

    # 只保留第一个结果的列（L1 规则优先）
    out = results[0][
        [
            "trade_date",
            "instrument",
            "pass_flag",
            "reject_reason",
            "rule_id",
            "rule_level",
        ]
    ].copy()

    # 如果有更多规则，检查是否需要更新 reject_reason（保留第一个拒绝原因）
    if len(results) > 1:
        for r in results[1:]:
            # 只有当 L1 通过但 L2 拒绝时才更新
            rejected_by_l2 = r[r["pass_flag"] == 0]
            for idx in rejected_by_l2.index:
                if out.loc[idx, "pass_flag"] == 1:
                    out.loc[idx, "reject_reason"] = r.loc[idx, "reject_reason"]
                    out.loc[idx, "rule_id"] = r.loc[idx, "rule_id"]

    return out
