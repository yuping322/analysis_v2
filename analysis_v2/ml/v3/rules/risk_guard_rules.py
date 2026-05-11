"""
风险守卫规则模块（L2 软规则）

负责财务异常和风险相关的规则过滤：
- 连续亏损检测
- 负资产检测
- 市值过小过滤
- 行业黑名单
"""

from __future__ import annotations

import pandas as pd


def apply_risk_guard_rules(df: pd.DataFrame) -> pd.DataFrame:
    """基础风险守卫规则：risk_flag 标记的股票。"""
    out = df[["trade_date", "instrument"]].copy()
    if "risk_flag" not in df.columns:
        out["pass_flag"] = 1
        out["reject_reason"] = ""
        out["rule_id"] = "risk_guard"
        out["rule_level"] = "L1"
        return out
    blocked = df["risk_flag"].fillna(1) == 1
    out["pass_flag"] = (~blocked).astype(int)
    out["reject_reason"] = ""
    out.loc[blocked, "reject_reason"] = "risk_flag"
    out["rule_id"] = "risk_guard"
    out["rule_level"] = "L1"
    return out


def financial_anomaly_filter(
    df: pd.DataFrame,
    net_profit_col: str = "net_profit",
    total_assets_col: str = "total_assets",
    lookback_quarters: int = 4,
) -> pd.DataFrame:
    """财务异常过滤：连续亏损或净资产为负（L2 软规则）。

    Args:
        df: 包含 instrument 和财务数据的数据
        net_profit_col: 净利润列名
        total_assets_col: 总资产列名
        lookback_quarters: 回溯季度数（用于检测连续亏损）

    Returns:
        含 pass_flag, reject_reason 列的数据框
    """
    out = df[["trade_date", "instrument"]].copy()
    out["rule_id"] = "financial_anomaly"
    out["rule_level"] = "L2"

    blocked = pd.Series(False, index=df.index)

    # 净资产为负
    if total_assets_col in df.columns:
        negative_assets = df[total_assets_col].fillna(0) <= 0
        blocked = blocked | negative_assets

    # 连续亏损（最近 N 期净利润均为负）
    if net_profit_col in df.columns:
        consecutive_loss = (
            df.groupby("instrument")[net_profit_col].transform(
                lambda s: s.rolling(
                    window=lookback_quarters, min_periods=lookback_quarters
                ).min()
            )
            < 0
        )
        blocked = blocked | consecutive_loss

    out["pass_flag"] = (~blocked).astype(int)
    out["reject_reason"] = ""
    out.loc[blocked, "reject_reason"] = "financial_anomaly"

    return out


def market_cap_filter(
    df: pd.DataFrame,
    min_market_cap: float = 5e8,  # 5 亿
    market_cap_col: str = "market_cap",
) -> pd.DataFrame:
    """市值过滤：过滤市值过小的股票（L2 软规则）。

    Args:
        df: 包含 instrument 和市值列的数据
        min_market_cap: 最小市值阈值（元）
        market_cap_col: 市值列名

    Returns:
        含 pass_flag, reject_reason 列的数据框
    """
    out = df[["trade_date", "instrument"]].copy()
    out["rule_id"] = "market_cap"
    out["rule_level"] = "L2"

    if market_cap_col not in df.columns:
        out["pass_flag"] = 1
        out["reject_reason"] = ""
        return out

    small_cap = df[market_cap_col].fillna(0) < min_market_cap

    out["pass_flag"] = (~small_cap).astype(int)
    out["reject_reason"] = ""
    out.loc[small_cap, "reject_reason"] = "small_market_cap"

    return out


def consecutive_limit_filter(
    df: pd.DataFrame,
    is_limit_col: str = "is_limit",
    max_consecutive_days: int = 3,
) -> pd.DataFrame:
    """连续涨跌停过滤：连续 N 天涨跌停的股票（L2 软规则）。

    Args:
        df: 包含 instrument 和涨跌停标记列的数据
        is_limit_col: 涨跌停标记列名
        max_consecutive_days: 允许的最大连续涨跌停天数

    Returns:
        含 pass_flag, reject_reason 列的数据框
    """
    out = df[["trade_date", "instrument"]].copy()
    out["rule_id"] = "consecutive_limit"
    out["rule_level"] = "L2"

    if is_limit_col not in df.columns:
        out["pass_flag"] = 1
        out["reject_reason"] = ""
        return out

    # 计算连续涨跌停天数
    is_limit = df[is_limit_col].fillna(0) == 1
    consecutive_days = is_limit.groupby(df["instrument"]).transform(
        lambda s: s.groupby((~s).cumsum()).cumcount()
    )
    consecutive_limit = consecutive_days >= max_consecutive_days

    out["pass_flag"] = (~consecutive_limit).astype(int)
    out["reject_reason"] = ""
    out.loc[consecutive_limit, "reject_reason"] = "consecutive_limit"

    return out


def industry_blacklist_filter(
    df: pd.DataFrame,
    blacklist_industries: list[str] | None = None,
    industry_col: str = "industry",
) -> pd.DataFrame:
    """行业黑名单过滤：过滤指定行业的股票（L3 偏好规则）。

    Args:
        df: 包含 instrument 和行业列的数据
        blacklist_industries: 黑名单行业列表
        industry_col: 行业列名

    Returns:
        含 pass_flag, reject_reason 列的数据框
    """
    out = df[["trade_date", "instrument"]].copy()
    out["rule_id"] = "industry_blacklist"
    out["rule_level"] = "L3"  # 偏好规则

    if blacklist_industries is None:
        blacklist_industries = []

    if industry_col not in df.columns or not blacklist_industries:
        out["pass_flag"] = 1
        out["reject_reason"] = ""
        return out

    blacklisted = df[industry_col].isin(blacklist_industries)

    out["pass_flag"] = (~blacklisted).astype(int)
    out["reject_reason"] = ""
    out.loc[blacklisted, "reject_reason"] = "blacklist_industry"

    return out


def apply_enhanced_risk_guard_rules(
    df: pd.DataFrame,
    include_financial: bool = True,
    include_market_cap: bool = True,
    include_consecutive_limit: bool = True,
    include_industry_blacklist: bool = False,
    blacklist_industries: list[str] | None = None,
) -> pd.DataFrame:
    """增强的风险守卫规则：基础规则 + 财务异常 + 市值 + 连续涨跌停 + 行业黑名单。

    所有规则均为 L2/L3 软规则，可通过参数控制是否启用。

    Args:
        df: 原始数据
        include_financial: 是否启用财务异常过滤
        include_market_cap: 是否启用市值过滤
        include_consecutive_limit: 是否启用连续涨跌停过滤
        include_industry_blacklist: 是否启用行业黑名单过滤
        blacklist_industries: 黑名单行业列表

    Returns:
        合并后的规则结果
    """
    results = []

    # L1 基础规则
    results.append(apply_risk_guard_rules(df))

    # L2 增强规则
    if include_financial:
        results.append(financial_anomaly_filter(df))

    if include_market_cap and "market_cap" in df.columns:
        results.append(market_cap_filter(df))

    if include_consecutive_limit and "is_limit" in df.columns:
        results.append(consecutive_limit_filter(df))

    if include_industry_blacklist:
        results.append(industry_blacklist_filter(df, blacklist_industries))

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
            rejected_by_l2 = r[r["pass_flag"] == 0]
            for idx in rejected_by_l2.index:
                if out.loc[idx, "pass_flag"] == 1:
                    out.loc[idx, "pass_flag"] = 0
                    out.loc[idx, "reject_reason"] = r.loc[idx, "reject_reason"]
                    out.loc[idx, "rule_id"] = r.loc[idx, "rule_id"]
                    out.loc[idx, "rule_level"] = r.loc[idx, "rule_level"]

    return out
