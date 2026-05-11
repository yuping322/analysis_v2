"""
规则注册表

统一管理和应用所有规则：
- L1 硬规则：停复牌、ST、涨跌停（不可绕过）
- L2 软规则：流动性、波动率、财务异常（市值可调整）
- L3 偏好规则：行业黑名单、市值偏好（可选）
"""

from __future__ import annotations

import pandas as pd


def apply_all_rules(
    df: pd.DataFrame,
    use_enhanced: bool = True,
) -> pd.DataFrame:
    """应用所有规则。

    Args:
        df: 原始数据
        use_enhanced: 是否使用增强规则（包含 L2 软规则）

    Returns:
        含 pass_flag, reject_reason, rule_id 列的数据框
    """
    if use_enhanced:
        return _apply_enhanced_rules(df)
    return _apply_basic_rules(df)


def _apply_basic_rules(df: pd.DataFrame) -> pd.DataFrame:
    """基础规则：只有 L1 硬规则。"""
    from analysis_v2.ml.v3.rules.risk_guard_rules import apply_risk_guard_rules
    from analysis_v2.ml.v3.rules.tradability_rules import apply_tradability_rules

    r1 = apply_tradability_rules(df)
    r2 = apply_risk_guard_rules(df)

    merged = r1.merge(
        r2,
        on=["trade_date", "instrument"],
        how="inner",
        suffixes=("_tradability", "_risk"),
    )
    merged["pass_flag"] = (
        (merged["pass_flag_tradability"] == 1) & (merged["pass_flag_risk"] == 1)
    ).astype(int)

    merged["reject_reason"] = ""
    merged.loc[merged["pass_flag_tradability"] == 0, "reject_reason"] = merged[
        "reject_reason_tradability"
    ]
    merged.loc[
        (merged["pass_flag"] == 0)
        & (merged["reject_reason"] == "")
        & (merged["pass_flag_risk"] == 0),
        "reject_reason",
    ] = merged["reject_reason_risk"]
    merged["rule_id"] = "combined"
    merged["rule_level"] = "L1"

    return merged[
        [
            "trade_date",
            "instrument",
            "pass_flag",
            "reject_reason",
            "rule_id",
            "rule_level",
        ]
    ]


def _apply_enhanced_rules(df: pd.DataFrame) -> pd.DataFrame:
    """增强规则：L1 硬规则 + L2/L3 软规则。"""
    from analysis_v2.ml.v3.rules.risk_guard_rules import (
        apply_enhanced_risk_guard_rules,
    )
    from analysis_v2.ml.v3.rules.tradability_rules import (
        apply_enhanced_tradability_rules,
    )

    # L1 硬规则
    r1 = apply_enhanced_tradability_rules(
        df, include_liquidity=False, include_volatility=False, include_price=False
    )
    r2 = apply_enhanced_risk_guard_rules(
        df,
        include_financial=False,
        include_market_cap=False,
        include_consecutive_limit=False,
        include_industry_blacklist=False,
    )

    # L2 软规则
    r3 = apply_enhanced_tradability_rules(
        df, include_liquidity=True, include_volatility=False, include_price=False
    )
    r4 = apply_enhanced_risk_guard_rules(
        df,
        include_financial=True,
        include_market_cap=True,
        include_consecutive_limit=False,
        include_industry_blacklist=False,
    )

    # 合并所有结果
    all_rules = [r1, r2, r3, r4]

    # 基础合并逻辑
    merged = all_rules[0][
        [
            "trade_date",
            "instrument",
            "pass_flag",
            "reject_reason",
            "rule_id",
            "rule_level",
        ]
    ].copy()
    merged = merged.rename(
        columns={
            "pass_flag": "pass_flag_base",
            "reject_reason": "reject_reason_base",
            "rule_id": "rule_id_base",
            "rule_level": "rule_level_base",
        }
    )

    # 计算综合 pass_flag（L1 必须通过，L2 可选）
    merged["pass_flag"] = merged["pass_flag_base"]
    merged["reject_reason"] = merged["reject_reason_base"]
    merged["rule_id"] = merged["rule_id_base"]
    merged["rule_level"] = merged["rule_level_base"]

    # L1 通过但 L2 拒绝的标记为 L2 软规则拒绝
    for r in all_rules[2:]:
        r_renamed = r.rename(
            columns={
                "pass_flag": "pass_flag_l2",
                "reject_reason": "reject_reason_l2",
                "rule_id": "rule_id_l2",
                "rule_level": "rule_level_l2",
            }
        )
        merged = merged.merge(r_renamed, on=["trade_date", "instrument"], how="left")

        # 只有 L1 通过但 L2 拒绝时才更新
        l2_rejected = merged["pass_flag_l2"].fillna(1) == 0
        l1_passed = merged["pass_flag_base"] == 1
        update_mask = l2_rejected & l1_passed

        merged.loc[update_mask, "reject_reason"] = merged.loc[
            update_mask, "reject_reason_l2"
        ]
        merged.loc[update_mask, "rule_id"] = merged.loc[update_mask, "rule_id_l2"]
        merged.loc[update_mask, "rule_level"] = "L2"

        # 删除临时列
        merged = merged.drop(
            columns=["pass_flag_l2", "reject_reason_l2", "rule_id_l2", "rule_level_l2"]
        )

    return merged[
        [
            "trade_date",
            "instrument",
            "pass_flag",
            "reject_reason",
            "rule_id",
            "rule_level",
        ]
    ]


def get_rule_statistics(rule_df: pd.DataFrame) -> dict:
    """获取规则统计信息。

    Args:
        rule_df: apply_all_rules 返回的结果

    Returns:
        统计信息字典
    """
    total = len(rule_df)
    blocked = (rule_df["pass_flag"] == 0).sum()
    pass_rate = 1 - blocked / total if total > 0 else 0

    # 按 rule_level 统计
    level_stats = {}
    for level in ["L1", "L2", "L3"]:
        level_df = rule_df[rule_df.get("rule_level", "") == level]
        level_blocked = (level_df["pass_flag"] == 0).sum() if len(level_df) > 0 else 0
        level_stats[level] = {
            "blocked": int(level_blocked),
            "pass_rate": 1 - level_blocked / len(level_df)
            if len(level_df) > 0
            else 1.0,
        }

    # 按 reject_reason 统计
    reason_stats = (
        rule_df[rule_df["pass_flag"] == 0]["reject_reason"].value_counts().to_dict()
    )

    return {
        "total": total,
        "blocked": int(blocked),
        "pass_rate": float(pass_rate),
        "by_level": level_stats,
        "by_reason": reason_stats,
    }
