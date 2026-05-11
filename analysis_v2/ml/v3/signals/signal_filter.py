"""信号过滤：Rule 过滤（非优化约束），支持分层规则（硬/软/偏好）。"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

# 规则分级
RULE_LEVEL_HARD = "hard"  # L1：合规/不可交易，不可放松
RULE_LEVEL_RISK = "risk"  # L2：风险规则，可参数化
RULE_LEVEL_PREF = "preference"  # L3：偏好规则，默认弱化


def apply_tiered_rules(
    df: pd.DataFrame,
    rule_results: list[dict],
    budget: float = 0.35,
) -> pd.DataFrame:
    """应用分层规则过滤，超预算时自动降低软规则强度。

    参数
    ----
    df : pd.DataFrame
        含 trade_date / instrument 的数据框。
    rule_results : list[dict]
        每条规则的结果，格式：
        {
            "rule_id": str,
            "level": "hard" | "risk" | "preference",
            "pass_flag": pd.Series (bool),
            "reject_reason": str,
        }
    budget : float
        规则总拦截率预算，默认 0.35（35%）。

    返回
    ----
    pd.DataFrame
        含 trade_date / instrument / pass_flag / reject_reason / active_rules 的结果。
    """
    out = df[["trade_date", "instrument"]].copy()
    out["pass_flag"] = 1
    out["reject_reason"] = ""

    # 先应用硬规则（不可放松）
    hard_rules = [r for r in rule_results if r.get("level") == RULE_LEVEL_HARD]
    for rule in hard_rules:
        blocked = ~rule["pass_flag"]
        out.loc[blocked, "pass_flag"] = 0
        out.loc[blocked & (out["reject_reason"] == ""), "reject_reason"] = rule[
            "rule_id"
        ]

    # 检查当前拦截率
    current_block_rate = (out["pass_flag"] == 0).mean()
    logger.info(
        "硬规则后拦截率：%.1f%%（预算=%.1f%%）", current_block_rate * 100, budget * 100
    )

    # 应用风险规则（可参数化）
    risk_rules = [r for r in rule_results if r.get("level") == RULE_LEVEL_RISK]
    for rule in risk_rules:
        if current_block_rate >= budget:
            logger.warning("已超预算，跳过风险规则：%s", rule["rule_id"])
            continue
        blocked = ~rule["pass_flag"] & (out["pass_flag"] == 1)
        out.loc[blocked, "pass_flag"] = 0
        out.loc[blocked, "reject_reason"] = rule["rule_id"]
        current_block_rate = (out["pass_flag"] == 0).mean()

    # 应用偏好规则（超预算时跳过）
    pref_rules = [r for r in rule_results if r.get("level") == RULE_LEVEL_PREF]
    for rule in pref_rules:
        if current_block_rate >= budget:
            logger.info("已超预算，跳过偏好规则：%s", rule["rule_id"])
            continue
        blocked = ~rule["pass_flag"] & (out["pass_flag"] == 1)
        out.loc[blocked, "pass_flag"] = 0
        out.loc[blocked, "reject_reason"] = rule["rule_id"]
        current_block_rate = (out["pass_flag"] == 0).mean()

    final_block_rate = (out["pass_flag"] == 0).mean()
    logger.info(
        "分层规则过滤完成：最终拦截率=%.1f%%，预算=%.1f%%，%s",
        final_block_rate * 100,
        budget * 100,
        "超预算" if final_block_rate > budget else "在预算内",
    )

    out["active_rules"] = len(hard_rules) + len(risk_rules) + len(pref_rules)
    return out
