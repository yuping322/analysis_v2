"""规则诊断：命中率、alpha 截断分析、规则预算监控与动态调整。"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


def build_rule_report(
    df: pd.DataFrame,
    rules: pd.DataFrame,
    score_df: pd.DataFrame,
    budget: float,
) -> dict[str, Any]:
    """构建规则诊断报告。

    参数
    ----
    df : pd.DataFrame
        含 trade_date / instrument / future_return_1d 的市场数据。
    rules : pd.DataFrame
        含 trade_date / instrument / pass_flag / reject_reason 的规则结果。
    score_df : pd.DataFrame
        含 trade_date / instrument / ml_score 的打分数据。
    budget : float
        规则拦截率预算（如 0.35 表示 35%）。

    返回
    ----
    dict
        规则诊断报告，含拦截率、alpha 损耗、预算状态、分层分析。
    """
    merged = df.merge(rules, on=["trade_date", "instrument"], how="left").merge(
        score_df, on=["trade_date", "instrument"], how="left"
    )

    block_rate = float((merged["pass_flag"] == 0).mean())
    blocked_alpha = float(
        merged.loc[merged["pass_flag"] == 0, "future_return_1d"].mean()
    )
    kept_alpha = float(merged.loc[merged["pass_flag"] == 1, "future_return_1d"].mean())
    overall_alpha = float(merged["future_return_1d"].mean())

    # 按拒绝原因分层分析
    reason_breakdown: dict[str, dict] = {}
    for reason in merged["reject_reason"].dropna().unique():
        if not reason:
            continue
        reason_mask = merged["reject_reason"] == reason
        n_blocked = int(reason_mask.sum())
        reason_alpha = float(merged.loc[reason_mask, "future_return_1d"].mean())
        reason_breakdown[reason] = {
            "n_blocked": n_blocked,
            "block_rate": float(n_blocked / len(merged)),
            "blocked_alpha": reason_alpha,
            "alpha_loss_vs_overall": reason_alpha - overall_alpha,
            "is_harmful": reason_alpha > overall_alpha,  # 拦截了好股票
        }

    # 规则预算状态
    over_budget = block_rate > budget
    budget_usage = block_rate / budget if budget > 0 else float("inf")

    # 动态调整建议
    adjustment_suggestion = _suggest_adjustment(
        block_rate=block_rate,
        budget=budget,
        reason_breakdown=reason_breakdown,
    )

    return {
        "block_rate": block_rate,
        "rule_budget": budget,
        "over_budget": over_budget,
        "budget_usage_pct": float(budget_usage * 100),
        "blocked_alpha": blocked_alpha,
        "kept_alpha": kept_alpha,
        "overall_alpha": overall_alpha,
        "blocked_alpha_minus_kept_alpha": blocked_alpha - kept_alpha,
        "alpha_loss": blocked_alpha - kept_alpha,
        "by_reason": reason_breakdown,
        "adjustment_suggestion": adjustment_suggestion,
    }


def _suggest_adjustment(
    block_rate: float,
    budget: float,
    reason_breakdown: dict[str, dict],
) -> str:
    """根据拦截率和 alpha 损耗生成调整建议。"""
    if block_rate <= budget:
        return f"规则在预算内（{block_rate:.1%} ≤ {budget:.1%}），无需调整。"

    # 找出可以放松的规则（拦截了好股票的软规则）
    harmful_rules = [
        r
        for r, info in reason_breakdown.items()
        if info.get("is_harmful", False) and r not in ("suspended", "st", "risk_flag")
    ]

    if harmful_rules:
        return (
            f"超预算（{block_rate:.1%} > {budget:.1%}）。"
            f"建议放松以下规则（拦截了正 alpha 股票）：{harmful_rules}。"
            "硬规则（suspended/st/risk_flag）不可放松。"
        )
    return (
        f"超预算（{block_rate:.1%} > {budget:.1%}）。"
        "所有规则均在拦截负 alpha 股票，建议提高预算阈值或减少规则数量。"
    )


def compute_rule_ic_impact(
    df: pd.DataFrame,
    rules: pd.DataFrame,
    score_df: pd.DataFrame,
) -> dict[str, float]:
    """计算规则过滤对 IC 的影响：ML-only IC vs ML+Rule IC。

    返回
    ----
    dict
        含 ic_ml_only / ic_ml_rule / ic_diff / ic_diff_pct 的字典。
    """
    try:
        from scipy.stats import spearmanr
    except ImportError:
        return {"error": "scipy 未安装"}

    import numpy as np

    merged = df.merge(rules, on=["trade_date", "instrument"], how="left").merge(
        score_df, on=["trade_date", "instrument"], how="left"
    )

    ic_ml_only_list: list[float] = []
    ic_ml_rule_list: list[float] = []

    import warnings

    for date, group in merged.groupby("trade_date"):
        valid_all = group[["ml_score", "future_return_1d"]].dropna()
        valid_rule = group.loc[
            group["pass_flag"] == 1, ["ml_score", "future_return_1d"]
        ].dropna()

        if len(valid_all) >= 5:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                corr, _ = spearmanr(
                    valid_all["ml_score"], valid_all["future_return_1d"]
                )
            if not np.isnan(corr):
                ic_ml_only_list.append(float(corr))

        if len(valid_rule) >= 5:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                corr, _ = spearmanr(
                    valid_rule["ml_score"], valid_rule["future_return_1d"]
                )
            if not np.isnan(corr):
                ic_ml_rule_list.append(float(corr))

    import numpy as np

    ic_ml_only = float(np.mean(ic_ml_only_list)) if ic_ml_only_list else 0.0
    ic_ml_rule = float(np.mean(ic_ml_rule_list)) if ic_ml_rule_list else 0.0
    ic_diff = ic_ml_rule - ic_ml_only
    ic_diff_pct = ic_diff / abs(ic_ml_only) * 100 if ic_ml_only != 0 else 0.0

    return {
        "ic_ml_only": ic_ml_only,
        "ic_ml_rule": ic_ml_rule,
        "ic_diff": ic_diff,
        "ic_diff_pct": ic_diff_pct,
        "rule_improves_ic": ic_diff > 0,
    }
