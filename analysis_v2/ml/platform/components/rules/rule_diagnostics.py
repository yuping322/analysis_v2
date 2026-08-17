"""Rule diagnostics — vendored from v3/rules/rule_diagnostics.py."""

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
    """Build rule diagnostic report.

    Args:
        df: Market data with trade_date / instrument / future_return_1d.
        rules: Rule results with pass_flag / reject_reason.
        score_df: Score data with ml_score.
        budget: Rule interception budget (e.g. 0.35 for 35%).

    Returns:
        Diagnostic report dictionary.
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
            "is_harmful": reason_alpha > overall_alpha,
        }

    over_budget = block_rate > budget
    budget_usage = block_rate / budget if budget > 0 else float("inf")
    adjustment_suggestion = _suggest_adjustment(block_rate, budget, reason_breakdown)

    return {
        "block_rate": block_rate,
        "rule_budget": budget,
        "over_budget": over_budget,
        "budget_usage_pct": float(budget_usage * 100),
        "blocked_alpha": blocked_alpha,
        "kept_alpha": kept_alpha,
        "overall_alpha": overall_alpha,
        "alpha_loss": blocked_alpha - kept_alpha,
        "by_reason": reason_breakdown,
        "adjustment_suggestion": adjustment_suggestion,
    }


def _suggest_adjustment(
    block_rate: float,
    budget: float,
    reason_breakdown: dict[str, dict],
) -> str:
    if block_rate <= budget:
        return f"Rules within budget ({block_rate:.1%} <= {budget:.1%}), no adjustment needed."
    harmful_rules = [
        r
        for r, info in reason_breakdown.items()
        if info.get("is_harmful", False) and r not in ("suspended", "st", "risk_flag")
    ]
    if harmful_rules:
        return (
            f"Over budget ({block_rate:.1%} > {budget:.1%}). "
            f"Relax the following rules that intercept positive-alpha stocks: {harmful_rules}. "
            "Hard rules (suspended/st/risk_flag) can't be relaxed."
        )
    return (
        f"Over budget ({block_rate:.1%} > {budget:.1%}). "
        "All rules intercept negative-alpha stocks. Increase budget threshold or reduce rules."
    )


def compute_rule_ic_impact(
    df: pd.DataFrame,
    rules: pd.DataFrame,
    score_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute IC impact of rule filtering: ML-only IC vs ML+Rule IC."""
    try:
        from scipy.stats import spearmanr
    except ImportError:
        return {"error": "scipy not installed"}

    import warnings

    import numpy as np

    merged = df.merge(rules, on=["trade_date", "instrument"], how="left").merge(
        score_df, on=["trade_date", "instrument"], how="left"
    )

    ic_ml_only_list: list[float] = []
    ic_ml_rule_list: list[float] = []

    for _date, group in merged.groupby("trade_date"):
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
