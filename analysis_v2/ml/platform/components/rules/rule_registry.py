"""Rule registry — unified application of all rules.

Vendored from v3/rules/rule_registry.py.

Provides:
- ``apply_all_rules``: apply L1 + L2 rules to a DataFrame.
- ``get_rule_statistics``: diagnostics on rule pass rates.
- ``RuleChainComponent``: Platform Component wrapper.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import pandas as pd

from analysis_v2.core.component import ComponentBase, ComponentMeta, Lifecycle
from analysis_v2.ml.platform.components.rules.risk_guard_rules import (
    apply_enhanced_risk_guard_rules,
    apply_risk_guard_rules,
)
from analysis_v2.ml.platform.components.rules.tradability_rules import (
    apply_enhanced_tradability_rules,
    apply_tradability_rules,
)

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


def apply_all_rules(
    df: pd.DataFrame,
    use_enhanced: bool = True,
) -> pd.DataFrame:
    """Apply all rules (L1 hard rules + L2 soft rules).

    Args:
        df: Raw data with trade_date, instrument, and rule columns.
        use_enhanced: Whether to include L2 soft rules.

    Returns:
        DataFrame with pass_flag, reject_reason, rule_id, rule_level columns.
    """
    if use_enhanced:
        return _apply_enhanced_rules(df)
    return _apply_basic_rules(df)


def _apply_basic_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Basic rules: L1 hard rules only."""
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
    """Enhanced rules: L1 hard rules + L2 soft rules."""
    # L1 hard rules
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

    # L2 soft rules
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

    all_rules = [r1, r2, r3, r4]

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

    merged["pass_flag"] = merged["pass_flag_base"]
    merged["reject_reason"] = merged["reject_reason_base"]
    merged["rule_id"] = merged["rule_id_base"]
    merged["rule_level"] = merged["rule_level_base"]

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

        l2_rejected = merged["pass_flag_l2"].fillna(1) == 0
        l1_passed = merged["pass_flag_base"] == 1
        update_mask = l2_rejected & l1_passed

        merged.loc[update_mask, "reject_reason"] = merged.loc[
            update_mask, "reject_reason_l2"
        ]
        merged.loc[update_mask, "rule_id"] = merged.loc[update_mask, "rule_id_l2"]
        merged.loc[update_mask, "rule_level"] = "L2"

        merged = merged.drop(
            columns=[
                "pass_flag_l2",
                "reject_reason_l2",
                "rule_id_l2",
                "rule_level_l2",
            ]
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


def get_rule_statistics(rule_df: pd.DataFrame) -> dict[str, Any]:
    """Get rule statistics.

    Args:
        rule_df: Result from apply_all_rules.

    Returns:
        Dictionary with statistics.
    """
    total = len(rule_df)
    blocked = (rule_df["pass_flag"] == 0).sum()
    pass_rate = 1 - blocked / total if total > 0 else 0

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


class RuleChainComponent(ComponentBase):
    """Chain all rules as a single Component.

    Reads a raw market-data panel from Context,
    applies all rules (tradability + risk + optional regime/event rules),
    and writes the rule results back.

    Required context panels:
        - ``market_data``: raw multi-index panel with rule columns.

    Produces panel:
        - ``rule_results``: filtered DataFrame with pass_flag/reject_reason.
    """

    meta = ComponentMeta(
        name="rule_chain",
        category="filtering",
        lifecycle=Lifecycle.CORE,
        depends_on=("market_data",),
        description="Chain all rules: tradability + risk guard + optional",
    )

    def __init__(self, use_enhanced: bool = True):
        self.use_enhanced = use_enhanced

    def __call__(self, ctx: Context) -> pd.DataFrame:
        md = ctx.panel("market_data")
        logger.info(
            "RuleChain: applying rules (enhanced=%s) on %s", self.use_enhanced, md.shape
        )
        return apply_all_rules(md, use_enhanced=self.use_enhanced)


__all__ = [
    "RuleChainComponent",
    "apply_all_rules",
    "get_rule_statistics",
]
