"""Risk guard rules — vendored from v3/rules/risk_guard_rules.py.

Provides L2 soft rules for financial anomaly, market cap, limit, and industry
blacklist filtering.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd

from analysis_v2.core.component import ComponentBase, ComponentMeta, Lifecycle

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


def apply_risk_guard_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Basic risk guard rules: risk_flag marked stocks."""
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
    """Financial anomaly filter: consecutive losses or negative equity (L2 soft rule).

    Args:
        df: Data with instrument and financial columns.
        net_profit_col: Net profit column name.
        total_assets_col: Total assets column name.
        lookback_quarters: Lookback quarters for consecutive loss detection.

    Returns:
        DataFrame with pass_flag, reject_reason columns.
    """
    out = df[["trade_date", "instrument"]].copy()
    out["rule_id"] = "financial_anomaly"
    out["rule_level"] = "L2"

    blocked = pd.Series(False, index=df.index)

    if total_assets_col in df.columns:
        negative_assets = df[total_assets_col].fillna(0) <= 0
        blocked = blocked | negative_assets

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
    min_market_cap: float = 5e8,
    market_cap_col: str = "market_cap",
) -> pd.DataFrame:
    """Market cap filter: filter stocks with too small market cap (L2 soft rule).

    Args:
        df: Data with instrument and market cap columns.
        min_market_cap: Minimum market cap threshold (CNY).
        market_cap_col: Market cap column name.

    Returns:
        DataFrame with pass_flag, reject_reason columns.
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
    """Consecutive limit filter (L2 soft rule).

    Args:
        df: Data with instrument and limit columns.
        is_limit_col: Limit indicator column name.
        max_consecutive_days: Max allowed consecutive limit days.

    Returns:
        DataFrame with pass_flag, reject_reason columns.
    """
    out = df[["trade_date", "instrument"]].copy()
    out["rule_id"] = "consecutive_limit"
    out["rule_level"] = "L2"

    if is_limit_col not in df.columns:
        out["pass_flag"] = 1
        out["reject_reason"] = ""
        return out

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
    """Industry blacklist filter (L3 preference rule).

    Args:
        df: Data with instrument and industry columns.
        blacklist_industries: List of blacklisted industries.
        industry_col: Industry column name.

    Returns:
        DataFrame with pass_flag, reject_reason columns.
    """
    out = df[["trade_date", "instrument"]].copy()
    out["rule_id"] = "industry_blacklist"
    out["rule_level"] = "L3"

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
    """Enhanced risk guard rules: basic + financial + market cap + limit + industry.

    All rules are L2/L3 soft rules, controlled via flags.

    Args:
        df: Raw data.
        include_financial: Enable financial anomaly filter.
        include_market_cap: Enable market cap filter.
        include_consecutive_limit: Enable consecutive limit filter.
        include_industry_blacklist: Enable industry blacklist filter.
        blacklist_industries: Blacklisted industry list.

    Returns:
        Combined rule results.
    """
    results = []
    results.append(apply_risk_guard_rules(df))

    if include_financial:
        results.append(financial_anomaly_filter(df))
    if include_market_cap and "market_cap" in df.columns:
        results.append(market_cap_filter(df))
    if include_consecutive_limit and "is_limit" in df.columns:
        results.append(consecutive_limit_filter(df))
    if include_industry_blacklist:
        results.append(industry_blacklist_filter(df, blacklist_industries))

    if not results:
        out = df[["trade_date", "instrument"]].copy()
        out["pass_flag"] = 1
        out["reject_reason"] = ""
        out["rule_id"] = "none"
        out["rule_level"] = "L0"
        return out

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


class RiskGuardComponent(ComponentBase):
    """Risk guard filtering as a Component.

    Required context panels:
        - ``market_data``: raw multi-index panel with rule columns.

    Produces panel:
        - ``risk_guard_results``: filtered DataFrame.
    """

    meta = ComponentMeta(
        name="risk_guard_gate",
        category="filtering",
        lifecycle=Lifecycle.CORE,
        depends_on=("market_data",),
        description="Risk guard rules: risk_flag/financial/market_cap/limit/industry",
    )

    def __init__(self, use_enhanced: bool = True):
        self.use_enhanced = use_enhanced

    def __call__(self, ctx: Context) -> pd.DataFrame:
        md = ctx.panel("market_data")
        logger.info(
            "RiskGuard: filtering (enhanced=%s) on %s",
            self.use_enhanced,
            md.shape,
        )
        if self.use_enhanced:
            return apply_enhanced_risk_guard_rules(md)
        return apply_risk_guard_rules(md)


__all__ = [
    "RiskGuardComponent",
    "apply_enhanced_risk_guard_rules",
    "apply_risk_guard_rules",
    "consecutive_limit_filter",
    "financial_anomaly_filter",
    "industry_blacklist_filter",
    "market_cap_filter",
]
