"""Tradability rules — vendored from v3/rules/tradability_rules.py.

Provides L2 soft rules for liquidity, volatility, and price filtering.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd

from analysis_v2.core.component import ComponentBase, ComponentMeta, Lifecycle

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)


def apply_tradability_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Basic tradability rules: suspension/ST/no volume/limit-up."""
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
    out["rule_level"] = "L1"
    return out


def liquidity_filter(
    df: pd.DataFrame,
    lookback_days: int = 20,
    adv_percentile: float = 0.10,
    min_adv: float = 1e6,
    volume_col: str = "volume",
) -> pd.DataFrame:
    """ADV-based liquidity filter (L2 soft rule).

    Args:
        df: Data with trade_date, instrument, volume columns.
        lookback_days: Days for ADV calculation.
        adv_percentile: ADV percentile threshold.
        min_adv: Minimum average daily volume in CNY.
        volume_col: Volume column name.

    Returns:
        DataFrame with pass_flag, reject_reason columns.
    """
    out = df[["trade_date", "instrument"]].copy()
    out["rule_id"] = "liquidity_adv"
    out["rule_level"] = "L2"

    if volume_col not in df.columns:
        out["pass_flag"] = 1
        out["reject_reason"] = ""
        return out

    adv_series = df.groupby("instrument")[volume_col].transform(
        lambda s: s.rolling(window=lookback_days, min_periods=10).mean()
    )
    adv_threshold = adv_series.quantile(adv_percentile)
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
    """Volatility anomaly filter (L2 soft rule).

    Args:
        df: Data with instrument and volatility columns.
        vol_col: Volatility column name.
        max_vol: Maximum volatility threshold.
        min_vol: Minimum volatility threshold.

    Returns:
        DataFrame with pass_flag, reject_reason columns.
    """
    out = df[["trade_date", "instrument"]].copy()
    out["rule_id"] = "volatility"
    out["rule_level"] = "L2"

    if vol_col not in df.columns:
        out["pass_flag"] = 1
        out["reject_reason"] = ""
        return out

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
    """Price anomaly filter (L2 soft rule).

    Args:
        df: Data with instrument and price columns.
        min_price: Minimum price threshold.
        max_price: Maximum price threshold.
        price_col: Price column name.

    Returns:
        DataFrame with pass_flag, reject_reason columns.
    """
    out = df[["trade_date", "instrument"]].copy()
    out["rule_id"] = "price"
    out["rule_level"] = "L2"

    if price_col not in df.columns:
        out["pass_flag"] = 1
        out["reject_reason"] = ""
        return out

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
    """Enhanced tradability rules: basic + liquidity + volatility + price.

    All rules are L2 soft rules, controlled via flags.

    Args:
        df: Raw data.
        include_liquidity: Enable ADV liquidity filter.
        include_volatility: Enable volatility filter.
        include_price: Enable price filter.

    Returns:
        Combined rule results.
    """
    results = []
    results.append(apply_tradability_rules(df))

    if include_liquidity:
        results.append(liquidity_filter(df))
    if include_volatility and "volatility_20d" in df.columns:
        results.append(volatility_filter(df))
    if include_price and "close" in df.columns:
        results.append(price_filter(df))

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
                    out.loc[idx, "reject_reason"] = r.loc[idx, "reject_reason"]
                    out.loc[idx, "rule_id"] = r.loc[idx, "rule_id"]
    return out


class TradabilityGateComponent(ComponentBase):
    """Tradability filtering as a Component.

    Required context panels:
        - ``market_data``: raw multi-index panel with rule columns.

    Produces panel:
        - ``tradability_results``: filtered DataFrame.
    """

    meta = ComponentMeta(
        name="tradability_gate",
        category="filtering",
        lifecycle=Lifecycle.CORE,
        depends_on=("market_data",),
        description="Tradability rules: suspension/ST/volume/liquidity/volatility/price",
    )

    def __init__(self, use_enhanced: bool = True):
        self.use_enhanced = use_enhanced

    def __call__(self, ctx: Context) -> pd.DataFrame:
        md = ctx.panel("market_data")
        logger.info(
            "TradabilityGate: filtering (enhanced=%s) on %s",
            self.use_enhanced,
            md.shape,
        )
        if self.use_enhanced:
            return apply_enhanced_tradability_rules(md)
        return apply_tradability_rules(md)


__all__ = [
    "TradabilityGateComponent",
    "apply_enhanced_tradability_rules",
    "apply_tradability_rules",
    "liquidity_filter",
    "price_filter",
    "volatility_filter",
]
