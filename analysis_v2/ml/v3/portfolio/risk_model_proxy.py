"""简化风险模型代理：控制风格/行业/市值暴露，无需完整协方差矩阵。"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def compute_portfolio_exposure(
    weights: pd.DataFrame,
    market: pd.DataFrame,
    exposure_cols: list[str] | None = None,
) -> dict[str, float]:
    """计算组合在各风险因子上的加权暴露。

    参数
    ----
    weights : pd.DataFrame
        含 instrument / weight 的单截面权重。
    market : pd.DataFrame
        含 instrument 及风险因子列的市场数据。
    exposure_cols : list[str] | None
        风险因子列名，None 时自动检测常见列。

    返回
    ----
    dict[str, float]
        各风险因子的加权暴露值。
    """
    if exposure_cols is None:
        exposure_cols = [
            c
            for c in [
                "beta",
                "historical_sigma",
                "market_cap_tier",
                "debt_to_asset_ratio",
                "roe_ttm",
            ]
            if c in market.columns
        ]

    if not exposure_cols:
        return {}

    merged = weights.merge(
        market[["instrument"] + exposure_cols],
        on="instrument",
        how="left",
    )

    exposures: dict[str, float] = {}
    for col in exposure_cols:
        if col in merged.columns:
            weighted_exp = (merged["weight"] * merged[col].fillna(0)).sum()
            exposures[col] = float(weighted_exp)

    return exposures


def cap_sector_exposure(
    weights: pd.DataFrame,
    market: pd.DataFrame,
    sector_col: str = "industry",
    max_sector_weight: float = 0.3,
) -> pd.DataFrame:
    """行业暴露上限约束：单一行业权重不超过 max_sector_weight。

    参数
    ----
    weights : pd.DataFrame
        含 trade_date / instrument / weight 的权重数据。
    market : pd.DataFrame
        含 trade_date / instrument / industry 的市场数据。
    sector_col : str
        行业列名，默认 "industry"。
    max_sector_weight : float
        单一行业最大权重，默认 0.3（30%）。

    返回
    ----
    pd.DataFrame
        调整后的权重数据（行业权重已截断并重新归一化）。
    """
    if sector_col not in market.columns:
        logger.debug("cap_sector_exposure: 缺少 %s 列，跳过行业约束", sector_col)
        return weights.copy()

    out = weights.merge(
        market[["trade_date", "instrument", sector_col]],
        on=["trade_date", "instrument"],
        how="left",
    )

    # 按行业截断权重
    sector_weights = out.groupby(sector_col)["weight"].sum()
    over_budget_sectors = sector_weights[sector_weights > max_sector_weight].index

    if over_budget_sectors.empty:
        return weights.copy()

    for sector in over_budget_sectors:
        sector_mask = out[sector_col] == sector
        sector_total = out.loc[sector_mask, "weight"].sum()
        if sector_total > max_sector_weight:
            scale = max_sector_weight / sector_total
            out.loc[sector_mask, "weight"] *= scale
            logger.info(
                "行业约束：%s 权重从 %.1f%% 截断至 %.1f%%",
                sector,
                sector_total * 100,
                max_sector_weight * 100,
            )

    # 重新归一化
    total_w = out["weight"].sum()
    if total_w > 0:
        out["weight"] = out["weight"] / total_w

    return out[["trade_date", "instrument", "weight"]]


def compute_portfolio_beta(
    weights: pd.DataFrame,
    market: pd.DataFrame,
    beta_col: str = "beta",
) -> float:
    """计算组合加权 Beta。"""
    if beta_col not in market.columns:
        return 1.0
    merged = weights.merge(
        market[["instrument", beta_col]],
        on="instrument",
        how="left",
    )
    merged[beta_col] = merged[beta_col].fillna(1.0)
    return float((merged["weight"] * merged[beta_col]).sum())


def compute_effective_n(weights: pd.DataFrame) -> float:
    """有效持仓数（Herfindahl 指数的倒数）：衡量组合分散度。"""
    w = weights["weight"].values
    w = w[w > 0]
    if len(w) == 0:
        return 0.0
    return float(1.0 / (w**2).sum())
