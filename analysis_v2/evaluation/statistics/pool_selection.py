"""
股票池评分与 Top-N 选择模块

基于多因子综合评分进行股票筛选，支持行业分散化约束
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class PoolSelectionConfig:
    top_n: int = 50
    min_coverage: float = 0.8
    exclusion_list: list[str] = field(default_factory=list)
    diversity_constraint: str | None = None
    max_per_industry: int | None = None


@dataclass
class PoolSelectionResult:
    selected_stocks: list[str]
    scores: pd.Series
    all_scores: pd.Series
    industry_breakdown: dict[str, int]
    excluded_stocks: list[str]


def score_pool(
    factor_scores: pd.DataFrame,
    weights: dict[str, float] | None = None,
) -> pd.Series:
    if weights is None:
        weights = (
            {col: 1.0 / len(factor_scores.columns) for col in factor_scores.columns}
            if len(factor_scores.columns) > 0
            else {}
        )

    weight_s = pd.Series(weights)
    common = [c for c in factor_scores.columns if c in weight_s.index]
    if not common:
        return pd.Series(dtype=float)
    return factor_scores[common].dot(weight_s[common])


def coverage_filter(
    factor_values: dict[str, pd.Series],
    min_coverage: float,
) -> list[str]:
    available: dict[str, pd.Series] = {}
    for name, values in factor_values.items():
        valid = values.dropna()
        if len(valid) / max(len(values), 1) >= 0.5:
            available[name] = values

    if not available:
        return []

    all_stocks: set[str] = set()
    for v in available.values():
        all_stocks.update(v.index)

    n_factors = len(available)
    min_required = max(1, int(np.ceil(n_factors * min_coverage)))

    qualified: list[str] = []
    for stock in all_stocks:
        count = sum(
            1 for v in available.values() if stock in v.index and pd.notna(v.get(stock))
        )
        if count >= min_required:
            qualified.append(stock)

    return qualified


def select_top_n(
    scores: pd.Series,
    config: PoolSelectionConfig,
    stock_industries: dict[str, str] | None = None,
    valid_stocks: list[str] | None = None,
) -> PoolSelectionResult:
    scores = scores.dropna()

    if valid_stocks is not None and len(valid_stocks) > 0:
        scores = scores[scores.index.isin(valid_stocks)]

    excluded_stocks = [s for s in config.exclusion_list if s in scores.index]
    remaining = scores.drop(config.exclusion_list, errors="ignore")
    remaining = remaining.sort_values(ascending=False)

    selected: list[str] = []
    industry_count: dict[str, int] = {}

    for stock in remaining.index:
        if len(selected) >= config.top_n:
            break

        if config.diversity_constraint and stock_industries is not None:
            ind = stock_industries.get(stock)
            if ind is not None:
                if (
                    config.max_per_industry is not None
                    and industry_count.get(ind, 0) >= config.max_per_industry
                ):
                    continue
                industry_count[ind] = industry_count.get(ind, 0) + 1

        selected.append(stock)

    selected_scores = remaining.loc[selected]

    industry_breakdown: dict[str, int] = {}
    if stock_industries is not None:
        for s in selected:
            ind = stock_industries.get(s, "unknown")
            industry_breakdown[ind] = industry_breakdown.get(ind, 0) + 1

    return PoolSelectionResult(
        selected_stocks=selected,
        scores=selected_scores,
        all_scores=scores.sort_values(ascending=False),
        industry_breakdown=industry_breakdown,
        excluded_stocks=excluded_stocks,
    )
