"""
时间序列百分位归一化与复合评分模块

时间序列因子评分，包含 rolling percentile/zscore 归一化、
指数衰减加权、动态 IC 权重调整
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class TemporalScoreConfig:
    normalization_method: str = "percentile"
    percentile_rolling_window: int = 252
    decay_half_life: int = 63
    outlier_clip: float = 0.01


@dataclass
class TemporalFactorScore:
    factor_name: str
    raw_values: pd.Series
    normalized_values: pd.Series
    scores: pd.Series
    score_components: dict[str, pd.Series]


@dataclass
class CompositeScoreResult:
    factor_scores: list[TemporalFactorScore]
    composite: pd.DataFrame
    weights: dict[str, float]


def percentile_normalize(series: pd.Series, window: int = 252) -> pd.Series:
    series = series.replace([np.inf, -np.inf], np.nan)

    def _rank(x):
        if len(x) == 0:
            return np.nan
        last = x[-1]
        if np.isnan(last):
            return np.nan
        valid = x[~np.isnan(x)]
        if len(valid) < 2:
            return 0.5
        return float(np.mean(valid <= last))

    return series.rolling(window, min_periods=1).apply(_rank, raw=True)


def zscore_normalize(series: pd.Series, window: int = 252) -> pd.Series:
    series = series.replace([np.inf, -np.inf], np.nan)
    roll_mean = series.rolling(window, min_periods=1).mean()
    roll_std = series.rolling(window, min_periods=1).std(ddof=0).replace(0, np.nan)
    z = (series - roll_mean) / roll_std
    z = z.clip(-3, 3)
    return (z + 3) / 6


def exponential_weight(length: int, half_life: int) -> pd.Series:
    t = np.arange(length)
    w = np.power(2, -t / max(half_life, 1))
    return pd.Series(w / w.sum())


def compute_dynamic_weights(
    ic_history: dict[str, pd.Series],
    half_life: int = 63,
) -> dict[str, float]:
    ic_ewmas: dict[str, float] = {}
    for factor, ic_series in ic_history.items():
        clean = ic_series.replace([np.inf, -np.inf], np.nan).dropna()
        if len(clean) == 0:
            ic_ewmas[factor] = 0.0
        else:
            ewma = clean.ewm(halflife=half_life, min_periods=1).mean().iloc[-1]
            ic_ewmas[factor] = max(ewma, 0.0) if not np.isnan(ewma) else 0.0

    total = sum(ic_ewmas.values())
    if total > 0:
        return {k: v / total for k, v in ic_ewmas.items()}

    n = len(ic_ewmas)
    if n > 0:
        equal = 1.0 / n
        return dict.fromkeys(ic_ewmas, equal)
    return {}


def compute_temporal_score(
    factor_values: dict[str, pd.Series],
    config: TemporalScoreConfig | None = None,
    ic_history: dict[str, pd.Series] | None = None,
) -> CompositeScoreResult:
    config = config or TemporalScoreConfig()

    factor_scores_list: list[TemporalFactorScore] = []
    all_scores: dict[str, pd.Series] = {}

    for factor_name, values in factor_values.items():
        clean = values.replace([np.inf, -np.inf], np.nan)

        if config.normalization_method == "percentile":
            normalized = percentile_normalize(clean, config.percentile_rolling_window)
        elif config.normalization_method == "zscore":
            normalized = zscore_normalize(clean, config.percentile_rolling_window)
        elif config.normalization_method == "minmax":
            min_val = clean.min()
            max_val = clean.max()
            normalized = (clean - min_val) / (max_val - min_val + 1e-10)
        else:
            normalized = percentile_normalize(clean, config.percentile_rolling_window)

        clip_low = normalized.quantile(config.outlier_clip)
        clip_high = normalized.quantile(1 - config.outlier_clip)
        normalized = normalized.clip(clip_low, clip_high)

        weights = exponential_weight(len(normalized), config.decay_half_life)
        weighted = normalized * weights.values

        fs = TemporalFactorScore(
            factor_name=factor_name,
            raw_values=values,
            normalized_values=normalized,
            scores=weighted,
            score_components={"normalized": normalized, "temporal_weighted": weighted},
        )
        factor_scores_list.append(fs)
        all_scores[factor_name] = weighted

    if ic_history is not None:
        weights_dict = compute_dynamic_weights(ic_history, config.decay_half_life)
    else:
        n = len(factor_values)
        weights_dict = dict.fromkeys(factor_values, 1.0 / n) if n > 0 else {}

    composite = pd.DataFrame(all_scores)

    return CompositeScoreResult(
        factor_scores=factor_scores_list,
        composite=composite,
        weights=weights_dict,
    )
