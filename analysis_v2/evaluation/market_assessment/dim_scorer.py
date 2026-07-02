
"""
维度得分合成模块 — 对每个维度的子因子做标准化并合成为单一得分。

核心 API:
- compute_dim_scores(): 合成各维度得分
- get_latest_scores(): 最近 N 天的维度得分快照
- get_dim_trend(): 维度趋势方向
- compute_score_percentile(): 历史滚动百分位
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_MIN_SYMBOLS_CROSS_SECTIONAL = 5


def _winsorize_series(s: pd.Series, limits: float = 5.0) -> pd.Series:
    """对序列进行缩尾处理（百分比）。"""
    lower = np.nanpercentile(s, limits)
    upper = np.nanpercentile(s, 100 - limits)
    return s.clip(lower, upper)



def _time_series_zscore(panel: pd.DataFrame, winsorize: float = 5.0) -> pd.DataFrame:
    """
    Time-series z-score: normalize each symbol against its own history.
    Fallback when cross-sectional is not feasible (n_symbols < _MIN_SYMBOLS_CROSS_SECTIONAL).
    """
    mean = panel.mean(axis=0)
    std = panel.std(axis=0).replace(0, np.nan)
    z = panel.sub(mean, axis=1).div(std, axis=1)
    z = z.clip(-3, 3)
    return z


def _time_series_rank(panel: pd.DataFrame) -> pd.DataFrame:
    """Time-series percentile rank: each symbol ranked against its own history."""
    return panel.rank(axis=0, pct=True)


def _cross_sectional_zscore(
    panel: pd.DataFrame,
    winsorize: float = 5.0,
    n_symbols: int = 0,
) -> pd.DataFrame:
    """
    Normalize panel (date x symbol).
    
    - If n_symbols >= _MIN_SYMBOLS_CROSS_SECTIONAL: cross-sectional z-score per date
    - If n_symbols < _MIN_SYMBOLS_CROSS_SECTIONAL: time-series z-score per symbol
    
    z = (x - mean) / std, clip to [-3, 3].
    """
    if n_symbols < _MIN_SYMBOLS_CROSS_SECTIONAL:
        logger.debug("  Fallback to time-series z-score (n_symbols=%d < min=%d)",
                     n_symbols, _MIN_SYMBOLS_CROSS_SECTIONAL)
        return _time_series_zscore(panel, winsorize)

    mean = panel.mean(axis=1)
    std = panel.std(axis=1).replace(0, np.nan)
    z = panel.sub(mean, axis=0).div(std, axis=0)
    z = z.clip(-3, 3)
    return z


def _cross_sectional_rank(
    panel: pd.DataFrame,
    n_symbols: int = 0,
) -> pd.DataFrame:
    """
    Rank panel (date x symbol).
    
    - If n_symbols >= _MIN_SYMBOLS_CROSS_SECTIONAL: cross-sectional rank per date
    - If n_symbols < _MIN_SYMBOLS_CROSS_SECTIONAL: time-series rank per symbol
    """
    if n_symbols < _MIN_SYMBOLS_CROSS_SECTIONAL:
        logger.debug("  Fallback to time-series rank (n_symbols=%d < min=%d)",
                     n_symbols, _MIN_SYMBOLS_CROSS_SECTIONAL)
        return _time_series_rank(panel)

    ranks = panel.rank(axis=1, pct=True)
    return ranks


def _count_valid_factors(
    dim_panels: dict[str, pd.DataFrame],
) -> pd.Series:
    """统计每个日期有多少个有效（非全NaN）的因子。"""
    valid_counts = []
    for fname, panel in dim_panels.items():
        valid = panel.notna().sum(axis=1) > 0
        valid_counts.append(valid.astype(int))
    if not valid_counts:
        return pd.Series(dtype=int)
    return pd.concat(valid_counts, axis=1).sum(axis=1)


def compute_dim_scores(
    dim_factors: dict[str, dict[str, pd.DataFrame]],
    dim_config: dict[str, dict] | None = None,
    method: str = "ew",
    winsorize_pct: float = 5.0,
    use_rank: bool = False,
) -> pd.DataFrame:
    """
    对指定维度集的每个维度，合成复合得分。
    
    Args:
        dim_factors: {维度名: {因子名: DataFrame(date × symbol)}}  
                    来自 factor_loader.load_dimensions()
        dim_config: 维度配置（确定 invert 列表）
        method: 合成方法
            - "ew": 等权 z-score 平均
            - "rank": 等权百分位排名平均
        winsorize_pct: 缩尾百分比 (default 5%)
        use_rank: 是否使用百分位排名代替 z-score
    
    Returns:
        DataFrame(date × dim)，其中 dim 是维度名
    """
    from .factor_loader import DIMENSION_FACTOR_MAP
    if dim_config is None:
        dim_config = DIMENSION_FACTOR_MAP

    t0 = time.time()
    score_panels: list[pd.DataFrame] = []
    dim_names: list[str] = []

    for dim, panels in dim_factors.items():
        if not panels:
            logger.warning("Dimension '%s' has no factor panels, skipping", dim)
            continue

        cfg = dim_config.get(dim, {})
        invert_set = set(cfg.get("invert", []))
        factors_in_dim = panels  # {name: panel}

        # Normalize each factor panel
        z_factors: list[pd.DataFrame] = []
        valid_factor_names: list[str] = []

        n_symbols = 0

        for fname, panel in factors_in_dim.items():
            # Skip if all NaN
            if panel.isna().all().all():
                continue

            if n_symbols == 0:
                n_symbols = panel.shape[1]

            # Cross-sectional normalization
            if use_rank:
                normed = _cross_sectional_rank(panel, n_symbols=n_symbols)
            else:
                normed = _cross_sectional_zscore(panel, winsorize_pct, n_symbols=n_symbols)

            # Invert if needed
            if fname in invert_set:
                normed = -normed
                invert_set.discard(fname)

            z_factors.append(normed)
            valid_factor_names.append(fname)

        if not z_factors:
            logger.warning("Dimension '%s': no valid factors after normalization", dim)
            continue

        # Composite: equal-weight average of z-scores
        composite = pd.concat(z_factors, axis=0, keys=valid_factor_names)
        composite = composite.groupby(level=1).mean()  # average by (date, symbol)

        score_panels.append(composite)
        dim_names.append(dim)

        logger.info(
            "  %s: %d/%d factors → composite (%.0f dates, %.0f symbols)",
            dim, len(valid_factor_names), len(panels),
            composite.index.get_level_values("date").nunique()
            if isinstance(composite.index, pd.MultiIndex) else len(composite),
            composite.columns.nunique()
            if isinstance(composite.columns, pd.MultiIndex) else len(composite.columns),
        )

    if not score_panels:
        logger.warning("No dimensions produced valid scores")
        return pd.DataFrame()

    # Stack into (date × dim) matrix
    # Each composite is DataFrame(date, symbol) — need to average across symbols
    dim_averages: dict[str, pd.Series] = {}
    for dim, panel in zip(dim_names, score_panels):
        # Cross-sectional average (market neutral: average of all stocks)
        avg = panel.mean(axis=1)
        dim_averages[dim] = avg

    result = pd.DataFrame(dim_averages)
    result.index.name = "date"

    logger.info(
        "Computed scores for %d dimensions in %.1fs",
        len(result.columns), time.time() - t0,
    )
    return result


def compute_dim_scores_panel(
    dim_factors: dict[str, dict[str, pd.DataFrame]],
    dim_config: dict[str, dict] | None = None,
    method: str = "ew",
    winsorize_pct: float = 5.0,
    use_rank: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    返回每个维度的完整 panel（date × symbol），而不是跨截面平均。
    适合做组合构建或进一步分析。
    
    Returns:
        {维度名: DataFrame(date × symbol) 复合得分}
    """
    from .factor_loader import DIMENSION_FACTOR_MAP
    if dim_config is None:
        dim_config = DIMENSION_FACTOR_MAP

    result: dict[str, pd.DataFrame] = {}
    for dim, panels in dim_factors.items():
        if not panels:
            continue

        cfg = dim_config.get(dim, {})
        invert_set = set(cfg.get("invert", []))

        z_factors = []
        for fname, panel in panels.items():
            if panel.isna().all().all():
                continue
            if use_rank:
                normed = _cross_sectional_rank(panel)
            else:
                normed = _cross_sectional_zscore(panel, winsorize_pct)
            if fname in invert_set:
                normed = -normed
            z_factors.append(normed)

        if not z_factors:
            continue

        composite = sum(z_factors) / len(z_factors)
        result[dim] = composite

    return result


def get_latest_scores(
    scores: pd.DataFrame,
    n_days: int = 5,
) -> pd.DataFrame:
    """取最近 N 天的维度得分快照。"""
    if scores.empty:
        return scores
    n = min(n_days, len(scores))
    return scores.tail(n)


def get_dim_trend(
    scores: pd.DataFrame,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """
    计算每个维度在不同窗口上的趋势（均值变化）。
    
    Returns:
        DataFrame(index=dimension, columns=window, values=change)
        正值表示上升，负值表示下降。
    """
    if windows is None:
        windows = [5, 20, 60]

    if scores.empty:
        return pd.DataFrame(index=scores.columns, columns=windows)

    trends: dict[int, pd.Series] = {}
    for w in windows:
        if len(scores) >= w + 1:
            recent = scores.tail(w).mean()
            prior = scores.tail(w * 2).head(w).mean() if len(scores) >= w * 2 else 0
            change = recent - prior
        else:
            change = pd.Series(0.0, index=scores.columns)
        trends[w] = change

    return pd.DataFrame(trends).T


def compute_score_percentile(
    scores: pd.DataFrame,
    lookback: int = 252,
) -> pd.DataFrame:
    """
    计算每个维度在历史滚动窗口中的百分位位置。
    
    Returns:
        DataFrame(index=date, columns=dimension, values=percentile 0-1)
    """
    if scores.empty:
        return scores

    result = scores.rank(pct=True, axis=0)
    return result


def get_dim_interpretation(
    score: float,
    percentile: float,
    trend_5d: float,
    dim_name: str = "",
) -> str:
    """
    根据维度得分、百分位和趋势给出文字解读。
    """
    parts = []
    
    # Level
    if score > 0.5:
        parts.append("极度强势")
    elif score > 0.2:
        parts.append("偏强")
    elif score < -0.5:
        parts.append("极度弱势")
    elif score < -0.2:
        parts.append("偏弱")
    else:
        parts.append("中性")
    
    # Percentile
    if percentile > 0.9:
        parts.append("(历史高位)")
    elif percentile < 0.1:
        parts.append("(历史低位)")
    
    # Trend
    if trend_5d > 0.05:
        parts.append("↑加速")
    elif trend_5d > 0.02:
        parts.append("↑微升")
    elif trend_5d < -0.05:
        parts.append("↓加速")
    elif trend_5d < -0.02:
        parts.append("↓微降")
    
    return " ".join(parts)


if __name__ == "__main__":
    import sys
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        stream=sys.stdout,
    )

    from .factor_loader import load_dimensions, get_preset

    print("=" * 60)
    print("维度得分合成测试 (4D)")
    print("=" * 60)
    
    dims = get_preset("4d")
    factors = load_dimensions(
        dims,
        start_date="2026-05-01",
        end_date="2026-05-30",
    )
    
    scores = compute_dim_scores(factors)
    print(f"\\nScores shape: {scores.shape}")
    print(f"\\nLatest 5 days:")
    latest = get_latest_scores(scores)
    print(latest.to_string())
    
    print(f"\\nTrends:")
    trends = get_dim_trend(scores)
    print(trends.to_string())
    
    print(f"\\nPercentiles:")
    pct = compute_score_percentile(scores)
    print(pct.tail(5).to_string())
