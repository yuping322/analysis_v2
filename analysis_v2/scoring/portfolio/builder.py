"""四维度组合的合成器

build_dimension_panel(dimension, ...) 的核心步骤:
1. 调 FactorAPI 一次性拉所有子因子 panel（date × symbol）
2. 缺失子因子：fallback 0 + 记到 missing_subfactors
3. 方向取反（short / auto）
4. 按日期截面 z-score（每列独立）
5. 加权求和后再次 z-score 归一

复用现有设施:
- FactorAPI.get_factors()：factors/api/core.py
- 截面 z-score：factor_batch/_cross_sectional_kernels.py
- safe_divide：core/utils.py
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from analysis_v2.factor_batch._cross_sectional_kernels import _cross_sectional_zscore

from .types import BuildResult, Dimension

logger = logging.getLogger(__name__)


def cross_sectional_zscore(panel: pd.DataFrame, eps: float = 1e-12) -> pd.DataFrame:
    """按日期截面 z-score（每列独立）。NaN 保留。"""
    if panel.empty:
        return panel
    mat = panel.values
    if not isinstance(mat.dtype, np.floating):
        mat = mat.astype(float)
    out = _cross_sectional_zscore(mat.astype(float))
    out = np.where(np.abs(out) < eps, 0.0, out)
    return pd.DataFrame(out, index=panel.index, columns=panel.columns)


def _apply_direction(panel: pd.DataFrame, direction: str) -> pd.DataFrame:
    """short / auto 方向取反。auto 暂等价 long，后续可接 IC 自适应。"""
    if direction == "short":
        return -panel
    return panel


def _fetch_subfactor_panels(
    factor_names: list[str],
    securities: list[str] | None,
    start: str | None,
    end: str | None,
    count: int | None,
) -> dict[str, pd.DataFrame]:
    """通过 FactorAPI 拉子因子 panel；任意失败返回空。"""
    from analysis_v2.factors.api.core import FactorAPI

    if not factor_names:
        return {}
    try:
        api = FactorAPI()
        result = api.get_factors(
            securities=securities,
            factors=factor_names,
            start_date=start,
            end_date=end,
            count=count,
            winsorize=True,
            standardize=False,
        )
    except Exception as exc:
        logger.warning("FactorAPI.get_factors failed: %s", exc)
        return {n: pd.DataFrame() for n in factor_names}

    out: dict[str, pd.DataFrame] = {}
    data = getattr(result, "data", {}) or {}
    for n in factor_names:
        if n in data and isinstance(data[n], pd.DataFrame) and not data[n].empty:
            out[n] = data[n]
        else:
            out[n] = pd.DataFrame()
    return out


def _align_panels(
    panels: dict[str, pd.DataFrame],
) -> tuple[pd.DatetimeIndex, list[str]]:
    """取所有非空 panel 的日期/股票交集。"""
    nonempty = [
        p for p in panels.values() if isinstance(p, pd.DataFrame) and not p.empty
    ]
    if not nonempty:
        return pd.DatetimeIndex([]), []
    common_idx = nonempty[0].index
    common_cols = nonempty[0].columns
    for p in nonempty[1:]:
        common_idx = common_idx.intersection(p.index)
        common_cols = common_cols.intersection(p.columns)
    return common_idx.sort_values(), sorted(common_cols)


def build_dimension_panel(
    dimension: Dimension,
    start: str | None = None,
    end: str | None = None,
    pool: str | list[str] | None = None,
    count: int | None = 252,
    min_coverage: float = 0.3,
) -> BuildResult:
    """构造单个维度的截面得分 panel。

    Args:
        dimension: 维度配置（含 sub_factors 与权重）
        start / end: 评估区间
        pool: 股票池（list[str] 或 named pool 字符串）
        count: 回看交易日
        min_coverage: 子因子在所有 symbol 上的最小有效覆盖率，低于此值记为缺失

    Returns:
        BuildResult: 含 panel (date × symbol) 与诊断信息
    """
    t0 = time.time()
    securities = pool if isinstance(pool, list) else None
    factor_names = dimension.sub_factor_names()
    raw = _fetch_subfactor_panels(factor_names, securities, start, end, count)

    missing: list[str] = []
    aligned_panels: dict[str, pd.DataFrame] = {}
    common_idx, common_cols = _align_panels(raw)

    for sf in dimension.sub_factors:
        if sf.name not in raw or raw[sf.name].empty:
            missing.append(sf.name)
            continue
        sub = raw[sf.name].reindex(index=common_idx, columns=common_cols)
        coverage = sub.notna().mean().mean()
        if coverage < min_coverage:
            missing.append(sf.name)
            continue
        # 截面 z-score 后再按方向取反
        z = cross_sectional_zscore(sub)
        z = _apply_direction(z, sf.direction)
        aligned_panels[sf.name] = z

    # 加权求和
    if not aligned_panels:
        elapsed = time.time() - t0
        return BuildResult(
            dimension=dimension.name,
            panel=pd.DataFrame(),
            sub_panels={},
            n_dates=0,
            n_symbols=0,
            n_subfactors=0,
            missing_subfactors=missing or factor_names,
            elapsed_s=elapsed,
        )

    weight_map: dict[str, float] = {sf.name: sf.weight for sf in dimension.sub_factors}
    weights_sum = sum(weight_map[n] for n in aligned_panels)
    if weights_sum <= 0:
        elapsed = time.time() - t0
        return BuildResult(
            dimension=dimension.name,
            panel=pd.DataFrame(),
            sub_panels=aligned_panels,
            n_dates=len(common_idx),
            n_symbols=len(common_cols),
            n_subfactors=len(aligned_panels),
            missing_subfactors=missing,
            elapsed_s=elapsed,
        )

    composite = None
    for name, panel in aligned_panels.items():
        w = weight_map[name] / weights_sum
        contribution = panel * w
        composite = (
            contribution
            if composite is None
            else composite.add(contribution, fill_value=0.0)
        )

    # 终态再 z-score 一次，让 panel 可直接喂给 fast_ic_eval
    composite = cross_sectional_zscore(composite.replace([np.inf, -np.inf], np.nan))

    elapsed = time.time() - t0
    return BuildResult(
        dimension=dimension.name,
        panel=composite,
        sub_panels=aligned_panels,
        n_dates=len(composite.index),
        n_symbols=len(composite.columns),
        n_subfactors=len(aligned_panels),
        missing_subfactors=missing,
        elapsed_s=elapsed,
    )


def mix_dimensions(
    panels: dict[str, pd.DataFrame],
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """把多个维度的 panel 加权求和，输出 ALL 面板。

    默认等权（每个维度 1/N）。未提供 panel 的维度按 0 权重处理。
    """
    nonempty = {k: v for k, v in panels.items() if v is not None and not v.empty}
    if not nonempty:
        return pd.DataFrame()
    if weights is None:
        weights = dict.fromkeys(nonempty, 1.0)
    w_sum = sum(weights.get(k, 0.0) for k in nonempty)
    if w_sum <= 0:
        return pd.DataFrame()
    common_idx = nonempty[next(iter(nonempty))].index
    common_cols = nonempty[next(iter(nonempty))].columns
    for p in nonempty.values():
        common_idx = common_idx.intersection(p.index)
        common_cols = common_cols.intersection(p.columns)
    if len(common_idx) == 0 or len(common_cols) == 0:
        return pd.DataFrame()

    out = pd.DataFrame(0.0, index=common_idx, columns=common_cols)
    for name, p in nonempty.items():
        w = weights.get(name, 0.0) / w_sum
        out = out.add(
            p.reindex(index=common_idx, columns=common_cols) * w, fill_value=0.0
        )
    return cross_sectional_zscore(out.replace([np.inf, -np.inf], np.nan))


__all__ = [
    "BuildResult",
    "build_dimension_panel",
    "cross_sectional_zscore",
    "mix_dimensions",
]
