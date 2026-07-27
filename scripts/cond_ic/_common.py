"""S*: 条件 IC 公共工具 — 抽离自 explorer / explorer_v2 / validators / range_analysis。

包含：
- bh_fdr_qvalues: BH-FDR 多重检验校正
- cs_ic_pair: 单截面 Spearman IC
- compute_ic_series: 时间序列 IC (向量化)
- ic_summary: IC 序列统计
- monotonicity: 分组收益单调性判别
- 通用 Path/sys.path bootstrap

所有 cond_ic 子脚本统一从这里 import。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

# 让 sibling 模块 (slicers) 也能直接 import
ROOT = Path(__file__).resolve().parents[2]
_SELF_DIR = Path(__file__).resolve().parent
for p in (ROOT, _SELF_DIR):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)


# ===================== BH-FDR =====================


def bh_fdr_qvalues(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR 校正。返回与 p_values 等长的 q_values 数组。"""
    n = len(p_values)
    if n == 0:
        return np.array([])
    order = np.argsort(p_values)
    p_sorted = p_values[order]
    q = np.empty(n)
    cumulative_min = 1.0
    for i in range(n - 1, -1, -1):
        q_i = p_sorted[i] * n / (i + 1)
        cumulative_min = min(cumulative_min, q_i)
        q[order[i]] = cumulative_min
    return q


# ===================== IC 计算 =====================


def cs_ic_pair(
    factor_row: pd.Series,
    returns_row: pd.Series,
    mask_row: pd.Series | None = None,
) -> float:
    """单截面 Spearman IC。mask_row 可选 (True = 纳入计算)。

    与原 explorer / explorer_v2 / cross_slice 各版本语义对齐:
    - 至少 30 个有效观测
    - 因子或收益为常量时返回 NaN
    - 没有 mask_row 时等价于全市场 IC
    """
    if mask_row is None:
        valid = factor_row.notna() & returns_row.notna()
    else:
        if mask_row.dtype != bool:
            mask_row = mask_row.astype(bool)
        valid = factor_row.notna() & returns_row.notna() & mask_row
    n = int(valid.sum())
    if n < 30:
        return float("nan")
    f = factor_row[valid].rank()
    r = returns_row[valid].rank()
    if f.std() == 0 or r.std() == 0:
        return float("nan")
    return float(f.corr(r))


def compute_ic_series(
    fdf: pd.DataFrame,
    rdt: pd.DataFrame,
    mask_df: pd.DataFrame | None = None,
    min_n: int = 30,
) -> np.ndarray:
    """每日 IC 序列 (向量化版, 不调任何内部函数)。

    NaN 行 (因子或收益缺失) 自动剔除; mask_df=False 的位置也置 NaN。
    """
    common = fdf.index.intersection(rdt.index)
    if len(common) == 0:
        return np.array([], dtype=float)
    f_df = fdf.loc[common]
    r_df = rdt.loc[common]
    if mask_df is not None:
        m_df = mask_df.loc[common]
        f_df = f_df.where(m_df.values, np.nan)
        r_df = r_df.where(m_df.values, np.nan)

    # pandas rank 默认保留 NaN
    f_ranked = f_df.rank(axis=1, method="average", numeric_only=False)
    r_ranked = r_df.rank(axis=1, method="average", numeric_only=False)

    f_arr = f_ranked.values
    r_arr = r_ranked.values
    f_means = np.nanmean(f_arr, axis=1, keepdims=True)
    r_means = np.nanmean(r_arr, axis=1, keepdims=True)
    f_c = np.where(np.isnan(f_arr - f_means), 0, f_arr - f_means)
    r_c = np.where(np.isnan(r_arr - r_means), 0, r_arr - r_means)

    valid_count = (~np.isnan(f_arr)) & (~np.isnan(r_arr))
    n = valid_count.sum(axis=1)

    f_sq = (f_c**2).sum(axis=1)
    r_sq = (r_c**2).sum(axis=1)
    denom = np.sqrt(f_sq * r_sq)
    cov = (f_c * r_c).sum(axis=1)
    corr = np.where(denom > 0, cov / denom, np.nan)
    corr = np.where(n >= min_n, corr, np.nan)
    return corr


def ic_summary(ics) -> dict:
    """IC 序列统计。

    IR = mean/std (日频, 不年化, 因子研究标准做法)。
    p_value 来自 t = mean / (std / sqrt(n))。
    """
    arr = np.array([x for x in ics if not np.isnan(x)], dtype=float)
    if len(arr) < 5:
        return {"mean": np.nan, "ir": np.nan, "p": np.nan, "n": 0, "pos_frac": np.nan}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else np.nan
    if std and not np.isnan(std) and std > 1e-10:
        t_stat = float(mean / (std / np.sqrt(len(arr))))
        p_val = float(2 * sp_stats.t.sf(abs(t_stat), df=len(arr) - 1))
        ir = float(mean / std)
    else:
        t_stat, p_val, ir = np.nan, np.nan, np.nan
    pos_frac = float((arr > 0).mean()) if mean > 0 else float((arr < 0).mean())
    return {
        "mean": mean,
        "ir": ir,
        "p": p_val,
        "n": len(arr),
        "pos_frac": pos_frac,
    }


# ===================== 分组单调性 =====================


def monotonicity(means: np.ndarray) -> str:
    """检测分组收益单调性: mono_inc / mono_dec / convex / concave / non_mono。

    - mono_inc:  至少 80% 上升, 下降 <= 2
    - mono_dec:  至少 80% 下降, 上升 <= 2
    - concave:   最大值在中间 (2 ~ n-3), 整体 >= 6 组
    - convex:    最小值在中间
    - non_mono:  其它
    """
    means = np.asarray(means, dtype=float)
    if means.size < 2:
        return "non_monotonic"
    diffs = np.diff(means)
    n_inc = int((diffs > 0).sum())
    n_dec = int((diffs < 0).sum())
    n = len(diffs)
    if n_inc >= n * 0.8 and n_dec <= 2:
        return "mono_increasing"
    if n_dec >= n * 0.8 and n_inc <= 2:
        return "mono_decreasing"
    min_idx = int(np.argmin(means))
    max_idx = int(np.argmax(means))
    if means.size >= 6 and 2 <= min_idx <= means.size - 3:
        return "concave"
    if means.size >= 6 and 2 <= max_idx <= means.size - 3:
        return "convex"
    return "non_monotonic"
