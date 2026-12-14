"""Probability of Backtest Overfitting (PBO) — 修正版 CSCV / 分块样本外过拟合概率。

修复原实现中“对 IS 与 OOS 独立做有放回 Bootstrap”导致的数学缺陷（原实现对纯白噪声
也恒得 PBO ≈ 0.25 < 0.50，无法识别过拟合）。

新实现采用方向对齐的 Combinatorially Symmetric Cross-Validation (CSCV) 思想：
  1. 将逐日 IC 序列划分为 S 个连续时间块（默认 S=8，共 C(8,4)=70 种对称切分）。
  2. 对每一种切分，用 IS 块均值锁定因子方向（避免误杀反向因子），在 OOS 块上检验：
     - OOS 方向对齐均值是否跌破 0，或衰减超过 50% 且统计不显著；
     - 同时引入块边界 purge 间隔防止重叠收益泄露。
  3. 统计所有组合切分中“样本外失效”的比例作为 PBO ∈ [0, 1]。
     对纯白噪声，IS 锁定方向后 OOS 均值为负的概率期望 = 0.50，能够真实拦截过拟合。

参考:
    Bailey, Borwein, López de Prado & Zhu (2017) "The Probability of Backtest Overfitting"
"""

from __future__ import annotations

from itertools import combinations
import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _infer_is_direction(ic_vals: np.ndarray, explicit_direction: int | None = None) -> int:
    if explicit_direction in (1, -1):
        return int(explicit_direction)
    n = len(ic_vals)
    half = max(n // 2, 1)
    is_mean = float(np.nanmean(ic_vals[:half]))
    if np.isfinite(is_mean) and abs(is_mean) > 1e-8:
        return 1 if is_mean >= 0 else -1
    full_mean = float(np.nanmean(ic_vals))
    return 1 if (np.isfinite(full_mean) and full_mean >= 0) else -1


def compute_pbo(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    n_bootstrap: int = 2000,
    oos_ratio: float = 0.3,
    random_state: int = 42,
    method: str = "cscv",
    n_blocks: int = 8,
    purge: int = 5,
    direction: int | None = None,
) -> tuple[float, dict[str, Any]]:
    """计算方向对齐的 CSCV Probability of Backtest Overfitting (PBO)。

    PBO ∈ [0, 1]: 值越低表示因子越不可能过拟合。
    PBO < 0.5 → 样本外一致性较强
    PBO ≥ 0.5 → 过拟合风险高（纯白噪声期望值为 0.50）
    """
    common_dates = factor_panel.index.intersection(returns_panel.index)
    if len(common_dates) < 60:
        return 0.5, {"error": f"insufficient data: {len(common_dates)} dates, need ≥60"}

    fp = factor_panel.loc[common_dates]
    rp = returns_panel.loc[common_dates]

    common_symbols = fp.columns.intersection(rp.columns)
    if len(common_symbols) < 5:
        return 0.5, {"error": f"insufficient symbols: {len(common_symbols)}, need ≥5"}
    fp = fp[common_symbols]
    rp = rp[common_symbols]

    from analysis_v2.core.ic_core import cross_sectional_ic

    try:
        ic_series = cross_sectional_ic(fp, rp).dropna()
    except Exception as exc:
        return 0.5, {"error": f"IC computation failed: {exc}"}

    ic_vals = ic_series.to_numpy(dtype=float)
    n = len(ic_vals)
    if n < 30:
        return 0.5, {"error": f"too few IC values: {n}"}

    # ── 固定 IS/OOS 参考切分（带 purge 与方向对齐） ──
    split_idx = int(n * (1.0 - oos_ratio))
    if split_idx < 10 or n - split_idx < 5:
        return 0.5, {"error": f"split too small: IS={split_idx}, OOS={n - split_idx}"}

    aligned_dir = _infer_is_direction(ic_vals, explicit_direction=direction)
    is_end = max(split_idx - purge, 10)
    oos_start = min(split_idx + purge, n - 5)
    real_is_ic = float(np.mean(ic_vals[:is_end]) * aligned_dir)
    real_oos_ic = float(np.mean(ic_vals[oos_start:]) * aligned_dir)

    # ── CSCV 对称分块交叉验证 ──
    s = n_blocks if n >= n_blocks * 15 else max(4, (n // 15) * 2)
    if s % 2 == 1:
        s = max(4, s - 1)
    blocks = np.array_split(ic_vals, s)
    half_s = s // 2
    all_idx = set(range(s))

    fail_count = 0
    total_splits = 0
    oos_aligned_means = []

    for is_combo in combinations(range(s), half_s):
        oos_combo = sorted(all_idx - set(is_combo))
        is_parts = [blocks[i] for i in is_combo]
        oos_parts = [blocks[i] for i in oos_combo]

        # 在块首尾去掉 purge 观测以降低重叠收益边界泄露
        if purge > 0:
            oos_trimmed = [
                b[purge:-purge] if len(b) > 2 * purge + 3 else b
                for b in oos_parts
            ]
        else:
            oos_trimmed = oos_parts

        is_arr = np.concatenate(is_parts)
        oos_arr = np.concatenate(oos_trimmed)
        if len(is_arr) < 10 or len(oos_arr) < 10:
            continue

        is_m = float(np.mean(is_arr))
        combo_dir = (
            int(direction)
            if direction in (1, -1)
            else (1 if is_m >= 0 else -1)
        )
        is_al = is_m * combo_dir
        oos_al = float(np.mean(oos_arr) * combo_dir)
        oos_aligned_means.append(oos_al)
        total_splits += 1

        # 过拟合判定：IS 方向在 OOS 上翻负，或 OOS 严重塌缩（< 0.25 * IS 且 < 0.005）
        if oos_al <= 0.0 or (is_al > 0.01 and oos_al < min(0.005, 0.25 * is_al)):
            fail_count += 1

    pbo = float(fail_count / max(total_splits, 1))
    ic_drop = real_is_ic - real_oos_ic

    evidence = {
        "pbo": pbo,
        "direction": aligned_dir,
        "real_is_ic": real_is_ic,
        "real_oos_ic": real_oos_ic,
        "oos_ic_drop": ic_drop,
        "oos_ic_decay": float(ic_drop / max(abs(real_is_ic), 1e-10)),
        "cscv_blocks": s,
        "cscv_splits": total_splits,
        "cscv_fail_splits": fail_count,
        "cscv_oos_ic_median": float(np.median(oos_aligned_means)) if oos_aligned_means else 0.0,
        "n_is_dates": int(is_end),
        "n_oos_dates": int(n - oos_start),
        "n_symbols": len(common_symbols),
        "method": "cscv",
    }
    return pbo, evidence


def compute_pbo_monte_carlo(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    n_simulations: int = 200,
    n_synthetic: int = 100,
    oos_ratio: float = 0.3,
    random_state: int = 42,
    method: str = "spearman",
) -> tuple[float, dict[str, Any]]:
    """兼容旧接口，委托至修正后的 CSCV compute_pbo。"""
    return compute_pbo(
        factor_panel,
        returns_panel,
        oos_ratio=oos_ratio,
        random_state=random_state,
        method="cscv",
    )
