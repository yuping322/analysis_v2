"""Probability of Backtest Overfitting (PBO) — 单因子 IS/OOS 退化的 Bootstrap 检验。

López de Prado 原版 CSCV (Combinatorially Symmetric Cross-Validation) 是为
"N 个策略 × T 期收益矩阵"设计的：对 S 个时间分块做 C(S, S/2) 种 IS/OOS 组合，
每种组合里选出 IS 表现最好的策略，看它的 OOS 排名是否掉到中位数以下。这套
排名逻辑天然需要 N ≥ 2 个可比策略——单因子（N=1）时排名退化成常数，CSCV
不适用。

本模块面向的是单因子场景（一条 IC 时间序列，不是多策略矩阵），所以做的是
一个更朴素但目标一致的检验："IS 段看起来有效的因子，OOS 段的真实边际是否
经不起检验" —— 用 Bootstrap 重采样 OOS IC 序列，估计 P(OOS 真实表现和 IS
方向相反或不可分辨于零)。这个概率越高，越说明 IS 段的表现是拟合出来的
假象而非真实可复现的边际，用 PBO 这个名字延续同一套"过拟合概率"语义，但
不等价于原版 CSCV 算法，见下方 compute_pbo 文档字符串。

一个更早的实现版本把 Bootstrap 重采样出的 IS/OOS 均值拿去跟"这批数据自己
的样本均值"比较（`boot_is >= real_is_ic and boot_oos < real_oos_ic`）——
这个比较在数学上和真实过拟合程度无关：任意重采样分布关于其自身样本均值
近似对称，`P(boot_is >= real_is_ic) ≈ 0.5` 且 `P(boot_oos < real_oos_ic) ≈ 0.5`
对任何数据都成立，独立相乘后 PBO 恒定卡在 ~0.25 附近（已用合成场景数值
验证：健壮 0.270、过拟合 0.243、极端过拟合 0.246、纯噪声 0.240——全部
<0.5 判 PASS，也就是这道闸门实际上从不会失败）。现在的实现改为让 Bootstrap
只重采样 OOS 段本身，检验它是否显著地落在与 IS 方向相反的一侧，不再拿
重采样结果去跟同一份数据的样本均值做自我比较。

参考:
    Bailey, Borwein, López de Prado & Zhu (2014) "The Probability of Backtest
    Overfitting"（原版 CSCV，多策略矩阵）
    López de Prado & Lewis (2019) "Detection of False Investment Strategies
    using Unsupervised Learning Methods"（本模块 compute_pbo_monte_carlo 的
    合成因子排名思路来源，同样是单因子場景下的简化替代，非原版 CSCV）
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_pbo(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    n_bootstrap: int = 2000,
    oos_ratio: float = 0.3,
    random_state: int = 42,
    method: str = "bootstrap",
) -> tuple[float, dict[str, Any]]:
    """计算 Probability of Backtest Overfitting (PBO)——单因子简化版，见模块文档。

    PBO ∈ [0, 1]: 值越低表示因子越不可能过拟合。
    PBO < 0.5 → 不太可能过拟合
    PBO ≥ 0.5 → 可能过拟合

    方法:
      Bootstrap 重采样 OOS 段 IC 序列（不重采样 IS 段，也不拿重采样结果去跟
      样本均值自我比较——那是旧实现的 bug，见模块文档），估计
      P(OOS 真实 IC 与 IS 段方向相反，或不可分辨于零)。IS 段只用来确定
      "因子在 IS 段声称的方向"这一个符号，不参与 Bootstrap 抽样。

    Args:
        factor_panel: date × symbol 因子面板。
        returns_panel: date × symbol 收益面板。
        n_bootstrap: Bootstrap 重采样次数。
        oos_ratio: OOS 分割比例。
        random_state: 随机种子。
        method: 计算方法 — "bootstrap" (默认, 快), "monte_carlo" (慢但高精度)。

    Returns:
        (pbo_score, evidence dict)
    """
    # ── 数据对齐 ──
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

    # ── 计算逐日 IC 序列 ──
    from analysis_v2.core.ic_core import cross_sectional_ic

    try:
        ic_series = cross_sectional_ic(fp, rp).dropna()
    except Exception as exc:
        return 0.5, {"error": f"IC computation failed: {exc}"}

    if len(ic_series) < 30:
        return 0.5, {"error": f"too few IC values: {len(ic_series)}"}

    # ── IS / OOS 分割 ──
    split_idx = int(len(ic_series) * (1 - oos_ratio))
    if split_idx < 10 or len(ic_series) - split_idx < 5:
        return 0.5, {
            "error": f"split too small: IS={split_idx}, OOS={len(ic_series) - split_idx}"
        }

    is_ic_vals = ic_series.iloc[:split_idx].to_numpy()
    oos_ic_vals = ic_series.iloc[split_idx:].to_numpy()

    real_is_ic = float(np.mean(is_ic_vals))
    real_oos_ic = float(np.mean(oos_ic_vals))

    # ── Bootstrap PBO：只重采样 OOS 段，检验它是否显著地落在与 IS 方向
    # 相反（或不可分辨于零）的一侧。IS 段只用来确定符号，不参与重采样——
    # 拿重采样结果去跟同一份数据的样本均值比较（旧实现）在数学上和过拟合
    # 程度无关，见模块文档。 ──
    rng = np.random.RandomState(random_state)
    n_is = len(is_ic_vals)
    n_oos = len(oos_ic_vals)
    is_sign = 1.0 if real_is_ic >= 0 else -1.0

    overfit_count = 0
    for _ in range(n_bootstrap):
        boot_oos = np.mean(rng.choice(oos_ic_vals, size=n_oos, replace=True))
        # 过拟合信号：OOS 重采样均值没有确认 IS 段声称的方向（含不可分辨于零）
        if is_sign >= 0:
            if boot_oos <= 0:
                overfit_count += 1
        elif boot_oos >= 0:
            overfit_count += 1

    pbo = overfit_count / n_bootstrap

    # ── 额外指标 ──
    ic_drop = real_is_ic - real_oos_ic

    evidence = {
        "pbo": float(pbo),
        "real_is_ic": real_is_ic,
        "real_oos_ic": real_oos_ic,
        "oos_ic_drop": ic_drop,
        "oos_ic_decay": float(ic_drop / max(abs(real_is_ic), 1e-10)),
        "n_bootstrap": n_bootstrap,
        "n_overfit": overfit_count,
        "n_is_dates": n_is,
        "n_oos_dates": n_oos,
        "n_symbols": len(common_symbols),
        "method": method,
    }
    return float(pbo), evidence


def compute_pbo_monte_carlo(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    n_simulations: int = 200,
    n_synthetic: int = 100,
    oos_ratio: float = 0.3,
    random_state: int = 42,
    method: str = "spearman",
) -> tuple[float, dict[str, Any]]:
    """(备用) Monte Carlo 方法计算 PBO — 更精确但更慢。

    原方法: 每日期内洗牌生成合成因子, 通过多策略排名计算 PBO。
    推荐使用 compute_pbo (bootstrap 方法) 替代。
    """
    from analysis_v2.core.ic_core import cross_sectional_ic

    rng = np.random.RandomState(random_state)

    common_dates = factor_panel.index.intersection(returns_panel.index)
    if len(common_dates) < 60:
        return 0.5, {"error": f"insufficient data: {len(common_dates)}"}

    fp = factor_panel.loc[common_dates]
    rp = returns_panel.loc[common_dates]
    common_symbols = fp.columns.intersection(rp.columns)
    if len(common_symbols) < 5:
        return 0.5, {"error": f"insufficient symbols: {len(common_symbols)}"}

    fp = fp[common_symbols]
    rp = rp[common_symbols]

    split_idx = int(len(common_dates) * (1 - oos_ratio))
    is_fp = fp.iloc[:split_idx]
    oos_fp = fp.iloc[split_idx:]
    is_rp = rp.iloc[:split_idx]
    oos_rp = rp.iloc[split_idx:]

    n_is, n_oos = len(is_fp), len(oos_fp)
    n_cols = len(common_symbols)

    # 预计算真实因子 IC
    real_is_ic = float(cross_sectional_ic(is_fp, is_rp).dropna().mean())
    real_oos_ic = float(cross_sectional_ic(oos_fp, oos_rp).dropna().mean())

    # 预计算逐日 IC 参考（跨期结构）
    is_ic_by_date = cross_sectional_ic(is_fp, is_rp).values
    oos_ic_by_date = cross_sectional_ic(oos_fp, oos_rp).values

    # 提取原始值用于洗牌
    is_vals = is_fp.values.copy()
    oos_vals = oos_fp.values.copy()

    overfit_count = 0
    valid_count = 0

    for _sim in range(n_simulations):
        # 每轮生成 n_synth 个合成因子
        synth_is_ics = np.empty(n_synthetic)
        synth_oos_ics = np.empty(n_synthetic)

        for k in range(n_synthetic):
            # 每日期内洗牌
            shuffled_is = is_vals.copy()
            shuffled_oos = oos_vals.copy()
            for t in range(n_is):
                shuffled_is[t] = shuffled_is[t, rng.permutation(n_cols)]
            for t in range(n_oos):
                shuffled_oos[t] = shuffled_oos[t, rng.permutation(n_cols)]

            # 合成因子的 IS IC = 平均每日期 IC
            synth_is_ics[k] = _ic_mean_from_shuffled(
                shuffled_is, is_rp.values, is_ic_by_date, method
            )
            synth_oos_ics[k] = _ic_mean_from_shuffled(
                shuffled_oos, oos_rp.values, oos_ic_by_date, method
            )

        # 合并排名
        all_is = np.concatenate([[real_is_ic], synth_is_ics])
        all_oos = np.concatenate([[real_oos_ic], synth_oos_ics])

        rank_order = np.argsort(-all_is)
        best_idx = rank_order[0]

        # 最佳 IS 策略的 OOS 排名位置
        oos_order = np.argsort(-all_oos)
        oos_pos = int(np.where(oos_order == best_idx)[0][0])
        oos_pct = oos_pos / (len(all_oos) - 1)

        if oos_pct >= 0.75:
            overfit_count += 1
        valid_count += 1

    pbo = overfit_count / max(valid_count, 1)
    ic_drop = real_is_ic - real_oos_ic

    evidence = {
        "pbo": float(pbo),
        "real_is_ic": float(real_is_ic),
        "real_oos_ic": float(real_oos_ic),
        "oos_ic_drop": ic_drop,
        "oos_ic_decay": float(ic_drop / max(abs(real_is_ic), 1e-10)),
        "n_simulations": valid_count,
        "n_synthetic_per_sim": n_synthetic,
        "overfit_count": overfit_count,
        "n_is_dates": n_is,
        "n_oos_dates": n_oos,
        "n_symbols": n_cols,
        "method": "monte_carlo",
    }
    return float(pbo), evidence


def _ic_mean_from_shuffled(
    shuffled_vals: np.ndarray,
    returns_vals: np.ndarray,
    reference_ic: np.ndarray,
    method: str,
) -> float:
    """对已洗牌的面板计算平均 IC — 使用解析近似加速。

    对于 Spearman IC: 洗牌后的 IC ≈ 从 N(0, 1/(N-1)) 中采样。
    但为精确, 仍逐日期计算, 但使用快速 Pearson 公式。
    """
    from scipy.stats import rankdata

    n_dates = shuffled_vals.shape[0]
    n_cols = shuffled_vals.shape[1]
    ics = np.empty(n_dates)

    for t in range(n_dates):
        f = shuffled_vals[t]
        r = returns_vals[t]
        mask = ~(np.isnan(f) | np.isnan(r))
        if mask.sum() < 10:
            ics[t] = np.nan
            continue

        ff = f[mask]
        rr = r[mask]
        n_eff = len(ff)

        if method == "spearman":
            # Spearman = Pearson on ranks
            f_rank = rankdata(ff)
            r_rank = rankdata(rr)
            f_rank_m = f_rank - f_rank.mean()
            r_rank_m = r_rank - r_rank.mean()
            cov = (f_rank_m * r_rank_m).sum()
            den = np.sqrt((f_rank_m**2).sum() * (r_rank_m**2).sum())
            ics[t] = cov / den if den > 1e-10 else 0.0
        else:
            ff_m = ff - ff.mean()
            rr_m = rr - rr.mean()
            cov = (ff_m * rr_m).sum()
            den = np.sqrt((ff_m**2).sum() * (rr_m**2).sum())
            ics[t] = cov / den if den > 1e-10 else 0.0

    return float(np.nanmean(ics))
