"""
dim_metrics.py — 统一维度收益计算

从因子面板计算维度日收益（多空分位价差），支持两种口径：
  - full: 全历史一次性算（产出与 merged_daily_alpha.csv 等价）
  - rolling: 固定窗口滚动重算（用于持续监控看板）

两个口径的统计函数是同一套代码路径，确保一次性验证和持续监控的度量方式完全一致。

核心 API:
  - compute_dim_daily_alpha(): 因子面板 → 维度日收益 DataFrame
  - compute_significance(): 维度日收益 → t-test + FDR（复用 dim_significance）
  - rolling_dim_scores(): 滚动窗口重算 → 百分位 + 趋势
  - dim_daily_view(): 当前维度状态快照（用于看板推送）

与 dim_significance.py 的关系：
  dim_significance.py 的 run_all() 内部读 merged_daily_alpha.csv 做统计验证。
  dim_metrics.py 从原始因子面板重新算维度日收益，产出格式与 merged_daily_alpha.csv
  完全一致，可以直接复用量化统计函数。

与旧 dim_scorer.py 的关系：
  替代了 dim_scorer.py 的"横截面 z-score → 全市场均值"错误口径。
  改为因子收益口径（多空分位价差），度量的是"这个风格今天是否被市场奖励"。
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── 配置常量 ──
_MIN_SYMBOLS = 30  # 至少需要多少只股票才做截面分位
_TOP_FRAC = 0.1  # 多空分位：前 10% vs 后 10%
_BOTTOM_FRAC = 0.1
_CLIP_STD = 3  # z-score 截断


def _compute_factor_return(
    panel: pd.DataFrame,
    top_frac: float = _TOP_FRAC,
    bottom_frac: float = _BOTTOM_FRAC,
) -> pd.Series:
    """
    从单因子面板计算因子日收益（z-score 多空分位价差）。

    方法:
      1. 每日截面计算 z-score（按日去均值除标准差），clip 到 ±3σ
      2. 按 clipped z-score 排序，取前 top_frac% 做多、后 bottom_frac% 做空
      3. 多空价差 = mean(top) - mean(bottom)
      4. 结果单位为 σ（标准差），跨因子可比

    Returns:
        Series(index=date, values=z-score spread in σ units)
    """
    if panel.empty or len(panel.columns) < _MIN_SYMBOLS:
        return pd.Series(dtype=float)

    returns = pd.Series(index=panel.index, dtype=float)

    for date_idx in panel.index:
        row = panel.loc[date_idx].dropna()
        vals = row.values.astype(float)
        n = len(vals)
        if n < _MIN_SYMBOLS:
            continue

        mean = float(np.nanmean(vals))
        std = float(np.nanstd(vals))
        if std == 0 or np.isnan(std):
            continue

        z = (vals - mean) / std
        z = np.clip(z, -_CLIP_STD, _CLIP_STD)

        n_top = max(1, int(n * top_frac))
        n_bot = max(1, int(n * bottom_frac))

        sorted_idx = np.argsort(z)
        sorted_z = z[sorted_idx]

        returns[date_idx] = float(np.mean(sorted_z[-n_top:])) - float(
            np.mean(sorted_z[:n_bot])
        )

    return returns.dropna().dropna()


def _compute_factor_return_inverted(
    panel: pd.DataFrame,
    top_frac: float = _TOP_FRAC,
    bottom_frac: float = _BOTTOM_FRAC,
) -> pd.Series:
    """
    反向因子的日收益计算（值越高越差，如波动率、风险指标）。

    方法：先 z-score，取负值（反向），clip 到 ±3σ，再按正常分位计算多空差。
    与 _compute_factor_return 唯一区别是 z = -(vals - mean) / std。
    结果单位为 σ（标准差）。
    """
    if panel.empty or len(panel.columns) < _MIN_SYMBOLS:
        return pd.Series(dtype=float)

    returns = pd.Series(index=panel.index, dtype=float)

    for date_idx in panel.index:
        row = panel.loc[date_idx].dropna()
        vals = row.values.astype(float)
        n = len(vals)
        if n < _MIN_SYMBOLS:
            continue

        mean = float(np.nanmean(vals))
        std = float(np.nanstd(vals))
        if std == 0 or np.isnan(std):
            continue

        # 取负 = 反向因子：高波动率 → 低 z-score → 多空价差为负
        z = -(vals - mean) / std
        z = np.clip(z, -_CLIP_STD, _CLIP_STD)

        n_top = max(1, int(n * top_frac))
        n_bot = max(1, int(n * bottom_frac))

        sorted_idx = np.argsort(z)
        sorted_z = z[sorted_idx]

        returns[date_idx] = float(np.mean(sorted_z[-n_top:])) - float(
            np.mean(sorted_z[:n_bot])
        )

    return returns.dropna().dropna()


def compute_factor_long_short_return(
    panel: pd.DataFrame,
    ret_panel: pd.DataFrame | None = None,
    top_frac: float = _TOP_FRAC,
    bottom_frac: float = _BOTTOM_FRAC,
    invert: bool = False,
) -> pd.Series:
    """
    从单因子面板计算真正的多空组合收益率。

    方法（与 _compute_factor_return 的区别）：
      1. 每日按因子值排名 → 取前 top_frac% 做多、后 bottom_frac% 做空
      2. 计算多空组合的下一日收益率均值差
         return_t = avg_return(top_portfolio at t) - avg_return(bottom_portfolio at t)
      3. 结果单位为实际收益率（如 0.01 = 1%），非 σ
      4. 如果 invert=True，交换多空：return = avg(bottom) - avg(top)
         适用于值越高越差的因子（如波动率），此时做多的实际是低值组。

    Args:
        panel: 因子面板 DataFrame(date × symbol)
        ret_panel: 日收益率 DataFrame(date × symbol)，与 panel 同日期索引
        invert: 是否反向（True 时交换多空组合）

    注意：
      - ret_panel 必须是同一天收率的 Panel（与 panel 同 DateIndex）
      - 如果 ret_panel 为 None，使用 _compute_factor_return（z-score）作为回退

    Returns:
        Series(index=date_of_factor, values=long-short return)
    """
    if panel.empty or len(panel.columns) < _MIN_SYMBOLS:
        return pd.Series(dtype=float)

    returns = pd.Series(index=panel.index, dtype=float)

    for date_idx in panel.index:
        row = panel.loc[date_idx].dropna()
        vals = row.values.astype(float)
        n = len(vals)
        if n < _MIN_SYMBOLS:
            continue

        sorted_idx = np.argsort(vals)
        n_top = max(1, int(n * top_frac))
        n_bot = max(1, int(n * bottom_frac))

        top_symbols = row.index[sorted_idx[-n_top:]]
        bot_symbols = row.index[sorted_idx[:n_bot]]

        # 如果 ret_panel 可用，计算真实多空收益率
        # 使用下一交易日的收益率（避免 shift(-1) 在非连续索引上的位置错误）
        if ret_panel is not None and len(ret_panel) > 0:
            # Find next trading day: smallest date in ret_panel > date_idx
            future_dates = ret_panel.index[ret_panel.index > date_idx]
            if len(future_dates) > 0:
                next_date = future_dates[0]
                ret_row = ret_panel.loc[next_date].dropna()
                top_rets = ret_row.reindex(top_symbols).dropna().values.astype(float)
                bot_rets = ret_row.reindex(bot_symbols).dropna().values.astype(float)
                if len(top_rets) >= 3 and len(bot_rets) >= 3:
                    if invert:
                        returns[date_idx] = float(np.nanmean(bot_rets)) - float(
                            np.nanmean(top_rets)
                        )
                    else:
                        returns[date_idx] = float(np.nanmean(top_rets)) - float(
                            np.nanmean(bot_rets)
                        )
                    continue

        # Fallback: use z-score spread
        mean = float(np.nanmean(vals))
        std = float(np.nanstd(vals))
        if std == 0 or np.isnan(std):
            continue
        # Winsorize for fallback path
        z_vals = np.clip((vals - mean) / std, -_CLIP_STD, _CLIP_STD)

        top_z = z_vals[sorted_idx[-n_top:]]
        bot_z = z_vals[sorted_idx[:n_bot]]

        if invert:
            returns[date_idx] = float(np.mean(bot_z)) - float(np.mean(top_z))
        else:
            returns[date_idx] = float(np.mean(top_z)) - float(np.mean(bot_z))

    return returns


def compute_dim_daily_alpha(
    dim_factors: dict[str, dict[str, pd.DataFrame]],
    dim_config: dict[str, dict] | None = None,
    ret_panel: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    从维度因子面板计算维度日收益。

    对每个维度的每个因子算 z-score 多空分位价差 → 等权聚合到维度。
    结果单位为 %/天（当使用 ret_panel 时，为实际多空组合收益率），跨维度可比。

    Args:
        dim_factors: {维度名: {因子名: DataFrame(date × symbol)}}
                    来自 factor_loader.load_dimensions()
        dim_config: 维度配置（含 invert 列表）
        ret_panel: pd.DataFrame | None — DataFrame(date × symbol)
                    当日收益率（change_pct, 如 0.01 = 1%）
                    可供所有因子使用 compute_factor_long_short_return 计算真实多空收益
                    不传则使用 z-score spread

    Returns:
        DataFrame(index=date, columns=dim_names)  ret_panel 有值时为 %/天，否则为 σ
    """
    from .factor_loader import DIMENSION_FACTOR_MAP

    if dim_config is None:
        dim_config = DIMENSION_FACTOR_MAP

    t0 = time.time()
    dim_returns: dict[str, pd.Series] = {}

    for dim, panels in dim_factors.items():
        if not panels:
            logger.warning("Dimension '%s' has no factor panels, skipping", dim)
            continue

        cfg = dim_config.get(dim, {})
        invert_set = set(cfg.get("invert", []))

        factor_returns: list[pd.Series] = []
        for fname, panel in panels.items():
            if panel.isna().all().all():
                continue

            # If ret_panel available, use long-short portfolio return
            if ret_panel is not None:
                fr = compute_factor_long_short_return(
                    panel,
                    ret_panel,
                    invert=(fname in invert_set),
                )
                if not fr.empty:
                    factor_returns.append(fr)
                continue

            if fname in invert_set and ret_panel is None:
                fr = _compute_factor_return_inverted(panel)
            else:
                fr = _compute_factor_return(panel)

            if not fr.empty:
                factor_returns.append(fr)

        if not factor_returns:
            logger.warning("Dimension '%s': no valid factor returns", dim)
            continue

        # 等权聚合到维度
        combined = pd.concat(factor_returns, axis=1).mean(axis=1)
        dim_returns[dim] = combined

    result = pd.DataFrame(dim_returns)
    result.index.name = "date"
    result.index = pd.to_datetime(result.index)
    result = result.sort_index()

    logger.info(
        "Computed dim daily alpha for %d dims in %.1fs",
        len(result.columns),
        time.time() - t0,
    )
    return result


def compute_significance(
    dim_alpha: pd.DataFrame,
) -> pd.DataFrame:
    """
    对维度日收益做全期 t-test + FDR + 滚动窗口显著性。

    复用 dim_significance 中的统计函数，确保一次性验证口径一致。

    Args:
        dim_alpha: DataFrame(index=date, columns=dim)

    Returns:
        DataFrame with columns: dim, n, mean, t, p, fdr_q, fdr_sig, ...
    """
    from analysis_v2.evaluation.statistics.significance.fdr import FDRController

    from .dim_significance import rolling_significance, t_test_1samp

    rows = []
    for d in dim_alpha.columns:
        s = dim_alpha[d].dropna()
        if len(s) < 10:
            continue
        t_res = t_test_1samp(s)
        r_res = rolling_significance(s)
        if not t_res:
            continue
        rows.append({"dim": d, **t_res, **r_res})

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).dropna(subset=["p"])
    controller = FDRController()
    fdr_result = controller.correct_multiple_testing(
        df["p"].tolist(), method="benjamini_hochberg"
    )
    df["fdr_q"] = fdr_result.corrected_pvalues
    df["fdr_sig"] = fdr_result.rejected
    df["nom_sig"] = df["p"] < 0.05
    return df


def rolling_dim_scores(
    dim_alpha: pd.DataFrame,
    windows: list[int] | None = None,
) -> dict[str, pd.DataFrame]:
    """
    滚动窗口维度统计量。

    对每个维度按固定窗口重算均值、百分位、趋势。
    窗口大小默认 20d/60d/120d，与一次性验证的统计口径一致。

    Returns:
        {
            "mean_20d": DataFrame,   # 20d 滚动均值
            "percentile_60d": DataFrame,  # 60d 滚动百分位
            "trend_5d": DataFrame,   # 近 5d vs 前 5d 变化
            "trend_20d": DataFrame,  # 近 20d vs 前 20d 变化
        }
    """
    if windows is None:
        windows = [20, 60, 120]
    if dim_alpha.empty:
        return {}

    result: dict[str, pd.DataFrame] = {}

    # 滚动均值
    for w in windows:
        if len(dim_alpha) >= w:
            result[f"mean_{w}d"] = dim_alpha.rolling(w).mean()

    # 滚动百分位（60d 窗口）
    if len(dim_alpha) >= 60:
        result["percentile_60d"] = dim_alpha.rolling(60).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1] if len(x) >= 30 else 0.5
        )

    # 趋势：近期 vs 前期
    if len(dim_alpha) >= 10:
        result["trend_5d"] = (
            dim_alpha.tail(5).mean() - dim_alpha.tail(10).head(5).mean()
        )
    if len(dim_alpha) >= 40:
        result["trend_20d"] = (
            dim_alpha.tail(20).mean() - dim_alpha.tail(40).head(20).mean()
        )

    return result


def dim_daily_view(
    dim_alpha: pd.DataFrame,
    n_lookback: int = 60,
) -> dict[str, Any]:
    """
    当前维度状态快照（用于每日看板推送）。

    Returns:
        dict with keys:
          - date: 最近日期
          - dims: {dim_name: {value, percentile, trend, regime}}
          - market_regime: 综合市场状态
    """
    if dim_alpha.empty or len(dim_alpha) < 10:
        return {"date": None, "dims": {}, "market_regime": "unknown"}

    latest_date = dim_alpha.index[-1]
    latest = dim_alpha.loc[latest_date]

    # 百分位
    lookback = min(n_lookback, len(dim_alpha))
    hist = dim_alpha.tail(lookback)
    percentiles = hist.rank(pct=True, axis=0).iloc[-1]

    # 趋势
    trend_5 = (
        (dim_alpha.tail(5).mean() - dim_alpha.tail(10).head(5).mean())
        if len(dim_alpha) >= 10
        else pd.Series(0.0, index=dim_alpha.columns)
    )

    dims_view: dict[str, dict] = {}
    for d in dim_alpha.columns:
        val = float(latest.get(d, 0))
        pct = float(percentiles.get(d, 0.5))
        tr5 = float(trend_5.get(d, 0))
        dims_view[d] = {
            "value_sigma": round(val, 3),
            "percentile_60d": round(pct, 3),
            "trend_5d": round(tr5, 3),
            "regime": _regime_label(val, pct, tr5),
        }

    # 综合市场状态
    smb_val = dims_view.get("SMB", {}).get("value_sigma", 0)
    defense_val = dims_view.get("Defense", {}).get("value_sigma", 0)
    theme_val = dims_view.get("Theme", {}).get("value_sigma", 0)
    alpha_val = dims_view.get("Alpha", {}).get("value_sigma", 0)

    if smb_val > 2.0 and defense_val > 0.5:
        market_regime = "cluster_upside"
    elif theme_val > 2.5 and smb_val < -1.0:
        market_regime = "rotation_speculative"
    elif defense_val > 2.0 and alpha_val < -1.5:
        market_regime = "risk_off_defensive"
    elif smb_val < -1.5 and defense_val < -1.0:
        market_regime = "broad_decline"
    else:
        market_regime = "calm"

    return {
        "date": str(latest_date.date()),
        "dims": dims_view,
        "market_regime": market_regime,
    }


def _regime_label(val_sigma: float, pct: float, trend: float) -> str:
    """单维度状态标签。"""
    if val_sigma > 3 and pct > 0.8:
        return "强势"
    if val_sigma > 1.5 and trend > 0.1:
        return "偏强+"
    if val_sigma < -3 and pct < 0.2:
        return "弱势"
    if val_sigma < -1.5 and trend < -0.1:
        return "偏弱-"
    return "中性"


if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(message)s",
        stream=sys.stdout,
    )
    print("dim_metrics.py module OK")
