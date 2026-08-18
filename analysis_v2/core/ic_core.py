"""IC计算核心模块 — 统一的截面IC计算及统计函数"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from numpy.random import default_rng
from scipy import stats
from scipy.optimize import curve_fit


def align_datetime_index(
    idx_a: pd.Index,
    idx_b: pd.Index,
) -> tuple[pd.Index, pd.Index]:
    """对齐两个 DatetimeIndex 的时区，返回对齐后的 (idx_a, idx_b)。"""
    if not isinstance(idx_a, pd.DatetimeIndex) or not isinstance(
        idx_b, pd.DatetimeIndex
    ):
        return idx_a, idx_b
    if idx_a.tz is not None and idx_b.tz is None:
        idx_b = idx_b.tz_localize(idx_a.tz)
    elif idx_a.tz is None and idx_b.tz is not None:
        idx_a = idx_a.tz_localize(idx_b.tz)
    elif idx_a.tz is not None and idx_b.tz is not None and idx_a.tz != idx_b.tz:
        idx_a = idx_a.tz_convert(idx_b.tz)
    return idx_a, idx_b


def cross_sectional_ic(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    method: str = "rank",
    min_stocks: int = 5,
) -> pd.Series:
    """计算截面IC序列，返回每个日期的IC值（缺失日期为NaN）"""
    factor_panel.index, returns_panel.index = align_datetime_index(
        factor_panel.index, returns_panel.index
    )

    common_dates = factor_panel.index.intersection(returns_panel.index)
    common_symbols = factor_panel.columns.intersection(returns_panel.columns)
    common_symbols = common_symbols.unique()

    if len(common_dates) == 0 or len(common_symbols) == 0:
        return pd.Series(dtype=float)

    factor_aligned = factor_panel.loc[common_dates, common_symbols]
    returns_aligned = returns_panel.loc[common_dates, common_symbols]

    corr_func = stats.spearmanr if method == "rank" else stats.pearsonr
    ic_values = []
    for date in common_dates:
        fv = factor_aligned.loc[date].dropna()
        rv = returns_aligned.loc[date].reindex(fv.index).dropna()
        common_idx = fv.index.intersection(rv.index)
        fv = fv[common_idx]
        rv = rv[common_idx]
        if len(fv) >= min_stocks:
            if np.std(fv.to_numpy()) < 1e-15 or np.std(rv.to_numpy()) < 1e-15:
                ic_values.append(np.nan)
                continue
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore", message="An input array is constant"
                    )
                    corr = corr_func(fv, rv)[0]
            except Exception:
                corr = np.nan
            if np.isnan(corr):
                corr = np.nan
            ic_values.append(corr)
        else:
            ic_values.append(np.nan)
    return pd.Series(ic_values, index=common_dates)


def ic_mean(ic_series: pd.Series) -> float:
    valid = ic_series.dropna()
    return float(valid.mean()) if len(valid) > 0 else 0.0


def compute_mean_ic(factor_panel: pd.DataFrame, returns_panel: pd.DataFrame) -> float:
    """直接从面板计算平均IC，等价于 cross_sectional_ic().dropna().mean() 的简写。"""
    ic_series = cross_sectional_ic(factor_panel, returns_panel)
    valid = ic_series.dropna()
    return float(valid.mean()) if len(valid) > 0 else 0.0


def ic_std(ic_series: pd.Series) -> float:
    valid = ic_series.dropna()
    return float(valid.std()) if len(valid) > 0 else 0.0


def ic_ir(ic_series: pd.Series) -> float:
    """IC Information Ratio = mean / std"""
    valid = ic_series.dropna()
    if len(valid) == 0:
        return 0.0
    m = valid.mean()
    s = valid.std()
    if s < 1e-15:
        return 0.0 if m == 0 else np.inf * (1 if m > 0 else -1)
    return m / s


def ic_positive_ratio(ic_series: pd.Series) -> float:
    valid = ic_series.dropna()
    return float((valid > 0).mean()) if len(valid) > 0 else 0.0


def ic_significance(
    ic_series: pd.Series,
    return_t_stat: bool = False,
) -> float | tuple[float, float]:
    """IC显著性检验（t-test: H0: mean=0）

    Args:
        ic_series: IC 序列
        return_t_stat: 是否同时返回 t 统计量。默认 False 只返回 p-value。

    Returns:
        return_t_stat=False: p-value
        return_t_stat=True: (t_stat, p_value) 元组
    """
    valid = ic_series.dropna()
    if len(valid) <= 1:
        if return_t_stat:
            return 0.0, 1.0
        return 1.0
    t_stat, p_val = stats.ttest_1samp(valid, 0)
    if return_t_stat:
        return float(t_stat), float(p_val)
    return float(p_val)


def ic_decay(ic_series: pd.Series, max_lag: int = 5) -> float:
    """IC自相关衰减 — 前max_lag阶自相关的均值"""
    valid = ic_series.dropna()
    if len(valid) <= 10:
        return 0.0
    lags = []
    for lag in range(1, min(max_lag, len(valid) // 2)):
        c = valid.corr(valid.shift(lag))
        lags.append(0.0 if np.isnan(c) else c)
    return float(np.mean(lags)) if lags else 0.0


def ic_half_life(ic_series: pd.Series) -> float:
    """IC 半衰期 (天): IC 自相关降到 0.5 的滞后阶数。

    替代旧版"用 np.arange 拟合指数衰减"的实现 — 后者在带噪声常数序列上
    r² 永远 < 0.1,几乎总返回 0。新版基于 lag 0/1/2/3/5/10/20 天的
    Spearman 自相关,线性插值到 0.5 阈值。

    Returns:
        半衰期(天),0 表示数据不足、IC 序列无意义、或自相关过弱/过强
        不可在已知 lag 范围内可靠估计。最长可估计半衰期为 20 天(最大 lag)。
    """
    ic_clean = ic_series.dropna()
    if len(ic_clean) < 20:
        return 0.0
    ic_vals = ic_clean.values
    if np.std(ic_vals) < 1e-8:
        return 0.0

    lags = [1, 2, 3, 5, 10, 20]
    acf: list[tuple[int, float]] = []
    for lag in lags:
        if lag >= len(ic_vals):
            break
        c = float(np.corrcoef(ic_vals[:-lag], ic_vals[lag:])[0, 1])
        if not np.isnan(c):
            acf.append((lag, c))

    if len(acf) < 2:
        return 0.0
    if acf[0][1] <= 0.0:
        return 0.0

    # lag=1 处 ACF 已 ≤ 0.5 → 自相关衰减极快,半衰期 < 1 天,不可估
    if acf[0][1] <= 0.5:
        return 0.0

    for (lag1, acf1), (lag2, acf2) in zip(acf[:-1], acf[1:], strict=False):
        if acf1 >= 0.5 >= acf2:
            if acf1 == acf2:
                return float(lag1)
            frac = (acf1 - 0.5) / (acf1 - acf2)
            half_life = lag1 + frac * (lag2 - lag1)
            return float(half_life)

    # 所有 lag 处 ACF 都 > 0.5 → 半衰期超过已知 lag 上界 (20 天)
    # 降级到 legacy 指数衰减拟合,以处理纯指数衰减或高信噪比序列
    # (ACF 法在纯指数衰减上永远返回 1.0,因为函数完全单调)
    legacy = ic_half_life_legacy(ic_series)
    if legacy > 0:
        return legacy
    return 0.0


def ic_half_life_legacy(ic_series: pd.Series) -> float:
    """旧版 ic_half_life — 指数衰减拟合版,保留以备回滚。"""
    ic_clean = ic_series.dropna()
    if len(ic_clean) < 20:
        return 0.0
    ic_abs = ic_clean.abs()
    if ic_abs.mean() < 0.001:
        return 0.0
    t = np.arange(len(ic_abs))

    def f(t, ic0, tau):
        return ic0 * np.exp(-t / tau)

    try:
        p, _ = curve_fit(f, t, ic_abs.values, p0=(ic_abs.iloc[0], 20), maxfev=1000)
        tau = p[1]
        if tau <= 0 or tau >= 1000:
            return 0.0
        fitted = f(t, *p)
        ss_res = np.sum((ic_abs.values - fitted) ** 2)
        ss_tot = np.sum((ic_abs.values - ic_abs.mean()) ** 2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        if r_squared < 0.05:
            return 0.0
        return float(tau)
    except Exception:
        return 0.0


def ic_confidence_interval(
    ic_series: pd.Series,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    random_state: int = 42,
) -> tuple[float, float]:
    rng = default_rng(random_state)
    n = len(ic_series)
    boot_means = np.array(
        [
            ic_series.sample(
                n=n, replace=True, random_state=rng.integers(0, 2**31)
            ).mean()
            for _ in range(n_bootstrap)
        ]
    )
    alpha = 1 - ci
    lower = np.percentile(boot_means, 100 * alpha / 2)
    upper = np.percentile(boot_means, 100 * (1 - alpha / 2))
    return float(lower), float(upper)


def ic_newey_west_tstat(
    ic_series: pd.Series,
    maxlags: int | None = None,
) -> tuple[float, float]:
    n = len(ic_series)
    if n < 2:
        return 0.0, 1.0
    if maxlags is None:
        maxlags = int(np.ceil(n**0.25))
    maxlags = min(maxlags, n - 1)
    mean_ic = ic_series.mean()
    residuals = ic_series - mean_ic
    var_hat = (residuals**2).mean()
    for lag in range(1, maxlags + 1):
        cov_lag = (residuals.iloc[lag:] * residuals.iloc[:-lag].to_numpy()).mean()
        if np.isnan(cov_lag):
            continue
        weight = 1 - lag / (maxlags + 1)
        var_hat += 2 * weight * cov_lag
    if var_hat <= 0:
        return 0.0, 1.0
    se = np.sqrt(var_hat / n)
    if se == 0:
        return 0.0, 1.0
    t_stat = mean_ic / se
    p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=n - 1))
    return float(t_stat), float(p_value)


def block_bootstrap_ic_test(
    ic_series: pd.Series,
    block_size: int = 4,
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> dict:
    """Moving-block bootstrap 对 IC 序列做显著性检验。

    与 ``ic_confidence_interval`` 的区别：后者逐日独立重采样（i.i.d.
    bootstrap），会破坏 IC 序列的自相关结构；本函数按 ``block_size``
    个连续观测为一块重采样（moving block bootstrap），保留自相关性，
    因此更适合对具有自相关的 IC 时间序列做非参数显著性检验。若已知
    自相关阶数，也可改用 ``ic_newey_west_tstat``（参数化 HAC 修正）。

    Parameters
    ----------
    ic_series : pd.Series
        IC 时间序列。
    block_size : int
        Bootstrap block 大小（默认 4）。
    n_bootstrap : int
        Bootstrap 重采样次数（默认 1000）。
    random_state : int
        随机种子。

    Returns
    -------
    dict
        - "mean_ic": 样本均值
        - "std_ic": 样本标准差
        - "t_stat": t 统计量
        - "p_value": p 值（单侧，H0: IC <= 0）
        - "bootstrap_p_value": block-bootstrap p 值
        - "is_significant": 是否显著（p < 0.1）
        - "n_periods": 有效样本数
    """
    clean = ic_series.dropna()
    n = len(clean)

    if n < 10:
        return {
            "mean_ic": float("nan"),
            "std_ic": float("nan"),
            "t_stat": float("nan"),
            "p_value": float("nan"),
            "bootstrap_p_value": float("nan"),
            "is_significant": False,
            "n_periods": n,
        }

    mean_ic = float(clean.mean())
    std_ic = float(clean.std())

    t_stat = mean_ic / (std_ic / np.sqrt(n) + 1e-8)
    p_value = float(1 - stats.t.cdf(t_stat, df=n - 1))

    rng = default_rng(random_state)
    values = clean.to_numpy()
    n_blocks = int(np.ceil(n / block_size))
    bootstrap_means = []
    for _ in range(n_bootstrap):
        start_indices = rng.integers(0, max(1, n - block_size + 1), size=n_blocks)
        bootstrap_sample = np.concatenate(
            [values[i : i + block_size] for i in start_indices]
        )[:n]
        bootstrap_means.append(float(np.mean(bootstrap_sample)))

    bootstrap_means_arr = np.array(bootstrap_means)
    bootstrap_p_value = float(np.mean(bootstrap_means_arr <= 0))

    return {
        "mean_ic": mean_ic,
        "std_ic": std_ic,
        "t_stat": t_stat,
        "p_value": p_value,
        "bootstrap_p_value": bootstrap_p_value,
        "is_significant": p_value < 0.1,
        "n_periods": n,
    }


def cross_sectional_ic_long(
    df: pd.DataFrame,
    factor_col: str,
    label_col: str,
    date_col: str = "trade_date",
    method: str = "rank",
    min_stocks: int = 10,
) -> pd.Series:
    """从长格式 DataFrame 计算截面 IC 序列。

    适用于 ml 模块的常见输入格式（date, instrument, factor, label）。
    内部 pivot 成 date x symbol 面板后调用 cross_sectional_ic。

    Args:
        df: 长格式 DataFrame，必须含 date_col / factor_col / label_col 列
        factor_col: 因子列名
        label_col: 标签列名
        date_col: 日期列名
        method: 'rank' (Spearman) 或 'pearson'
        min_stocks: 最少股票数

    Returns:
        pd.Series — 以 date 为索引的日 IC 序列
    """
    factor_panel = df.pivot_table(
        index=date_col, columns="instrument", values=factor_col
    )
    returns_panel = df.pivot_table(
        index=date_col, columns="instrument", values=label_col
    )
    return cross_sectional_ic(
        factor_panel, returns_panel, method=method, min_stocks=min_stocks
    )


def ic_summary(ic_series: pd.Series) -> dict:
    """一站式返回 IC 全套统计指标。

    Args:
        ic_series: IC 时间序列

    Returns:
        dict with ic_mean, ic_std, ic_ir, ic_positive_ratio,
             ic_significance, ic_decay, ic_half_life, n_dates
    """
    valid = ic_series.dropna()
    if len(valid) == 0:
        return {
            "ic_mean": 0.0,
            "ic_std": 0.0,
            "ic_ir": 0.0,
            "ic_positive_ratio": 0.0,
            "ic_significance": 1.0,
            "ic_decay": 0.0,
            "ic_half_life": 0.0,
            "n_dates": 0,
        }
    return {
        "ic_mean": ic_mean(ic_series),
        "ic_std": ic_std(ic_series),
        "ic_ir": ic_ir(ic_series),
        "ic_positive_ratio": ic_positive_ratio(ic_series),
        "ic_significance": ic_significance(ic_series),
        "ic_decay": ic_decay(ic_series),
        "ic_half_life": ic_half_life(ic_series),
        "n_dates": len(valid),
    }


def multi_period_ic(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    periods: list[int] | None = None,
    min_periods: int = 10,
    min_stocks: int = 10,
) -> dict[int, float]:
    """多周期IC — 计算不同持有期下的平均IC"""
    result: dict[int, float] = {}
    periods = periods or [1]
    for period in periods:
        shifted_returns = returns_panel.shift(-period)
        ic_series = cross_sectional_ic(
            factor_panel, shifted_returns, min_stocks=min_stocks
        )
        valid = ic_series.dropna()
        if len(valid) >= min_periods:
            result[period] = float(valid.mean())
    return result


cross_sectional_rank_ic = cross_sectional_ic
