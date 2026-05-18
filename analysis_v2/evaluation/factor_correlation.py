from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

logger = logging.getLogger(__name__)


@dataclass
class FactorCorrelationResult:
    correlation_matrix: pd.DataFrame
    eigenvalues: np.ndarray
    condition_number: float
    effective_number_of_bets: float
    near_collinear_pairs: list[tuple[str, str, float]]
    partial_ic_results: dict[str, pd.Series] | None = None


def compute_factor_correlation(
    factor_panels: dict[str, pd.DataFrame],
    method: str = "spearman",
    collinearity_threshold: float = 0.7,
) -> FactorCorrelationResult:
    """
    因子间相关性 + 近似共线性检测。

    Args:
        factor_panels: {factor_name: date x symbol DataFrame}
        method: "spearman" | "pearson"
        collinearity_threshold: |corr| > 此值标记为近共线

    Returns:
        FactorCorrelationResult
    """
    factor_names = list(factor_panels.keys())
    if len(factor_names) < 2:
        n = len(factor_names)
        empty_corr = pd.DataFrame(index=factor_names, columns=factor_names, dtype=float)
        return FactorCorrelationResult(
            correlation_matrix=empty_corr,
            eigenvalues=np.array([]),
            condition_number=1.0,
            effective_number_of_bets=float(n),
            near_collinear_pairs=[],
        )

    # 对齐所有因子面板到共同的日期和股票
    common_dates = None
    common_symbols = None
    for name in factor_names:
        fp = factor_panels[name]
        if common_dates is None:
            common_dates = set(fp.index)
            common_symbols = set(fp.columns)
        else:
            common_dates &= set(fp.index)
            common_symbols &= set(fp.columns)

    if not common_dates or not common_symbols:
        empty_corr = pd.DataFrame(
            index=factor_names, columns=factor_names, dtype=float
        ).fillna(0)
        return FactorCorrelationResult(
            correlation_matrix=empty_corr,
            eigenvalues=np.array([]),
            condition_number=float("inf"),
            effective_number_of_bets=0.0,
            near_collinear_pairs=[],
        )

    common_dates = sorted(common_dates)
    common_symbols = sorted(common_symbols)

    # 计算每日截面相关，然后取均值
    daily_corrs = []
    for date in common_dates:
        values = {}
        for name in factor_names:
            panel = factor_panels[name]
            if date in panel.index:
                row = panel.loc[date].reindex(common_symbols)
                values[name] = row
        df = pd.DataFrame(values)
        if len(df) < 10:
            continue
        if method == "spearman":
            corr = df.corr(method="spearman")
        else:
            corr = df.corr(method="pearson")
        daily_corrs.append(corr)

    if not daily_corrs:
        empty_corr = pd.DataFrame(
            index=factor_names, columns=factor_names, dtype=float
        ).fillna(0)
        return FactorCorrelationResult(
            correlation_matrix=empty_corr,
            eigenvalues=np.array([]),
            condition_number=float("inf"),
            effective_number_of_bets=0.0,
            near_collinear_pairs=[],
        )

    # 平均相关矩阵
    avg_corr = sum(daily_corrs) / len(daily_corrs)
    np.fill_diagonal(avg_corr.values, 1.0)

    # 处理 NaN：常数因子会导致 NaN → 视为 0 相关
    has_nan = avg_corr.isna().any().any()
    if has_nan:
        avg_corr = avg_corr.fillna(0)
        np.fill_diagonal(avg_corr.values, 1.0)

    # 特征值分析
    try:
        eigenvalues = np.linalg.eigvalsh(avg_corr.values)
    except np.linalg.LinAlgError:
        eigenvalues = np.array([])

    condition_number = (
        eigenvalues[-1] / max(eigenvalues[0], 1e-10)
        if len(eigenvalues) > 0 and np.isfinite(eigenvalues).all()
        else float("nan")
    )

    # 有效自由度 (Effective Number of Bets via eigenvalue entropy)
    if eigenvalues.sum() > 0 and np.all(np.isfinite(eigenvalues)):
        weights = eigenvalues / eigenvalues.sum()
        entropy = -np.sum(weights * np.log(weights + 1e-10))
        enb = np.exp(entropy)
    else:
        enb = 1.0

    # 找出近共线因子对
    near_collinear = []
    for i in range(len(factor_names)):
        for j in range(i + 1, len(factor_names)):
            corr_val = avg_corr.iloc[i, j]
            if abs(corr_val) > collinearity_threshold:
                near_collinear.append(
                    (factor_names[i], factor_names[j], float(corr_val))
                )

    return FactorCorrelationResult(
        correlation_matrix=avg_corr,
        eigenvalues=eigenvalues,
        condition_number=float(condition_number),
        effective_number_of_bets=float(enb),
        near_collinear_pairs=near_collinear,
    )


def partial_ic(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    control_panels: dict[str, pd.DataFrame],
    method: str = "rank",
    min_stocks: int = 10,
) -> pd.Series:
    """
    偏 IC: 控制其他因子后的条件 IC。
    实现 ICType.PARTIAL 的实际计算。

    对每个日期:
    1. 将 factor 对 control_factors 做 OLS 回归，取残差
    2. 将 returns 对 control_factors 做 OLS 回归，取残差
    3. 计算两个残差的相关性 → partial IC

    Args:
        factor_panel: 目标因子面板 (date x symbol)
        returns_panel: 收益面板 (date x symbol)
        control_panels: 控制因子 {name: date x symbol}
        method: "rank" | "pearson"
        min_stocks: 最小股票数

    Returns:
        pd.Series: 每日偏 IC 序列
    """
    # 对齐日期
    common_dates = factor_panel.index.intersection(returns_panel.index)
    for cp in control_panels.values():
        common_dates = common_dates.intersection(cp.index)

    # 对齐股票
    common_symbols = set(factor_panel.columns)
    common_symbols &= set(returns_panel.columns)
    for cp in control_panels.values():
        common_symbols &= set(cp.columns)
    common_symbols = sorted(common_symbols)

    if not common_symbols or not common_dates:
        return pd.Series(dtype=float)

    partial_ic_values = {}
    for date in common_dates:
        y = factor_panel.loc[date].reindex(common_symbols).dropna()
        ret = returns_panel.loc[date].reindex(common_symbols).dropna()

        # Build controls DataFrame for this date
        controls = {}
        for name, cp in control_panels.items():
            if date in cp.index:
                controls[name] = cp.loc[date].reindex(common_symbols)
        controls_df = pd.DataFrame(controls).dropna()

        # Common index
        common_idx = y.index.intersection(ret.index).intersection(controls_df.index)
        if len(common_idx) < min_stocks:
            continue

        y_aligned = y.loc[common_idx]
        ret_aligned = ret.loc[common_idx]
        x = sm.add_constant(controls_df.loc[common_idx])

        if x.shape[1] < 2:
            continue

        try:
            # Residual of factor against controls
            factor_model = sm.OLS(y_aligned, x).fit()
            factor_resid = y_aligned - factor_model.fittedvalues

            # Residual of returns against controls
            ret_model = sm.OLS(ret_aligned, x).fit()
            ret_resid = ret_aligned - ret_model.fittedvalues

            if len(factor_resid) >= min_stocks and len(ret_resid) >= min_stocks:
                if method == "rank":
                    ic_val = factor_resid.corr(ret_resid, method="spearman")
                else:
                    ic_val = factor_resid.corr(ret_resid, method="pearson")
                partial_ic_values[date] = ic_val
        except (ValueError, np.linalg.LinAlgError) as e:
            logger.debug("Partial IC failed for %s: %s", date, e)
            continue

    return pd.Series(partial_ic_values, name="partial_ic")


def compute_factor_orthogonality(
    factor_panels: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    使用 Gram-Schmidt 逐步正交化因子。
    返回正交化后的因子面板字典。
    按 IC 排序，依次正交化。
    """

    factor_names = list(factor_panels.keys())
    if len(factor_names) <= 1:
        return pd.DataFrame(index=factor_names, columns=factor_names, dtype=float)

    # 对齐所有因子
    common_dates = None
    common_symbols = None
    for name in factor_names:
        fp = factor_panels[name]
        if common_dates is None:
            common_dates = set(fp.index)
            common_symbols = set(fp.columns)
        else:
            common_dates &= set(fp.index)
            common_symbols &= set(fp.columns)

    if not common_dates or not common_symbols:
        return pd.DataFrame(
            index=factor_names, columns=factor_names, dtype=float
        ).fillna(0)

    common_dates = sorted(common_dates)
    common_symbols = sorted(common_symbols)

    # 对齐
    aligned = {}
    for name in factor_names:
        aligned[name] = factor_panels[name].loc[common_dates, common_symbols]

    # Gram-Schmidt 正交化
    orthogonalized = {}
    for i, name in enumerate(factor_names):
        residual = aligned[name].copy()
        for j in range(i):
            # 对每个日期做 OLS: name = beta * orthogonalized[j] + residual
            for date_idx in residual.index:
                y = aligned[name].loc[date_idx]
                x = orthogonalized[factor_names[j]].loc[date_idx]
                valid = y.notna() & x.notna()
                if valid.sum() < 10:
                    continue
                try:
                    x_with_const = sm.add_constant(x[valid])
                    model = sm.OLS(y[valid], x_with_const).fit()
                    residual.loc[date_idx, valid] = model.resid
                except (ValueError, np.linalg.LinAlgError):
                    logger.debug("Orthogonalization failed for %s %s", name, date_idx)
        orthogonalized[name] = residual

    # 计算正交化前后的相关变化
    orig_corr = pd.DataFrame(index=factor_names, columns=factor_names, dtype=float)
    orth_corr = pd.DataFrame(index=factor_names, columns=factor_names, dtype=float)

    for i in range(len(factor_names)):
        for j in range(len(factor_names)):
            stacked_i = aligned[factor_names[i]].stack()
            stacked_j = aligned[factor_names[j]].stack()
            common = stacked_i.index.intersection(stacked_j.index)
            if len(common) > 10:
                orig_corr.iloc[i, j] = stacked_i.loc[common].corr(stacked_j.loc[common])

            orth_i = orthogonalized[factor_names[i]].stack()
            orth_j = orthogonalized[factor_names[j]].stack()
            common_orth = orth_i.index.intersection(orth_j.index)
            if len(common_orth) > 10:
                orth_corr.iloc[i, j] = orth_i.loc[common_orth].corr(
                    orth_j.loc[common_orth]
                )

    return orig_corr, orth_corr


def effective_number_of_bets(
    correlation_matrix: pd.DataFrame,
) -> float:
    """
    从相关矩阵计算有效自由度数 (Effective Number of Bets)。
    基于特征值熵: ENB = exp(-sum(p_i * log(p_i)))，p_i = lambda_i / sum(lambda)
    """
    eigenvalues = np.linalg.eigvalsh(correlation_matrix.values)
    if eigenvalues.sum() <= 0:
        return 1.0
    weights = eigenvalues / eigenvalues.sum()
    entropy = -np.sum(weights * np.log(weights + 1e-10))
    return float(np.exp(entropy))


def run_correlation_report(
    factor_panels: dict[str, pd.DataFrame],
    collinearity_threshold: float = 0.7,
    max_pairs: int = 10,
) -> FactorCorrelationResult:
    """Compute factor correlation and print a summary report.

    Convenience wrapper around :func:`compute_factor_correlation` that
    prints a human-readable summary suitable for CLI output.

    Args:
        factor_panels: {factor_name: date x symbol DataFrame}
        collinearity_threshold: |corr| above this value flags near-collinear pairs
        max_pairs: Maximum number of near-collinear pairs to display

    Returns:
        FactorCorrelationResult (same as compute_factor_correlation)
    """
    result = compute_factor_correlation(
        factor_panels, collinearity_threshold=collinearity_threshold
    )

    n = len(result.correlation_matrix)
    if n < 2:
        print(f"  Insufficient factors for correlation analysis ({n}).")
        return result

    con = result.condition_number
    c_label = "  HIGH collinearity" if con > 30 else ""
    print(
        f"  Factors: {n},  Effective N (ENB): {result.effective_number_of_bets:.1f}"
    )
    print(f"  Condition number: {con:.1f}{c_label}")

    if result.near_collinear_pairs:
        sorted_pairs = sorted(
            result.near_collinear_pairs, key=lambda x: -abs(x[2])
        )
        display = sorted_pairs[:max_pairs]
        print(f"\n  Near-collinear pairs (|r| > {collinearity_threshold}):")
        for a, b, corr in display:
            flag = " !" if abs(corr) > 0.85 else ""
            print(f"    {a:<30s} x {b:<30s}  r={corr:+.3f}{flag}")
        if len(sorted_pairs) > max_pairs:
            print(f"    ... and {len(sorted_pairs) - max_pairs} more pairs")
    else:
        print(
            f"\n  No near-collinear pairs (|r| <= {collinearity_threshold})."
        )

    corr_abs = result.correlation_matrix.abs().copy()
    np.fill_diagonal(corr_abs.values, 0)
    avg_corr = corr_abs.mean(axis=1).sort_values(ascending=False)

    print("\n  Most redundant factors (highest avg |r|):")
    for fname in avg_corr.head(5).index:
        print(f"    {fname:<35s} {avg_corr[fname]:.3f}")

    print("\n  Most unique factors (lowest avg |r|):")
    for fname in avg_corr.tail(5).index:
        print(f"    {fname:<35s} {avg_corr[fname]:.3f}")

    return result
