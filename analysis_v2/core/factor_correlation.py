"""Pure factor correlation and orthogonality computations.

Single source of truth for factor correlation, effective number of bets,
partial IC, and Gram-Schmidt orthogonality.
"""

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
    """Factor correlation and near-collinearity detection.

    Args:
        factor_panels: {factor_name: date x symbol DataFrame}
        method: "spearman" | "pearson"
        collinearity_threshold: |corr| above this value flags near-collinear pairs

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

    avg_corr = sum(daily_corrs) / len(daily_corrs)
    np.fill_diagonal(avg_corr.to_numpy().copy(), 1.0)

    has_nan = avg_corr.isna().any().any()
    if has_nan:
        avg_corr = avg_corr.fillna(0)
        np.fill_diagonal(avg_corr.to_numpy().copy(), 1.0)

    try:
        eigenvalues = np.linalg.eigvalsh(avg_corr.values)
    except np.linalg.LinAlgError:
        eigenvalues = np.array([])

    condition_number = (
        eigenvalues[-1] / max(eigenvalues[0], 1e-10)
        if len(eigenvalues) > 0 and np.isfinite(eigenvalues).all()
        else float("nan")
    )

    if eigenvalues.sum() > 0 and np.all(np.isfinite(eigenvalues)):
        weights = eigenvalues / eigenvalues.sum()
        entropy = -np.sum(weights * np.log(weights + 1e-10))
        enb = np.exp(entropy)
    else:
        enb = 1.0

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
    """Partial IC: conditional IC after controlling for other factors.

    For each date:
    1. OLS regression of factor on control factors, take residual
    2. OLS regression of returns on control factors, take residual
    3. Correlation of the two residuals → partial IC

    Args:
        factor_panel: Target factor panel (date x symbol)
        returns_panel: Returns panel (date x symbol)
        control_panels: Control factors {name: date x symbol}
        method: "rank" | "pearson"
        min_stocks: Minimum stocks required

    Returns:
        pd.Series: Daily partial IC series
    """
    common_dates = factor_panel.index.intersection(returns_panel.index)
    for cp in control_panels.values():
        common_dates = common_dates.intersection(cp.index)

    common_symbols = set(factor_panel.columns)
    common_symbols &= set(returns_panel.columns)
    for cp in control_panels.values():
        common_symbols &= set(cp.columns)
    common_symbols = sorted(common_symbols)

    if not common_symbols or len(common_dates) == 0:
        return pd.Series(dtype=float)

    partial_ic_values = {}
    for date in common_dates:
        y = factor_panel.loc[date].reindex(common_symbols).dropna()
        ret = returns_panel.loc[date].reindex(common_symbols).dropna()

        controls = {}
        for name, cp in control_panels.items():
            if date in cp.index:
                controls[name] = cp.loc[date].reindex(common_symbols)
        controls_df = pd.DataFrame(controls).dropna()

        common_idx = y.index.intersection(ret.index).intersection(controls_df.index)
        if len(common_idx) < min_stocks:
            continue

        y_aligned = y.loc[common_idx]
        ret_aligned = ret.loc[common_idx]
        x = sm.add_constant(controls_df.loc[common_idx])

        if x.shape[1] < 2:
            continue

        try:
            factor_model = sm.OLS(y_aligned, x).fit()
            factor_resid = y_aligned - factor_model.fittedvalues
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
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gram-Schmidt stepwise orthogonalization of factors.

    Returns:
        (orig_corr, orth_corr) — correlation matrices before and after orthogonalization
    """
    factor_names = list(factor_panels.keys())
    if len(factor_names) <= 1:
        return (
            pd.DataFrame(index=factor_names, columns=factor_names, dtype=float),
            pd.DataFrame(index=factor_names, columns=factor_names, dtype=float),
        )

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
        return (
            pd.DataFrame(index=factor_names, columns=factor_names, dtype=float).fillna(
                0
            ),
            pd.DataFrame(index=factor_names, columns=factor_names, dtype=float).fillna(
                0
            ),
        )

    common_dates = sorted(common_dates)
    common_symbols = sorted(common_symbols)

    aligned = {}
    for name in factor_names:
        aligned[name] = factor_panels[name].loc[common_dates, common_symbols]

    orthogonalized = {}
    for i, name in enumerate(factor_names):
        residual = aligned[name].copy()
        for j in range(i):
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
    """Effective Number of Bets from eigenvalue entropy.

    ENB = exp(-sum(p_i * log(p_i))), p_i = lambda_i / sum(lambda)
    """
    eigenvalues = np.linalg.eigvalsh(correlation_matrix.values)
    if eigenvalues.sum() <= 0:
        return 1.0
    weights = eigenvalues / eigenvalues.sum()
    entropy = -np.sum(weights * np.log(weights + 1e-10))
    return float(np.exp(entropy))
