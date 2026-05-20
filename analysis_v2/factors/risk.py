"""
Factor risk analysis module.

Provides factor risk-related computation functions.
Pure local computation, no direct data imports.

Main functions:
- get_factor_cov: Compute factor covariance matrix
- get_factor_variance: Compute factor variance
- get_factor_correlation: Compute factor correlation matrix
- factor_risk_analysis: Factor risk decomposition
- compute_style_factor_returns_real: Fama-MacBeth cross-sectional regression
"""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

from analysis_v2.core.utils import safe_divide
from analysis_v2.core.config import LOOKBACK_DAYS
from analysis_v2.data.abstract_data_source import AbstractDataSource, DataSourceContext

from ..factor_batch._group_rolling import (
    pct_change,
    rolling_kurt,
    rolling_mean,
    rolling_skew,
    rolling_std,
    rolling_var,
)
from .base import Factor, FactorRegistry

# 默认无风险利率（年化）
DEFAULT_RISK_FREE_RATE = 0.03

_BATCH_DAYS_ESTIMATE = LOOKBACK_DAYS

CNE6_STYLE_FACTORS = [
    "beta",
    "momentum",
    "volatility",
    "liquidity",
]

INDEX_MAP = {
    "hs300": "000300.SH",
    "csi500": "000905.SH",
    "csi1000": "000852.SH",
    "zz800": "000906.SH",
    "zzqz": "000985.SH",
}


def get_factor_cov(
    factor_returns: pd.DataFrame,
    method: Literal["sample", "shrinkage", "ewma"] = "sample",
    shrinkage: float | None = None,
    halflife: int | None = None,
) -> pd.DataFrame:
    """Compute factor covariance matrix.

    Args:
        factor_returns: Factor returns data, index is date, columns are factor names.
        method: Covariance estimation method: 'sample', 'shrinkage', or 'ewma'.
        shrinkage: Shrinkage coefficient (0-1), only used when method='shrinkage'.
        halflife: Half-life, only used when method='ewma'.

    Returns:
        Factor covariance matrix.
    """
    factor_returns = factor_returns.dropna()

    if len(factor_returns) < 2:
        if factor_returns.shape[1] > 0:
            n = factor_returns.shape[1]
            return pd.DataFrame(
                np.full((n, n), np.nan),
                index=factor_returns.columns,
                columns=factor_returns.columns,
            )
        return pd.DataFrame()

    if method == "sample":
        cov = factor_returns.cov()
    elif method == "shrinkage":
        cov = _shrinkage_cov(factor_returns, shrinkage)
    elif method == "ewma":
        cov = _ewma_cov(factor_returns, halflife)
    else:
        cov = factor_returns.cov()

    return cov


def _shrinkage_cov(
    returns: pd.DataFrame,
    shrinkage: float | None = None,
) -> pd.DataFrame:
    """Ledoit-Wolf shrinkage covariance estimator.

    Args:
        returns: Returns data.
        shrinkage: Shrinkage coefficient. If None, computed via Ledoit-Wolf formula.

    Returns:
        Shrunk covariance matrix.
    """
    len(returns)
    returns.shape[1]

    sample_cov = returns.cov()

    target = np.diag(np.diag(sample_cov.values))

    if shrinkage is None:
        shrinkage = _ledoit_wolf_shrinkage(returns.values, sample_cov.values)

    shrunk_cov = shrinkage * target + (1 - shrinkage) * sample_cov.values

    return pd.DataFrame(shrunk_cov, index=sample_cov.index, columns=sample_cov.columns)


def _ledoit_wolf_shrinkage(
    X: np.ndarray,
    sample_cov: np.ndarray,
) -> float:
    """Compute Ledoit-Wolf optimal shrinkage coefficient.

    Reference: Ledoit & Wolf (2004)
    "A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices"

    Args:
        X: Returns data array.
        sample_cov: Sample covariance matrix.

    Returns:
        Optimal shrinkage coefficient in [0, 1].
    """
    n, p = X.shape

    X_centered = X - X.mean(axis=0)
    stds = X_centered.std(axis=0, ddof=1)
    stds = np.where(stds < 1e-12, 1, stds)
    X_std = X_centered / stds

    sample_corr = np.corrcoef(X_std.T)

    target = np.eye(p)

    delta = np.sum((sample_corr - target) ** 2) / p

    phi = 0.0
    for k in range(n):
        phi += np.sum((np.outer(X_std[k], X_std[k]) - sample_corr) ** 2)
    phi = phi / (n * n * p)

    return max(0, min(1, phi / delta)) if delta > 0 else 0


def _ewma_cov(
    returns: pd.DataFrame,
    halflife: int | None = None,
) -> pd.DataFrame:
    """Exponentially weighted moving average covariance.

    Args:
        returns: Returns data.
        halflife: Half-life for exponential weighting. Default 20.

    Returns:
        EWMA covariance matrix.
    """
    if halflife is None:
        halflife = 20

    1 - np.exp(-np.log(2) / halflife)

    factors = returns.columns
    n = len(factors)
    cov_matrix = np.zeros((n, n))

    ewm_means = {f: returns[f].ewm(halflife=halflife).mean().iloc[-1] for f in factors}
    ewm_prods = {}
    for fi in factors:
        for fj in factors:
            key = (fi, fj)
            ewm_prods[key] = (
                (returns[fi] * returns[fj]).ewm(halflife=halflife).mean().iloc[-1]
            )

    for i, fi in enumerate(factors):
        for j, fj in enumerate(factors):
            cov_matrix[i, j] = ewm_prods[(fi, fj)] - ewm_means[fi] * ewm_means[fj]

    return pd.DataFrame(cov_matrix, index=factors, columns=factors)


def get_factor_variance(
    factor_returns: pd.DataFrame,
    annualize: bool = True,
    periods_per_year: int = 252,
) -> pd.Series:
    """Compute factor variance.

    Args:
        factor_returns: Factor returns data.
        annualize: Whether to annualize.
        periods_per_year: Number of periods per year.

    Returns:
        Factor variance series.
    """
    variance = factor_returns.var()

    if annualize:
        variance = variance * periods_per_year

    return variance


def get_factor_correlation(
    factor_returns: pd.DataFrame,
    method: Literal["pearson", "spearman"] = "pearson",
) -> pd.DataFrame:
    """Compute factor correlation matrix.

    Args:
        factor_returns: Factor returns data.
        method: Correlation method: 'pearson' or 'spearman'.

    Returns:
        Factor correlation matrix.
    """
    return factor_returns.corr(method=method)


def factor_risk_analysis(
    factor_returns: pd.DataFrame,
    portfolio_weights: np.ndarray | None = None,
    annualize: bool = True,
) -> dict:
    """Decompose portfolio risk into factor contributions.

    Args:
        factor_returns: Factor returns data.
        portfolio_weights: Portfolio factor exposure weights.
        annualize: Whether to annualize variance.

    Returns:
        Dictionary with risk decomposition results.
    """
    variance = get_factor_variance(factor_returns, annualize=annualize)
    std = np.sqrt(variance)

    result: dict = {
        "variance": variance,
        "std": std,
    }

    if portfolio_weights is not None:
        cov = get_factor_cov(factor_returns)
        portfolio_var = portfolio_weights @ cov.values @ portfolio_weights

        portfolio_vol = np.sqrt(portfolio_var)
        mcr = cov.values @ portfolio_weights / portfolio_vol
        cr = portfolio_weights * mcr
        cr_pct = cr / portfolio_vol * 100

        result["marginal_contribution"] = mcr
        result["risk_contribution_pct"] = cr_pct

    return result


def compute_factor_covariance(
    factor_returns: pd.DataFrame,
    window: int = 252,
) -> pd.DataFrame:
    """Compute factor covariance matrix over the most recent window.

    Args:
        factor_returns: Factor returns time series.
        window: Window size (trading days).

    Returns:
        Factor covariance matrix for the most recent window.
    """
    if factor_returns.empty or len(factor_returns) < 2:
        return pd.DataFrame()

    return factor_returns.tail(window).cov()


def compute_style_factor_returns_real(
    factors: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    universe: str = "hs300",
    industry: str = "sw_l1",
    data_source: AbstractDataSource | None = None,
) -> pd.DataFrame:
    """Compute style factor returns using real data (Fama-MacBeth method).

    Steps:
    1. Get daily returns for all stocks in the universe.
    2. Compute each stock's exposure on style factors.
    3. Cross-sectional regression for each trading day:
       R_i = alpha + sum(beta_k * f_k) + epsilon_i
    4. Return factor return time series.

    Args:
        factors: Factor names. Default uses CNE6 style factors.
        start_date: Start date, format 'YYYY-MM-DD'.
        end_date: End date, format 'YYYY-MM-DD'.
        universe: Stock universe: 'hs300', 'csi500', 'csi1000', 'zz800', 'zzqz'.
        industry: Industry classification standard (not used currently).
        data_source: Data source instance. Uses global context if None.

    Returns:
        Factor return time series, index is date, columns are factor names.
    """
    if data_source is None:
        data_source = DataSourceContext.get_data_source()

    if factors is None:
        factors = CNE6_STYLE_FACTORS.copy()

    index_code = INDEX_MAP.get(universe, "000300.SH")

    if end_date is None:
        end_date = pd.Timestamp.now().strftime("%Y-%m-%d")
    if start_date is None:
        start_dt = pd.Timestamp(end_date) - pd.Timedelta(days=365)
        start_date = start_dt.strftime("%Y-%m-%d")

    try:
        stocks = data_source.get_index_components(index_code, end_date)
    except Exception as e:
        logger.debug("Failed to get index components: %s", e)
        return pd.DataFrame()

    if not stocks:
        return pd.DataFrame()

    max_stocks = 100
    if len(stocks) > max_stocks:
        import random

        rng = random.Random(42)
        stocks = rng.sample(stocks, max_stocks)

    try:
        price_data = data_source.get_stock_daily(
            stocks,
            start_date=start_date,
            end_date=end_date,
            adjust="qfq",
        )

        price_data_list = []
        for stock, df in price_data.items():
            if df is not None and not df.empty:
                df = df.copy()
                df["code"] = stock
                price_data_list.append(df)

        if not price_data_list:
            return pd.DataFrame()

        price_df = pd.concat(price_data_list)
        price_df = price_df.reset_index()
        if "datetime" not in price_df.columns:
            first_col = price_df.columns[0]
            price_df = price_df.rename(columns={first_col: "datetime"})
    except Exception as e:
        logger.debug("Failed to process price data: %s", e)
        return pd.DataFrame()

    if price_df.empty:
        return pd.DataFrame()

    returns_pivot = price_df.pivot_table(
        index="datetime", columns="code", values="close"
    )
    daily_returns = returns_pivot.pct_change(fill_method=None).dropna()

    if daily_returns.empty:
        return pd.DataFrame()

    factor_return_list = []
    all_dates = list(daily_returns.index)

    for date_idx in range(len(all_dates)):
        date = all_dates[date_idx]

        factor_exposures = _calculate_factor_exposures(
            stocks, date, factors, data_source
        )

        if factor_exposures.empty:
            continue

        common_stocks = list(set(daily_returns.columns) & set(factor_exposures.index))
        if len(common_stocks) < 10:
            continue

        stock_returns = daily_returns.loc[date, common_stocks].values
        valid_mask = ~np.isnan(stock_returns)
        if valid_mask.sum() < 10:
            continue

        y = stock_returns[valid_mask]
        X = factor_exposures.loc[common_stocks].values[valid_mask]

        X_mean = np.nanmean(X, axis=0)
        X_std = np.nanstd(X, axis=0)
        X_std = np.where(X_std < 1e-12, 1, X_std)
        X = (X - X_mean) / X_std
        X = np.nan_to_num(X, 0)

        X_with_const = np.column_stack([np.ones(len(y)), X])

        try:
            XtX = X_with_const.T @ X_with_const
            Xty = X_with_const.T @ y
            coeffs = np.linalg.solve(XtX, Xty)

            factor_returns_row = {"date": date}
            for i, factor_name in enumerate(factors):
                factor_returns_row[factor_name] = coeffs[i + 1]
            factor_return_list.append(factor_returns_row)
        except np.linalg.LinAlgError:
            continue

    if not factor_return_list:
        return pd.DataFrame()

    result_df = pd.DataFrame(factor_return_list)
    return result_df.set_index("date")


def _calculate_factor_exposures(
    stocks: list[str],
    date: str | pd.Timestamp,
    factors: list[str],
    data_source: AbstractDataSource | None = None,
) -> pd.DataFrame:
    """Compute stock exposures on style factors.

    Args:
        stocks: Stock code list.
        date: Calculation date.
        factors: Factor names.
        data_source: Data source instance.

    Returns:
        Factor exposure matrix, index is stock code, columns are factor names.
    """
    if data_source is None:
        data_source = DataSourceContext.get_data_source()

    date_str = str(date)[:10] if isinstance(date, pd.Timestamp) else str(date)[:10]

    exposures = pd.DataFrame(index=stocks)

    if "beta" in factors:
        exposures["beta"] = _calculate_beta(stocks, date_str, data_source)

    if "momentum" in factors:
        exposures["momentum"] = _calculate_momentum(stocks, date_str, data_source)

    if "volatility" in factors:
        exposures["volatility"] = _calculate_volatility(stocks, date_str, data_source)

    if "liquidity" in factors:
        exposures["liquidity"] = _calculate_liquidity(stocks, date_str, data_source)

    exposures = exposures.fillna(0)
    return exposures.replace([np.inf, -np.inf], 0)


def _calculate_beta(
    stocks: list[str],
    date_str: str,
    data_source: AbstractDataSource,
    window: int = 252,
) -> pd.Series:
    """Compute stock beta values.

    Uses daily returns over the past `window` trading days regressed against market returns.

    Args:
        stocks: Stock code list.
        date_str: End date string.
        data_source: Data source instance.
        window: Lookback window in trading days.

    Returns:
        Beta series indexed by stock code.
    """
    try:
        start_dt = pd.Timestamp(date_str) - pd.Timedelta(days=window * 2)
        start_str = start_dt.strftime("%Y-%m-%d")

        index_df = data_source.get_index_daily(
            "000300.SH",
            start_date=start_str,
            end_date=date_str,
        )

        if index_df is None or index_df.empty:
            return pd.Series(1.0, index=stocks)

        index_prices = index_df["close"]
        market_returns = index_prices.pct_change(fill_method=None).dropna()

        betas = {}
        for stock in stocks:
            try:
                stock_df = data_source.get_stock_daily(
                    stock,
                    start_date=start_str,
                    end_date=date_str,
                    adjust="qfq",
                )

                if stock_df is None or stock_df.empty:
                    betas[stock] = 1.0
                    continue

                stock_prices = stock_df["close"]
                stock_returns = stock_prices.pct_change(fill_method=None).dropna()

                common_idx = market_returns.index.intersection(stock_returns.index)
                if len(common_idx) < 60:
                    betas[stock] = 1.0
                    continue

                m_ret = market_returns.loc[common_idx].values
                s_ret = stock_returns.loc[common_idx].values

                cov = np.cov(s_ret, m_ret)[0, 1]
                var_m = np.var(m_ret)

                if var_m > 0:
                    betas[stock] = cov / var_m
                else:
                    betas[stock] = 1.0

            except Exception as e:
                logger.debug("Beta calculation failed for %s: %s", stock, e)
                betas[stock] = 1.0

        mean_beta = np.mean(list(betas.values())) if betas else 1.0
        for stock in stocks:
            if stock not in betas:
                betas[stock] = mean_beta

        return pd.Series(betas)

    except Exception as e:
        logger.debug("Failed to calculate beta: %s", e)
        return pd.Series(1.0, index=stocks)


def _calculate_momentum(
    stocks: list[str],
    date_str: str,
    data_source: AbstractDataSource,
    skip_months: int = 1,
    lookback_months: int = 12,
) -> pd.Series:
    """Compute momentum factor: past 12-month return excluding the most recent 1 month.

    Args:
        stocks: Stock code list.
        date_str: End date string.
        data_source: Data source instance.
        skip_months: Months to skip from the most recent.
        lookback_months: Lookback period in months.

    Returns:
        Momentum series indexed by stock code.
    """
    try:
        end_dt = pd.Timestamp(date_str)
        start_dt = end_dt - pd.Timedelta(days=(lookback_months + skip_months) * 30)
        start_str = start_dt.strftime("%Y-%m-%d")

        momentums = {}
        for stock in stocks:
            try:
                prices_df = data_source.get_stock_daily(
                    stock,
                    start_date=start_str,
                    end_date=date_str,
                    adjust="qfq",
                )

                if prices_df is None or prices_df.empty or len(prices_df) < 60:
                    momentums[stock] = 0.0
                    continue

                close = prices_df["close"]
                skip_days = skip_months * 20
                lookback_days = lookback_months * 20

                if len(close) < lookback_days:
                    momentums[stock] = 0.0
                    continue

                price_start = close.iloc[-lookback_days]
                price_end = (
                    close.iloc[-skip_days] if len(close) > skip_days else close.iloc[-1]
                )

                momentums[stock] = (price_end / price_start) - 1.0

            except Exception as e:
                logger.debug("Momentum calculation failed for %s: %s", stock, e)
                momentums[stock] = 0.0

        mean_momentum = np.mean(list(momentums.values())) if momentums else 0.0
        for stock in stocks:
            if stock not in momentums:
                momentums[stock] = mean_momentum

        return pd.Series(momentums)

    except Exception as e:
        logger.debug("Failed to calculate momentum: %s", e)
        return pd.Series(0.0, index=stocks)


def _calculate_volatility(
    stocks: list[str],
    date_str: str,
    data_source: AbstractDataSource,
    window: int = 252,
) -> pd.Series:
    """Compute volatility factor: annualized daily return std over the past year.

    Args:
        stocks: Stock code list.
        date_str: End date string.
        data_source: Data source instance.
        window: Lookback window in trading days.

    Returns:
        Volatility series indexed by stock code.
    """
    try:
        start_dt = pd.Timestamp(date_str) - pd.Timedelta(days=window * 2)
        start_str = start_dt.strftime("%Y-%m-%d")

        vols = {}
        for stock in stocks:
            try:
                prices_df = data_source.get_stock_daily(
                    stock,
                    start_date=start_str,
                    end_date=date_str,
                    adjust="qfq",
                )

                if prices_df is None or prices_df.empty or len(prices_df) < 60:
                    vols[stock] = 0.0
                    continue

                returns = prices_df["close"].pct_change(fill_method=None).dropna()
                vols[stock] = returns.std() * np.sqrt(252)

            except Exception as e:
                logger.debug("Volatility calculation failed for %s: %s", stock, e)
                vols[stock] = 0.0

        mean_vol = np.mean(list(vols.values())) if vols else 0.0
        for stock in stocks:
            if stock not in vols:
                vols[stock] = mean_vol

        return pd.Series(vols)

    except Exception as e:
        logger.debug("Failed to calculate volatility: %s", e)
        return pd.Series(0.0, index=stocks)


def _calculate_liquidity(
    stocks: list[str],
    date_str: str,
    data_source: AbstractDataSource,
    window: int = 20,
) -> pd.Series:
    """Compute liquidity factor: log average volume as liquidity proxy.

    Args:
        stocks: Stock code list.
        date_str: End date string.
        data_source: Data source instance.
        window: Lookback window in trading days.

    Returns:
        Liquidity series indexed by stock code.
    """
    try:
        start_dt = pd.Timestamp(date_str) - pd.Timedelta(days=window * 2)
        start_str = start_dt.strftime("%Y-%m-%d")

        liqs = {}
        for stock in stocks:
            try:
                prices_df = data_source.get_stock_daily(
                    stock,
                    start_date=start_str,
                    end_date=date_str,
                    adjust="qfq",
                )

                if prices_df is None or prices_df.empty:
                    liqs[stock] = 0.0
                    continue

                avg_volume = prices_df["volume"].mean()
                liqs[stock] = np.log1p(avg_volume)

            except Exception as e:
                logger.debug("Liquidity calculation failed for %s: %s", stock, e)
                liqs[stock] = 0.0

        mean_liq = np.mean(list(liqs.values())) if liqs else 0.0
        for stock in stocks:
            if stock not in liqs:
                liqs[stock] = mean_liq

        return pd.Series(liqs)

    except Exception as e:
        logger.debug("Failed to calculate liquidity: %s", e)
        return pd.Series(0.0, index=stocks)


def portfolio_factor_risk(
    factor_exposure: np.ndarray,
    factor_cov: pd.DataFrame,
    idiosyncratic_var: float | None = None,
) -> dict[str, float]:
    """Compute portfolio factor risk.

    Args:
        factor_exposure: Portfolio factor exposure.
        factor_cov: Factor covariance matrix.
        idiosyncratic_var: Idiosyncratic risk variance.

    Returns:
        Dictionary with risk decomposition:
        - total_risk: Total risk
        - factor_risk: Factor risk
        - idiosyncratic_risk: Idiosyncratic risk
        - factor_risk_pct: Factor risk as percentage of total
    """
    factor_variance = factor_exposure @ factor_cov.values @ factor_exposure
    factor_risk = np.sqrt(factor_variance)

    if idiosyncratic_var is not None:
        idiosyncratic_risk = np.sqrt(idiosyncratic_var)
        total_variance = factor_variance + idiosyncratic_var
    else:
        idiosyncratic_risk = 0.0
        total_variance = factor_variance

    total_risk = np.sqrt(total_variance)

    return {
        "total_risk": total_risk,
        "factor_risk": factor_risk,
        "idiosyncratic_risk": idiosyncratic_risk,
        "factor_risk_pct": safe_divide(factor_risk, total_risk) * 100
        if total_risk > 0
        else 0.0,
    }


def rolling_factor_cov(
    factor_returns: pd.DataFrame,
    window: int = 60,
    method: Literal["sample", "shrinkage", "ewma"] = "sample",
) -> pd.DataFrame:
    """Compute factor covariance matrix over the most recent window.

    Args:
        factor_returns: Factor returns data.
        window: Window size.
        method: Covariance estimation method.

    Returns:
        Factor covariance matrix for the most recent window.
    """
    if len(factor_returns) < window:
        return get_factor_cov(factor_returns, method)

    return factor_returns.tail(window).cov()


def eigenvalue_decomposition(
    cov_matrix: pd.DataFrame,
    top_n: int | None = None,
) -> dict[str, np.ndarray | pd.DataFrame]:
    """Eigenvalue decomposition for PCA.

    Args:
        cov_matrix: Covariance matrix.
        top_n: Keep top N principal components.

    Returns:
        Dictionary with:
        - eigenvalues: Eigenvalues
        - eigenvectors: Eigenvectors
        - explained_variance_ratio: Explained variance ratio
    """
    cov_values = (cov_matrix.values + cov_matrix.values.T) / 2
    cov_values = np.where(np.isfinite(cov_values), cov_values, 0.0)

    eigenvalues, eigenvectors = np.linalg.eigh(cov_values)
    eigenvalues = np.clip(eigenvalues, 0.0, None)

    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    total = eigenvalues.sum()
    if total == 0:
        explained_variance_ratio = np.zeros_like(eigenvalues)
    else:
        explained_variance_ratio = eigenvalues / total

    if top_n is not None:
        eigenvalues = eigenvalues[:top_n]
        eigenvectors = eigenvectors[:, :top_n]
        explained_variance_ratio = explained_variance_ratio[:top_n]

    return {
        "eigenvalues": eigenvalues,
        "eigenvectors": pd.DataFrame(
            eigenvectors,
            index=cov_matrix.index,
            columns=[f"PC{i + 1}" for i in range(eigenvectors.shape[1])],
        ),
        "explained_variance_ratio": explained_variance_ratio,
    }


# ── Sharpe Ratio 夏普比率 ────────────────────────────────────────────


def _sharpe_eval(ctx, window: int) -> np.ndarray:
    """向量化计算夏普比率。"""
    ret = pct_change(ctx["close"], ctx.group_labels, 1).values
    ann_mean = rolling_mean(ret, ctx.group_labels, window).values * 252
    ann_std = rolling_std(ret, ctx.group_labels, window).values * np.sqrt(252)
    ann_std_safe = np.where(ann_std < 1e-10, np.nan, ann_std)
    rf = DEFAULT_RISK_FREE_RATE
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (ann_mean - rf) / ann_std_safe
        result = np.where(ann_std_safe >= 1e-10, result, np.nan)
    return result.astype(np.float32)


@FactorRegistry.register("sharpe_ratio_20", aliases=["SHARPE_RATIO_20"])
class SharpeRatio20RiskFactor(Factor):
    name = "sharpe_ratio_20"
    category = "risk_factors"
    description = "20日夏普比率 = (Rp - Rf) / Sigma_p"
    detail = (
        "数据来源：日线行情 (stock_daily: close)\n"
        "构造/计算方法：\n"
        "1. 日收益率：r_t = Close_t / Close_{t-1} - 1\n"
        "2. 超额收益：excess = r_t - Rf（Rf为无风险利率，日频，年化3%）\n"
        "3. 夏普比率 = mean(excess) / std(excess) x sqrt(252)\n"
        "注：衡量单位风险获得的超额收益，年化后更直观\n"
        "经济含义：衡量单位风险获得的超额回报，20日短期风险调整后收益\n"
        "符号处理/解读：正值表示风险调整后为正收益；负值表示跑输无风险利率\n"
        "缺失处理：至少需要前50+20个交易日数据，不足时返回空序列\n"
        "使用场景/局限：短期风险调整收益评估，用于动量策略和风险评价"
    )
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"window": 20}

    def evaluate(self, ctx):
        return _sharpe_eval(ctx, 20)


@FactorRegistry.register("sharpe_ratio_60", aliases=["SHARPE_RATIO_60"])
class SharpeRatio60RiskFactor(Factor):
    name = "sharpe_ratio_60"
    category = "risk_factors"
    description = "60日夏普比率 = (Rp - Rf) / Sigma_p"
    detail = (
        "数据来源：日线行情 (stock_daily: close)\n"
        "构造/计算方法：\n"
        "1. 日收益率：r_t = Close_t / Close_{t-1} - 1\n"
        "2. 超额收益：excess = r_t - Rf（Rf为无风险利率，日频，年化3%）\n"
        "3. 夏普比率 = mean(excess) / std(excess) x sqrt(252)\n"
        "注：衡量单位风险获得的超额收益，年化后更直观\n"
        "经济含义：中期风险调整后收益，60日夏普比率\n"
        "符号处理/解读：正值表示风险调整后为正收益，负值表示跑输无风险利率\n"
        "缺失处理：至少需要前50+60个交易日数据，不足时返回空序列\n"
        "使用场景/局限：中期风险调整收益评估，比20日更平滑"
    )
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"window": 60}

    def evaluate(self, ctx):
        return _sharpe_eval(ctx, 60)


@FactorRegistry.register("sharpe_ratio_120", aliases=["SHARPE_RATIO_120"])
class SharpeRatio120RiskFactor(Factor):
    name = "sharpe_ratio_120"
    category = "risk_factors"
    description = "120日夏普比率 = (Rp - Rf) / Sigma_p"
    detail = (
        "数据来源：日线行情 (stock_daily: close)\n"
        "构造/计算方法：\n"
        "1. 日收益率：r_t = Close_t / Close_{t-1} - 1\n"
        "2. 超额收益：excess = r_t - Rf（Rf为无风险利率，日频，年化3%）\n"
        "3. 夏普比率 = mean(excess) / std(excess) x sqrt(252)\n"
        "注：衡量单位风险获得的超额收益，年化后更直观\n"
        "经济含义：长期风险调整后收益，120日夏普比率\n"
        "符号处理/解读：正值表示风险调整后为正收益，负值表示跑输无风险利率\n"
        "缺失处理：至少需要前50+120个交易日数据，不足时返回空序列\n"
        "使用场景/局限：长期风险调整收益评估，用于基金绩效评价"
    )
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"window": 120}

    def evaluate(self, ctx):
        return _sharpe_eval(ctx, 120)


# ── Variance 方差 ──────────────────────────────────────────────────


def _variance_eval(ctx, window: int) -> np.ndarray:
    ret = pct_change(ctx["close"], ctx.group_labels, 1).values
    return (rolling_var(ret, ctx.group_labels, window).values * 252).astype(np.float32)


@FactorRegistry.register("variance_20", aliases=["VARIANCE_20"])
class Variance20RiskFactor(Factor):
    name = "variance_20"
    category = "risk_factors"
    description = "20日年化方差"
    detail = "日收益率20日滚动方差，年化乘252。衡量价格波动幅度，方差越大风险越高"
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"window": 20}

    def evaluate(self, ctx):
        return _variance_eval(ctx, 20)


@FactorRegistry.register("variance_60", aliases=["VARIANCE_60"])
class Variance60RiskFactor(Factor):
    name = "variance_60"
    category = "risk_factors"
    description = "60日年化方差"
    detail = "日收益率60日滚动方差，年化乘252。衡量价格波动幅度，方差越大风险越高"
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"window": 60}

    def evaluate(self, ctx):
        return _variance_eval(ctx, 60)


@FactorRegistry.register("variance_120", aliases=["VARIANCE_120"])
class Variance120RiskFactor(Factor):
    name = "variance_120"
    category = "risk_factors"
    description = "120日年化方差"
    detail = "日收益率120日滚动方差，年化乘252。衡量价格波动幅度，方差越大风险越高"
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"window": 120}

    def evaluate(self, ctx):
        return _variance_eval(ctx, 120)


# ── Skewness 偏度 ─────────────────────────────────────────────────


def _skewness_eval(ctx, window: int) -> np.ndarray:
    ret = pct_change(ctx["close"], ctx.group_labels, 1).values
    return rolling_skew(ret, ctx.group_labels, window).values.astype(np.float32)


@FactorRegistry.register("skewness_20", aliases=["SKEWNESS_20"])
class Skewness20RiskFactor(Factor):
    name = "skewness_20"
    category = "risk_factors"
    description = "20日收益率偏度"
    detail = "日收益率20日滚动偏度。正偏=右尾长(偶尔大涨)，负偏=左尾长(偶尔大跌)"
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"window": 20}

    def evaluate(self, ctx):
        return _skewness_eval(ctx, 20)


@FactorRegistry.register("skewness_60", aliases=["SKEWNESS_60"])
class Skewness60RiskFactor(Factor):
    name = "skewness_60"
    category = "risk_factors"
    description = "60日收益率偏度"
    detail = "日收益率60日滚动偏度。正偏=右尾长(偶尔大涨)，负偏=左尾长(偶尔大跌)"
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"window": 60}

    def evaluate(self, ctx):
        return _skewness_eval(ctx, 60)


@FactorRegistry.register("skewness_120", aliases=["SKEWNESS_120"])
class Skewness120RiskFactor(Factor):
    name = "skewness_120"
    category = "risk_factors"
    description = "120日收益率偏度"
    detail = "日收益率120日滚动偏度。正偏=右尾长(偶尔大涨)，负偏=左尾长(偶尔大跌)"
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"window": 120}

    def evaluate(self, ctx):
        return _skewness_eval(ctx, 120)


# ── Kurtosis 峰度 ─────────────────────────────────────────────────


def _kurtosis_eval(ctx, window: int) -> np.ndarray:
    ret = pct_change(ctx["close"], ctx.group_labels, 1).values
    return rolling_kurt(ret, ctx.group_labels, window).values.astype(np.float32)


@FactorRegistry.register("kurtosis_20", aliases=["KURTOSIS_20"])
class Kurtosis20RiskFactor(Factor):
    name = "kurtosis_20"
    category = "risk_factors"
    description = "20日收益率峰度"
    detail = "日收益率20日滚动峰度。高峰度=极端收益概率高，尖峰厚尾"
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"window": 20}

    def evaluate(self, ctx):
        return _kurtosis_eval(ctx, 20)


@FactorRegistry.register("kurtosis_60", aliases=["KURTOSIS_60"])
class Kurtosis60RiskFactor(Factor):
    name = "kurtosis_60"
    category = "risk_factors"
    description = "60日收益率峰度"
    detail = "日收益率60日滚动峰度。高峰度=极端收益概率高，尖峰厚尾"
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"window": 60}

    def evaluate(self, ctx):
        return _kurtosis_eval(ctx, 60)


@FactorRegistry.register("kurtosis_120", aliases=["KURTOSIS_120"])
class Kurtosis120RiskFactor(Factor):
    name = "kurtosis_120"
    category = "risk_factors"
    description = "120日收益率峰度"
    detail = "日收益率120日滚动峰度。高峰度=极端收益概率高，尖峰厚尾"
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"window": 120}

    def evaluate(self, ctx):
        return _kurtosis_eval(ctx, 120)


__all__ = [
    "Kurtosis20RiskFactor",
    "Kurtosis60RiskFactor",
    "Kurtosis120RiskFactor",
    "SharpeRatio20RiskFactor",
    "SharpeRatio60RiskFactor",
    "SharpeRatio120RiskFactor",
    "Skewness20RiskFactor",
    "Skewness60RiskFactor",
    "Skewness120RiskFactor",
    "Variance20RiskFactor",
    "Variance60RiskFactor",
    "Variance120RiskFactor",
    "compute_factor_covariance",
    "compute_style_factor_returns_real",
    "eigenvalue_decomposition",
    "factor_risk_analysis",
    "get_factor_correlation",
    "get_factor_cov",
    "get_factor_variance",
    "portfolio_factor_risk",
    "rolling_factor_cov",
]
