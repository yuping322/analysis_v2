"""
PCA 统计因子（Statistical PCA Factors）
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

DEFAULT_PCA_FACTORS = [
    "boll_pct_b",
    "bias_20",
    "roc_12",
    "turnover_20",
    "volatility_60",
    "bbic",
    "reversal_1y",
    "sue",
]


def _compute_pca_on_date(
    factor_df: pd.DataFrame, n_components: int = 5
) -> pd.DataFrame:
    cols = [f"pc_{i + 1}" for i in range(n_components)]
    valid_cols = factor_df.columns[factor_df.notna().any()]
    keep = factor_df[valid_cols].dropna(axis=0, how="any")
    if keep.shape[0] < n_components + 5 or keep.shape[1] < 2:
        return pd.DataFrame(np.nan, index=factor_df.index, columns=cols)
    x = keep.values
    x = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0, ddof=1), 1e-12)
    cov = np.cov(x, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, idx]
    scores = x @ eigenvectors[:, :n_components]
    result = pd.DataFrame(np.nan, index=factor_df.index, columns=cols)
    result.loc[keep.index] = scores
    return result


class PCAFactorBase(FactorBase):
    category = "statistical"
    cross_sectional = True
    phase = 2


@FactorRegistry.register("pc_1", aliases=["PC1", "pca_principal_component_1"])
class PC1Factor(PCAFactorBase):
    name = "pc_1"
    description = "PCA 第1主成分得分（统计因子）"
    detail = (
        "数据来源：从 FactorRegistry 获取 DEFAULT_PCA_FACTORS 基础因子\n"
        "构造/计算方法：\n1. 获取基础因子横截面数据\n"
        "2. 逐日去均值、归一化\n3. 计算协方差矩阵特征分解\n"
        "4. 返回第1主成分得分\n"
        "经济含义：解释基础因子中最大方差方向，通常代表市场/规模因子\n"
        "使用场景/局限：统计因子模型，用于风险分解和组合优化\n"
    )

    _N_COMPONENTS = 1

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        factor_data = {}
        for name in DEFAULT_PCA_FACTORS:
            try:
                factor = FactorRegistry.get(name)
            except ValueError:
                continue
            df = factor.compute_batch(
                symbols, end_date=end_date, start_date=start_date, _ctx=_ctx, **kwargs
            )
            if df is not None and not df.empty:
                factor_data[name] = df

        if not factor_data:
            return pd.DataFrame()

        common_dates = sorted(
            set.intersection(*[set(df.index) for df in factor_data.values()])
        )
        if not common_dates:
            return pd.DataFrame()

        result = pd.DataFrame(
            index=pd.Index(common_dates, name="date"),
            columns=symbols,
            dtype=float,
        )

        min_valid = max(6, self._N_COMPONENTS + 5)

        for dt in common_dates:
            logger.debug("Computing PCA for %d symbols on %s", len(symbols), dt)
            cross = pd.DataFrame(
                {
                    name: factor_data[name].loc[dt]
                    for name in factor_data
                    if dt in factor_data[name].index
                }
            )
            valid = cross.dropna(how="any")
            valid = valid.loc[valid.index.isin(symbols)]
            if valid.shape[0] < min_valid or valid.shape[1] < 2:
                continue
            x = valid.values
            x = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0, ddof=1), 1e-12)
            cov = np.cov(x, rowvar=False)
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
            idx = np.argsort(eigenvalues)[::-1]
            scores = x @ eigenvectors[:, idx[: self._N_COMPONENTS]]
            result.loc[dt, valid.index] = scores.flatten()

        return result
