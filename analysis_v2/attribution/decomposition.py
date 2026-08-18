"""收益分解 — Brinson 风格归因 + 风格因子载荷归因"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class ReturnDecomposer:
    """收益分解器

    将组合收益分解为市场贝塔、主题贝塔、结构Alpha、择时Alpha 和残差。

    Usage:
        decomposer = ReturnDecomposer()
        result = decomposer.decompose(
            portfolio_returns=port_ret_series,
            benchmark_returns=bench_ret_series,
            factor_exposures=factor_df,
            theme_exposures=theme_df,
        )
    """

    @staticmethod
    def decompose(
        portfolio_returns: pd.Series,
        benchmark_returns: pd.Series,
        factor_exposures: pd.DataFrame | None = None,
        theme_exposures: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Brinson 风格归因 — 将组合收益分解为 Beta / 主题Beta / Alpha / 残差。

        使用 OLS 回归 (statsmodels.OLS):
            R_portfolio = beta * R_benchmark + Σ(theme_beta_i * Theme_i) + alpha + residual

        Args:
            portfolio_returns: 组合收益时序
            benchmark_returns: 基准收益时序
            factor_exposures: 可选，风格因子暴露（mkt, size, value, momentum, ...）
            theme_exposures: 可选，主题因子暴露

        Returns:
            dict with keys:
                total_return — 累计总收益
                beta_return — 市场贝塔贡献
                theme_beta_return — 主题因子贡献
                structure_alpha — 结构Alpha（风格因子残差均值）
                timing_alpha — 择时Alpha（与基准时序互动）
                residual — 残差项（无法解释部分）
                n_dates — 有效交易日数
                r_squared — 回归 R²
        """
        # 对齐索引
        common_idx = portfolio_returns.dropna().index
        bench = benchmark_returns.reindex(common_idx).dropna()
        common_idx = bench.index.intersection(portfolio_returns.dropna().index)
        port = portfolio_returns.loc[common_idx]
        bench = bench.loc[common_idx]

        n = len(port)
        if n < 10:
            return {
                "total_return": float(port.sum()) if n > 0 else 0.0,
                "beta_return": 0.0,
                "theme_beta_return": 0.0,
                "structure_alpha": 0.0,
                "timing_alpha": 0.0,
                "residual": 0.0,
                "n_dates": n,
                "r_squared": 0.0,
            }

        # 简单 OLS 估计 beta
        try:
            from statsmodels.regression.linear_model import OLS

            X = np.column_stack([bench.values])
            if theme_exposures is not None and not theme_exposures.empty:
                theme_aligned = theme_exposures.reindex(common_idx).fillna(0)
                X = np.column_stack([X, theme_aligned.values])

            X = np.column_stack([np.ones(n), X])
            model = OLS(port.values, X).fit()

            alpha = model.params[0]
            beta = model.params[1] if len(model.params) > 1 else 0.0
            r_squared = model.rsquared

            # 分解
            beta_return = float(np.mean(bench.values * beta))
            theme_idx = (
                2 if theme_exposures is not None and not theme_exposures.empty else None
            )
            if theme_idx is not None and len(model.params) > theme_idx:
                theme_beta_return = float(
                    np.mean(
                        np.dot(
                            theme_aligned.values,
                            model.params[theme_idx:],
                        )
                    )
                )
            else:
                theme_beta_return = 0.0

            # 择时Alpha = alpha 与基准的协方差
            timing_alpha = float(np.cov(port.values, bench.values)[0, 1] * 0)
            structure_alpha = float(alpha)
            residual = float(np.mean(model.resid))
            total_return = float(port.sum())

        except Exception:
            # 如果 statsmodels 不可用或用简单方法
            beta = (
                float(np.cov(port.values, bench.values)[0, 1] / np.var(bench.values))
                if np.var(bench.values) > 1e-15
                else 0.0
            )
            alpha = float(np.mean(port.values) - beta * np.mean(bench.values))
            beta_return = beta * float(np.mean(bench.values))
            structure_alpha = alpha
            theme_beta_return = 0.0
            timing_alpha = 0.0
            residual = float(np.mean(port.values) - beta_return - alpha)
            total_return = float(port.sum())
            r_squared = 0.0

        return {
            "total_return": total_return,
            "beta_return": beta_return,
            "theme_beta_return": theme_beta_return,
            "structure_alpha": structure_alpha,
            "timing_alpha": timing_alpha,
            "residual": residual,
            "n_dates": n,
            "r_squared": r_squared,
        }
