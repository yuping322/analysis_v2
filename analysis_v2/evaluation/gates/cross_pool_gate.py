"""
CrossPoolGate — 跨股票池验证。

在 CSI500/CSI1000/CSI2000/HS300 等多个股票池上运行统一评估，
输出一致性矩阵，评估因子在不同池的稳健性。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.core.ic_core import cross_sectional_ic
from analysis_v2.evaluation.gates.base import Gate

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult

logger = logging.getLogger(__name__)


class CrossPoolGate(Gate):
    """跨股票池一致性验证 Gate。

    protocol/v1.yaml 冻结的是单一股票池 ZZ800，跨池验证是补充信号，定为 advisory。
    """

    severity = "advisory"

    DEFAULT_POOLS = ["csi500", "csi1000", "csi2000", "hs300"]

    def __init__(self, pools: list[str] | None = None):
        self.pools = pools or list(self.DEFAULT_POOLS)

    @property
    def name(self) -> str:
        return "cross_pool"

    def _load_close(self, universe: str) -> pd.DataFrame:
        # Try FactorCache first (fastest path for known universe)
        try:
            ohlcv = FactorCache().load_market_panel("2020-01-01", "2030-12-31")
            if ohlcv and "close" in ohlcv:
                return ohlcv["close"].sort_index().sort_index(axis=1)
        except Exception:
            pass
        # Try data source router second
        from analysis_v2.data.context import DataSourceContext as DataSourceRouter

        router = DataSourceRouter()
        try:
            return router.get_close(universe=universe)
        except Exception:
            pass
        from pathlib import Path

        from analysis_v2.core.config import MARKET_DATA_DIR

        p = Path(MARKET_DATA_DIR) / universe / "close.parquet"
        if p.exists():
            try:
                # allowlisted: 单文件产物读取（universe 专属 close 面板）
                return pd.read_parquet(p)
            except Exception:
                pass
        logger.debug(
            "Cannot load close data for universe=%s, using empty DataFrame", universe
        )
        return pd.DataFrame()

    def _compute_forward_returns(
        self, close_panel: pd.DataFrame, horizon: int
    ) -> pd.DataFrame:
        return close_panel.shift(-horizon) / close_panel - 1

    def _evaluate_expression_on_pool(
        self, expression: str, close_panel: pd.DataFrame
    ) -> pd.DataFrame | None:
        tall = close_panel.stack().to_frame("close").astype(float)
        tall.index.names = ["date", "symbol"]
        try:
            from analysis_v2.factors.expression.compute import compute_formula

            result = compute_formula(expression, tall)
            if isinstance(result, pd.Series) and isinstance(
                result.index, pd.MultiIndex
            ):
                return result.unstack()
            if isinstance(result, pd.Series):
                return result.to_frame("factor")
            return None
        except Exception as e:
            logger.debug("Expression evaluation failed on pool: %s", e)
            return None

    def _compute_pool_ic(
        self,
        factor_panel: pd.DataFrame,
        close_panel: pd.DataFrame,
        horizon: int,
    ) -> pd.Series | None:
        returns = self._compute_forward_returns(close_panel, horizon)
        common_dates = factor_panel.index.intersection(returns.index)
        common_symbols = factor_panel.columns.intersection(returns.columns)
        if len(common_dates) < 5 or len(common_symbols) < 5:
            return None
        ic = cross_sectional_ic(
            factor_panel.loc[common_dates, common_symbols],
            returns.loc[common_dates, common_symbols],
            method="rank",
            min_stocks=5,
        )
        if ic.empty:
            return None
        return ic

    def evaluate(self, ctx: GateContext) -> GateResult:
        expression = ctx.cache.get("expression")
        horizon = ctx.cache.get("horizon", ctx.config.get("horizon", 1))

        pool_ics: dict[str, float] = {}
        pool_n_stocks: dict[str, int] = {}
        pool_ic_series: dict[str, pd.Series] = {}
        pool_errors: dict[str, str] = {}
        pool_has_factor: dict[str, bool] = {}

        for pool in self.pools:
            close_panel = self._load_close(pool)
            if close_panel.empty or close_panel.shape[1] < 5:
                pool_n_stocks[pool] = 0
                pool_ics[pool] = np.nan
                pool_errors[pool] = "insufficient_data"
                pool_has_factor[pool] = False
                continue

            n_stocks = int(close_panel.shape[1])
            pool_n_stocks[pool] = n_stocks

            factor_panel = None
            if expression:
                # 优先从 FactorCache 加载已注册因子
                from analysis_v2.factors.base import FactorRegistry

                if FactorRegistry.get_meta(expression) is not None:
                    from analysis_v2.core import FactorCache

                    cache = FactorCache()
                    factor_panel = cache.get(
                        expression,
                        str(close_panel.index.min().date()),
                        str(close_panel.index.max().date()),
                    )
                    # 已注册因子缓存无数据 → 保持 None，不 fallback 到表达式
                else:
                    # 未注册 → 作为表达式求值
                    factor_panel = self._evaluate_expression_on_pool(
                        expression, close_panel
                    )

            if factor_panel is not None and not factor_panel.empty:
                pool_has_factor[pool] = True
                ic_series = self._compute_pool_ic(factor_panel, close_panel, horizon)
                if ic_series is not None:
                    mean_ic = float(ic_series.mean())
                    pool_ics[pool] = mean_ic
                    pool_ic_series[pool] = ic_series
                else:
                    pool_ics[pool] = np.nan
                    pool_errors[pool] = "ic_computation_failed"
            else:
                pool_has_factor[pool] = False
                pool_ics[pool] = np.nan
                pool_errors[pool] = (
                    "factor_not_available" if not expression else "evaluation_failed"
                )

        valid_pools = {
            p for p in self.pools if p in pool_ics and not np.isnan(pool_ics[p])
        }

        rank_correlation = 0.0
        cross_pool_corr: dict[str, dict[str, float]] = {}
        if len(valid_pools) >= 2:
            ic_series_list = [pool_ic_series[p] for p in valid_pools]
            common_dates = ic_series_list[0].index
            for s in ic_series_list[1:]:
                common_dates = common_dates.intersection(s.index)
            if len(common_dates) >= 5:
                ic_matrix = pd.DataFrame(
                    {p: pool_ic_series[p].reindex(common_dates) for p in valid_pools}
                ).dropna()
                if ic_matrix.shape[1] >= 2 and ic_matrix.shape[0] >= 5:
                    corr_mat = ic_matrix.corr(method="spearman")
                    triu = corr_mat.where(
                        np.triu(np.ones(corr_mat.shape, dtype=bool), k=1)
                    )
                    valid_corrs = triu.stack().dropna()
                    rank_correlation = (
                        float(valid_corrs.mean()) if len(valid_corrs) > 0 else 0.0
                    )
                    cross_pool_corr = {
                        str(k): {str(c): float(v) for c, v in row.items()}
                        for k, row in corr_mat.iterrows()
                    }

        n_valid = len(valid_pools)
        sign_consistent = False
        if n_valid > 0:
            signs = [np.sign(pool_ics[p]) for p in valid_pools]
            majority = np.sign(sum(signs))
            consistent_count = sum(
                1 for s in signs if s == majority or (s == 0 and majority == 0)
            )
            sign_consistent = (consistent_count / n_valid) >= 0.75

        passed = n_valid >= 2 and sign_consistent and rank_correlation > 0.5

        valid_ic_values = [pool_ics[p] for p in valid_pools]
        avg_ic = float(np.mean(valid_ic_values)) if valid_ic_values else 0.0

        sorted_pools = sorted(
            [(p, pool_ics[p]) for p in valid_pools],
            key=lambda x: x[1],
            reverse=True,
        )
        best_pools = [p for p, _ in sorted_pools[:2]]
        worst_pools = (
            [p for p, _ in sorted_pools[-2:]] if len(sorted_pools) >= 2 else []
        )

        recommendations: list[str] = []
        if best_pools:
            recommendations.append(f"Factor performs best on: {', '.join(best_pools)}")
        if worst_pools:
            recommendations.append(
                f"Factor performs worst on: {', '.join(worst_pools)}"
            )
        if len(valid_pools) < len(self.pools):
            failed = [p for p in self.pools if p not in valid_pools]
            reasons = [f"{p}({pool_errors.get(p, 'unknown')})" for p in failed]
            recommendations.append(
                f"Data or evaluation failed for: {', '.join(reasons)}"
            )
        if rank_correlation <= 0.5 and n_valid >= 2:
            recommendations.append(
                f"Low cross-pool rank correlation ({rank_correlation:.3f}), "
                f"factor may not generalize across pools"
            )
        if not expression:
            recommendations.append(
                "No expression available in cache — cross-pool evaluation limited to existing factor panel"
            )

        pool_matrix: dict[str, dict[str, Any]] = {}
        for p in self.pools:
            entry: dict[str, Any] = {
                "ic_mean": pool_ics.get(p)
                if not np.isnan(pool_ics.get(p, np.nan))
                else None,
                "n_stocks": pool_n_stocks.get(p, 0),
                "factor_available": pool_has_factor.get(p, False),
            }
            if p in pool_errors:
                entry["error"] = pool_errors[p]
            pool_matrix[p] = entry

        from analysis_v2.evaluation.unified_types import GateResult

        return GateResult(
            gate_name=self.name,
            passed=bool(passed),
            score=max(0.0, avg_ic) if not np.isnan(avg_ic) else 0.0,
            evidence={
                "pool_matrix": pool_matrix,
                "rank_correlation": rank_correlation,
                "cross_pool_corr": cross_pool_corr or {},
                "pool_n_stocks": pool_n_stocks,
                "n_valid_pools": n_valid,
                "sign_consistent": sign_consistent,
                "expression_available": expression is not None,
            },
            recommendations=recommendations,
        )
