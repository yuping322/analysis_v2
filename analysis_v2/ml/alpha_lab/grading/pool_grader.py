"""pool_grader — 跨股票池 IC/IR 评估。"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic, ic_ir, ic_mean, ic_std
from analysis_v2.ml.alpha_lab.data.universe import get_pool_symbols

logger = logging.getLogger(__name__)


@dataclass
class PoolScore:
    """单个股票池的评估结果。"""

    pool: str
    n_dates: int
    n_stocks: int
    ic_mean: float
    ic_ir: float
    passed: bool

    def to_dict(self) -> dict:
        return {
            "pool": self.pool,
            "n_dates": self.n_dates,
            "n_stocks": self.n_stocks,
            "ic_mean": self.ic_mean,
            "ic_ir": self.ic_ir,
            "passed": self.passed,
        }


def evaluate_pools(
    factor_wide: pd.DataFrame,
    returns_wide: pd.DataFrame,
    pools: list[str],
    panel_for_universe: pd.DataFrame | None = None,
    min_ir: float = 0.3,
    min_dates: int = 20,
) -> dict[str, PoolScore]:
    """对多个股票池评估同一因子的 IC/IR。

    Args:
        factor_wide: (date × symbol) 因子宽面板。
        returns_wide: (date × symbol) 收益宽面板。
        pools: 池名列表（"HS300"/"ZZ500"/"ZZ1000"/"ALL"/"SMALL"）。
        panel_for_universe: 用作 universe 推断的 MultiIndex 面板（需要 market_cap）。
        min_ir: 通过阈值（|ICIR| >= min_ir 视为 passed）。
        min_dates: 最少交易天数。

    Returns:
        {pool_name: PoolScore}
    """
    out: dict[str, PoolScore] = {}
    for pool in pools:
        symbols = get_pool_symbols(pool, panel=panel_for_universe)
        if not symbols:
            logger.debug("Pool %s has no symbols, skipping", pool)
            continue
        common_syms = [s for s in factor_wide.columns if s in symbols]
        if len(common_syms) < 30:
            logger.debug("Pool %s has only %d common symbols, skip", pool, len(common_syms))
            continue
        f_w = factor_wide[common_syms]
        r_w = returns_wide[common_syms] if returns_wide is not None else None
        if r_w is None or f_w.shape[0] == 0:
            continue
        try:
            ic_series = cross_sectional_ic(f_w, r_w).dropna()
        except Exception as e:
            logger.debug("IC failed for pool %s: %s", pool, e)
            continue
        if len(ic_series) < min_dates:
            continue
        ic_m = float(ic_mean(ic_series))
        ic_s = float(ic_std(ic_series))
        ir = float(ic_ir(ic_series)) if ic_s > 0 else 0.0
        passed = abs(ir) >= min_ir
        out[pool] = PoolScore(
            pool=pool,
            n_dates=len(ic_series),
            n_stocks=len(common_syms),
            ic_mean=ic_m,
            ic_ir=ir,
            passed=passed,
        )
    return out


__all__ = ["PoolScore", "evaluate_pools"]
