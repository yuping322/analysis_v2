"""pool_grader — 跨股票池 IC/IR 评估。"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic, ic_ir, ic_mean, ic_std
from analysis_v2.ml.alpha_lab.data.universe import (
    _denormalize_for_panel as _denorm,
)
from analysis_v2.ml.alpha_lab.data.universe import (
    get_pool_symbols,
)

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


def _match_pool_to_factor_columns(
    pool_symbols: set[str],
    factor_columns: pd.Index,
) -> list[str]:
    """把 pool symbols 映射到 factor_wide.columns 的格式。

    factor_columns 可能是 .XSHG/.XSHE (factors_all),pool 内部 .SH/.SZ
    (core.symbols)。两者通过 ``_denormalize_for_panel`` 桥接。
    """
    if not pool_symbols:
        return []
    cols_upper = {str(c).upper() for c in factor_columns}
    out: list[str] = []
    for sym in pool_symbols:
        candidate_a = sym
        candidate_b = _denorm_to_factorall(sym)
        if str(candidate_a).upper() in cols_upper:
            for c in factor_columns:
                if str(c).upper() == str(candidate_a).upper():
                    out.append(c)
                    break
            continue
        if candidate_b and str(candidate_b).upper() in cols_upper:
            for c in factor_columns:
                if str(c).upper() == str(candidate_b).upper():
                    out.append(c)
                    break
    seen: set[str] = set()
    out_unique: list[str] = []
    for c in out:
        if str(c).upper() not in seen:
            seen.add(str(c).upper())
            out_unique.append(c)
    return out_unique


def _denorm_to_factorall(s: str) -> str:
    """core.symbols .SH/.SZ → factors_all .XSHG/.XSHE。"""
    if not isinstance(s, str):
        return s
    base = s.split(".", 1)[0]
    if s.upper().endswith(".SH"):
        return f"{base}.XSHG"
    if s.upper().endswith(".SZ"):
        return f"{base}.XSHE"
    return s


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
        pool_syms = get_pool_symbols(pool, panel=panel_for_universe)
        if not pool_syms:
            logger.debug("Pool %s has no symbols, skipping", pool)
            continue
        common_syms = _match_pool_to_factor_columns(pool_syms, factor_wide.columns)
        if len(common_syms) < 30:
            logger.debug(
                "Pool %s: only %d matched factor columns (have %d pool syms)",
                pool, len(common_syms), len(pool_syms),
            )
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
