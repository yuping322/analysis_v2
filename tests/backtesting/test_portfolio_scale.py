"""T4 判据 3 — 规模测试.

n ∈ {500, 2000, 4000}，k≈40（10 风格 + ~30 行业 + 1 国家因子，仿真 Barra
口径），合成数据（沙箱没有真实历史数据，见任务文档 §5 判据 3）。断言
``status == "optimal"`` 并记录收敛耗时——不接受"减少持仓数"这种绕过方式。

求解器选择：OSQP（T2 遗留默认）在这个约束密度下 n 越大越容易退化到
``optimal_inaccurate``/``user_limit``（ADMM 迭代数随约束数增长），实测在
n=4000 时经常不收敛；改用 CLARABEL（内点法，原生支持二次约束）后三档均
稳定收敛在 1 秒以内——见 ``builder.py::_select_solver_kwargs`` 的路由逻辑
与其上的实测记录。这里再跑一遍验证该路由确实达标，而不是重复推导。
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.portfolio.builder import PortfolioBuilder
from analysis_v2.backtesting.portfolio.constraints import ConstraintSet
from tests.backtesting.portfolio_fixtures import (
    make_industry,
    make_risk_model,
    make_symbols,
)

pytestmark = pytest.mark.slow

# 300s budget per scale point is generous headroom over the ~1s observed —
# guards against pathological regressions without being a tight timing
# assertion (CI hardware varies).
TIME_BUDGET_SECONDS = 300.0


@pytest.mark.parametrize("n", [500, 2000, 4000])
def test_scale_converges_to_optimal(n: int) -> None:
    rng = np.random.default_rng(100 + n)
    symbols = make_symbols(n)
    industry = make_industry(symbols, n_industries=30, seed=100 + n)
    risk_model = make_risk_model(symbols, industry, n_style=10, seed=100 + n)
    # k = 10 style + 30 industry + 1 country = 41 ~= 40, matching the task's
    # "k≈40" target.
    assert risk_model.exposures.shape[1] == pytest.approx(41, abs=2)

    alpha = pd.Series(rng.normal(size=n), index=symbols)
    benchmark_weights = pd.Series(rng.dirichlet(np.ones(n)), index=symbols)
    prev_weights = benchmark_weights.copy()

    cs = ConstraintSet(
        benchmark="test_index",
        active_stock_dev=0.02,
        style_bounds=0.3,
        industry_dev=0.05,
        constituent_min=0.5,
        turnover_limit=0.3,
    )
    builder = PortfolioBuilder(cs)

    t0 = time.perf_counter()
    result = builder.build(
        alpha,
        risk_model,
        benchmark_weights=benchmark_weights,
        prev_weights=prev_weights,
        industry=industry,
    )
    elapsed = time.perf_counter() - t0

    assert result.status == "optimal", f"n={n}: status={result.status}"
    assert elapsed < TIME_BUDGET_SECONDS, f"n={n}: took {elapsed:.1f}s"
    assert abs(result.weights.sum() - 1.0) < 1e-4
    assert len(result.weights) == n

    print(
        f"\n[scale] n={n} k={risk_model.exposures.shape[1]} "
        f"status={result.status} time={elapsed:.3f}s"
    )
