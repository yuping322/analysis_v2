"""T6 判据 6——经济合理性抽查：市场大跌日 Beta 因子收益为负；小盘占优日
Size 因子收益为负。

不是统计意义上的严格检验，是"符号对不对"的兜底抽查——如果这两个方向反了，
说明暴露的符号约定（比如 size 到底是 ln(市值) 还是它的负数）或回归本身
哪里翻了号，其余判据都对不上号也不会发现这种问题。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.factors.risk_model.factor_returns import estimate_factor_returns_panel


def _two_day_single_factor_case(
    exposure_values: pd.Series,
    return_slope: float,
    noise_scale: float = 1e-4,
    seed: int = 0,
):
    """day0 只用来提供 t-1 暴露；day1 的收益按 exposure_values * slope 生成，
    回归应该在 day1 上还原出接近 slope 的因子收益。"""
    rng = np.random.default_rng(seed)
    symbols = exposure_values.index
    dates = pd.bdate_range("2024-02-01", periods=2)

    style_panel = pd.DataFrame(
        [exposure_values, exposure_values], index=dates, columns=symbols
    )
    const_panel = pd.DataFrame(1.0, index=dates, columns=symbols)
    market_cap_panel = pd.DataFrame(1.0, index=dates, columns=symbols)

    r1 = return_slope * exposure_values.to_numpy() + rng.normal(
        scale=noise_scale, size=len(symbols)
    )
    returns_panel = pd.DataFrame(
        [np.zeros(len(symbols)), r1], index=dates, columns=symbols
    )

    factor_returns, _ = estimate_factor_returns_panel(
        returns_panel,
        {"style": style_panel, "const": const_panel},
        market_cap_panel,
        industry_factor_names=[],
        min_obs=10,
    )
    return factor_returns.loc[dates[1], "style"]


def test_beta_factor_return_negative_on_market_crash_day():
    rng = np.random.default_rng(1)
    beta = pd.Series(rng.uniform(0.5, 2.0, size=80), index=[f"S{i}" for i in range(80)])
    # 大跌日：跌幅与 beta 成正比（高 beta 跌得更多），slope < 0。
    recovered = _two_day_single_factor_case(beta, return_slope=-0.05)
    assert recovered < -0.01, f"大跌日 beta 因子收益应显著为负，实际 {recovered:.4f}"


def test_size_factor_return_negative_on_small_cap_outperformance_day():
    rng = np.random.default_rng(2)
    log_size = pd.Series(
        rng.uniform(8.0, 12.0, size=80), index=[f"S{i}" for i in range(80)]
    )
    # 小盘占优日：size（ln 市值）暴露越高，当日收益越低，slope < 0。
    recovered = _two_day_single_factor_case(log_size, return_slope=-0.03)
    assert recovered < -0.005, (
        f"小盘占优日 size 因子收益应显著为负，实际 {recovered:.4f}"
    )
