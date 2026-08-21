"""T6 判据 5——标准化不变量：市值加权组合在标准化后的风格因子上暴露 ≈ 0。

同时覆盖标准化顺序里容易出错的两个环节：
- 去极值不应该把合理范围内的值也削掉；
- 行业内中位数填充应该真的按行业分组填（不是退化成全市场中位数）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.factors.risk_model.exposures import (
    check_cap_weighted_style_exposure_zero,
    industry_dummy_panels,
    standardize_style_panel,
)


def _synthetic_cross_section(seed: int = 3, n_symbols: int = 200, n_dates: int = 15):
    rng = np.random.default_rng(seed)
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    dates = pd.bdate_range("2024-03-01", periods=n_dates)
    industries = [f"IND{i}" for i in range(6)]

    industry_panel = pd.DataFrame(
        rng.choice(industries, size=(n_dates, n_symbols)), index=dates, columns=symbols
    )
    market_cap = pd.DataFrame(
        rng.lognormal(mean=8.0, sigma=1.2, size=(n_dates, n_symbols)),
        index=dates,
        columns=symbols,
    )
    raw = pd.DataFrame(
        rng.normal(loc=5.0, scale=3.0, size=(n_dates, n_symbols)),
        index=dates,
        columns=symbols,
    )
    # 随机打一批极端值和缺失值，逼真化标准化流程的三个步骤都被触发。
    extreme_mask = rng.random((n_dates, n_symbols)) < 0.02
    raw = raw.mask(extreme_mask, raw + rng.normal(loc=0, scale=200.0, size=raw.shape))
    missing_mask = rng.random((n_dates, n_symbols)) < 0.05
    raw = raw.mask(missing_mask)

    return raw, market_cap, industry_panel


def test_cap_weighted_exposure_is_approximately_zero_every_date():
    raw, market_cap, industry_panel = _synthetic_cross_section()
    standardized = standardize_style_panel(raw, market_cap, industry_panel)

    exposures = check_cap_weighted_style_exposure_zero(standardized, market_cap)

    assert len(exposures) == len(raw.index)
    assert exposures.abs().max() < 1e-6, exposures


def test_winsorize_does_not_touch_values_inside_mad_band():
    """去极值只削极端值——正常范围内的值标准化前后的相对排序不能被打乱。"""
    raw, market_cap, industry_panel = _synthetic_cross_section(seed=11)
    standardized = standardize_style_panel(raw, market_cap, industry_panel)

    date = raw.index[0]
    row_raw = raw.loc[date]
    row_std = standardized.loc[date]
    med = row_raw.median()
    mad = (row_raw - med).abs().median()
    band = 1.4826 * mad * 3.0
    inside = row_raw[(row_raw - med).abs() < band * 0.5].dropna().index

    # 标准化是严格单调（仿射）变换，带内的值排序必须与原始值排序一致。
    ranked_raw = row_raw.loc[inside].rank()
    ranked_std = row_std.loc[inside].rank()
    assert ranked_raw.equals(ranked_std)


def test_industry_median_fill_uses_industry_group_not_global_median():
    """缺失填充必须按行业分组的中位数，不能退化成全市场中位数。"""
    symbols = [f"S{i}" for i in range(20)]
    dates = pd.bdate_range("2024-05-01", periods=1)
    date = dates[0]

    # 行业 A 的值都很小，行业 B 的值都很大——全市场中位数会落在两者之间，
    # 与任一行业内中位数都明显不同，足以分辨"按行业填"还是"按全市场填"。
    industry = pd.Series(["A"] * 10 + ["B"] * 10, index=symbols)
    values = pd.Series([1.0] * 9 + [np.nan] + [100.0] * 9 + [np.nan], index=symbols)
    raw = pd.DataFrame([values], index=dates, columns=symbols)
    industry_panel = pd.DataFrame([industry], index=dates, columns=symbols)
    market_cap = pd.DataFrame(1.0, index=dates, columns=symbols)

    standardized = standardize_style_panel(raw, market_cap, industry_panel)

    # 填充后重新反推：标准化是仿射变换，用两个已知点还原出填充前的值。
    # 更直接的做法——用等权标准差校验：填充值应该让行业 A 组内方差保持很小
    # （填充值≈1），而不是被拉向全市场中位数(≈50.5)。
    z_a_filled = standardized.loc[date, "S9"]  # 行业 A 里被填充的那一个
    z_a_known = standardized.loc[date, "S0"]  # 行业 A 里已知值为 1 的
    assert abs(z_a_filled - z_a_known) < 1e-9, (
        "行业 A 内被填充的值应等于行业内中位数(=1)，标准化后应与组内已知值"
        "完全重合；若退化成全市场中位数填充则会明显偏离"
    )


def test_industry_dummy_panel_missing_industry_stays_nan_not_zero():
    symbols = ["A", "B", "C"]
    dates = pd.bdate_range("2024-06-01", periods=1)
    industry_panel = pd.DataFrame(
        [["ind1", np.nan, "ind2"]], index=dates, columns=symbols
    )

    panels = industry_dummy_panels(industry_panel)

    for name, panel in panels.items():
        assert pd.isna(panel.loc[dates[0], "B"]), (
            f"{name} 对未知行业的 B 应为 NaN，不是 0"
        )
