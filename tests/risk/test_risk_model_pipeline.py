"""T6 判据 1（契约对接）+ 判据 6（合成数据还原）。

用已知的 B（暴露矩阵，经标准化流程生成）、f（因子收益）、u（残差，已知
异质波动 σ_u）合成收益序列，跑完整生产流水线（Step 1→2→3a→3b），断言：

- 能从收益序列里基本还原出 f_t（风格因子高精度，行业+国家因子存在
  共线性——country 恰好等于全部行业哑变量之和——个体系数的可辨识度天然
  更弱，用"拟合收益"这个不受共线性影响的组合量做主判据）；
- 能大致还原出各股票的特异波动 σ_u；
- 产出的 `RiskModel` 三元组能直接喂给
  `backtesting.risk_decomp.factor_risk_decomposition` 不报错，且各项非负。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.risk_decomp import factor_risk_decomposition
from analysis_v2.factors.risk_model.exposures import assemble_exposure_panels
from analysis_v2.factors.risk_model.model import validate_risk_model
from analysis_v2.factors.risk_model.pipeline import run_risk_model_pipeline


@pytest.fixture(scope="module")
def synthetic_recovery_case():
    rng = np.random.default_rng(123)
    n_symbols = 60
    n_dates = 120
    symbols = [f"S{i:03d}" for i in range(n_symbols)]
    dates = pd.bdate_range("2023-01-02", periods=n_dates)
    industries = ["IND1", "IND2", "IND3", "IND4"]
    industry_assign = pd.Series(rng.choice(industries, size=n_symbols), index=symbols)

    style_names = ["style_a", "style_b", "style_c"]
    raw_row = {
        name: pd.Series(rng.normal(size=n_symbols), index=symbols)
        for name in style_names
    }
    # 时间不变的截面特征（只是为了让生成收益用的 B_{t-1} 可以直接从流水线自己
    # 组装出的暴露面板里取，不需要另写一套标准化逻辑去"造"真实 B）。
    raw_style_panels = {
        name: pd.DataFrame([row] * n_dates, index=dates, columns=symbols)
        for name, row in raw_row.items()
    }

    cap_row = pd.Series(
        rng.lognormal(mean=8.0, sigma=1.0, size=n_symbols), index=symbols
    )
    market_cap_panel = pd.DataFrame([cap_row] * n_dates, index=dates, columns=symbols)
    industry_panel = pd.DataFrame(
        [industry_assign] * n_dates, index=dates, columns=symbols
    )

    exposure_panels, industry_names = assemble_exposure_panels(
        raw_style_panels, market_cap_panel, industry_panel
    )
    factor_names = list(exposure_panels.keys())
    # 原始特征时间不变 → 标准化后的 B 也时间不变，取哪一天都一样。
    B = pd.DataFrame(
        {name: panel.loc[dates[0]] for name, panel in exposure_panels.items()}
    )

    total_cap = cap_row.sum()
    ind_cap_weight = {}
    for name in industry_names:
        code = name[len("ind_") :]
        members = industry_assign[industry_assign == code].index
        ind_cap_weight[name] = cap_row.loc[members].sum() / total_cap

    true_f_rows: dict[pd.Timestamp, dict[str, float]] = {}
    last_ind = industry_names[-1]
    for d in dates:
        row = dict(
            zip(style_names, rng.normal(scale=0.01, size=len(style_names)), strict=True)
        )
        row["country"] = float(rng.normal(scale=0.005))
        for name in industry_names[:-1]:
            row[name] = float(rng.normal(scale=0.015))
        # 行业因子的市值加权和被约束为 0（回归端也这么约束），用最后一个
        # 行业的系数吸收前面几个的加权和，保证生成用的真实 f 满足同一约束
        # ——否则约束回归天然无法精确还原一个"不满足约束"的真值。
        weighted_sum = sum(
            ind_cap_weight[name] * row[name] for name in industry_names[:-1]
        )
        row[last_ind] = -weighted_sum / ind_cap_weight[last_ind]
        true_f_rows[d] = row
    true_f = pd.DataFrame(true_f_rows).T.reindex(columns=factor_names)

    sigma_true = pd.Series(rng.uniform(0.005, 0.02, size=n_symbols), index=symbols)
    u = pd.DataFrame(
        rng.normal(size=(n_dates, n_symbols)) * sigma_true.to_numpy(),
        index=dates,
        columns=symbols,
    )

    returns_panel = (
        pd.DataFrame(
            true_f.to_numpy() @ B.reindex(columns=factor_names).T.to_numpy(),
            index=dates,
            columns=symbols,
        )
        + u
    )

    history = run_risk_model_pipeline(
        raw_style_panels, market_cap_panel, industry_panel, returns_panel, min_obs=15
    )

    return {
        "history": history,
        "true_f": true_f,
        "B": B,
        "sigma_true": sigma_true,
        "style_names": style_names,
        "industry_names": industry_names,
        "dates": dates,
        "symbols": symbols,
    }


def test_style_factor_returns_recovered_with_high_correlation(synthetic_recovery_case):
    case = synthetic_recovery_case
    recovered = case["history"].factor_returns
    common = recovered.index
    for name in case["style_names"]:
        corr = np.corrcoef(recovered[name], case["true_f"].loc[common, name])[0, 1]
        assert corr > 0.9, f"{name} 因子收益还原相关性过低: {corr:.3f}"


def test_fitted_returns_recovered_despite_industry_country_collinearity(
    synthetic_recovery_case,
):
    """行业哑变量 + 国家因子存在恒等共线（country ≡ Σ行业哑变量），单个行业/
    国家系数的可辨识度天然弱于风格因子；但"拟合出的收益" B·f_hat 不受这个
    共线性影响，应该紧跟 B·f_true——这才是风险模型真正要还原的量。
    """
    case = synthetic_recovery_case
    recovered = case["history"].factor_returns
    common = recovered.index
    B = case["B"].reindex(columns=recovered.columns)

    fitted_true = case["true_f"].loc[common].to_numpy() @ B.to_numpy().T
    fitted_recovered = recovered.to_numpy() @ B.to_numpy().T
    corr = np.corrcoef(fitted_true.ravel(), fitted_recovered.ravel())[0, 1]
    assert corr > 0.9, f"拟合收益相关性过低: {corr:.3f}"


def test_specific_risk_recovers_relative_ordering_of_true_sigma(
    synthetic_recovery_case,
):
    case = synthetic_recovery_case
    model = case["history"].model_at(case["dates"][-1], min_factor_obs=20)
    corr = np.corrcoef(
        model.specific_risk.reindex(case["symbols"]).to_numpy(),
        case["sigma_true"].to_numpy(),
    )[0, 1]
    assert corr > 0.5, f"特异波动还原相关性过低: {corr:.3f}"


def test_risk_model_feeds_directly_into_factor_risk_decomposition(
    synthetic_recovery_case,
):
    """判据 1：三元组直接喂给 risk_decomp.factor_risk_decomposition 不报错，
    且各项非负。"""
    case = synthetic_recovery_case
    model = case["history"].model_at(case["dates"][-1], min_factor_obs=20)
    validate_risk_model(model)  # 契约层再校验一次，双保险

    rng = np.random.default_rng(9)
    raw_w = rng.random(len(case["symbols"]))
    weights = dict(zip(case["symbols"], raw_w / raw_w.sum(), strict=True))

    result = factor_risk_decomposition(
        weights, model.exposures, model.factor_cov, model.specific_risk
    )

    assert result["total_risk"] >= 0
    assert result["factor_risk"] >= 0
    assert result["specific_risk"] >= 0
    assert np.isfinite(result["total_risk"])
    # 因子风险 + 特异风险的平方和应约等于总风险平方（无交叉项，定义使然）。
    assert result["total_risk"] == pytest.approx(
        np.sqrt(result["factor_risk"] ** 2 + result["specific_risk"] ** 2), rel=1e-6
    )
