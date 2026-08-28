"""风险模型生产端（T6）：因子收益横截面回归 → Σf 协方差 → Δ 特异风险。

产出 `RiskModel(date, exposures, factor_cov, specific_risk, factor_returns,
meta)` 三元组（+诊断字段），形状与 `backtesting/risk_decomp.py::
factor_risk_decomposition` 的入参严格一致。

典型用法::

    from analysis_v2.factors.risk_model import run_risk_model_pipeline

    history = run_risk_model_pipeline(
        raw_style_panels={"beta": beta_panel, "momentum": mom_panel, ...},
        market_cap_panel=cap_panel,
        industry_panel=industry_panel,
        returns_panel=returns_panel,
    )
    model = history.model_at(pd.Timestamp("2026-06-30"))
    # model.exposures / model.factor_cov / model.specific_risk 直接喂给
    # backtesting.risk_decomp.factor_risk_decomposition(weights, ...)

模块划分（对应 T6 §3 三步流水线）::

    exposures.py       Step 1 — 暴露矩阵标准化 + 行业哑变量 + 国家因子
    factor_returns.py  Step 2 — 横截面 WLS（t-1 暴露配 t 日收益）
    covariance.py       Step 3a — Σf：EWMA → Newey-West → 特征值调整
    specific_risk.py    Step 3b — Δ：EWMA → 结构化模型 → 贝叶斯收缩
    model.py            RiskModel 数据契约 + 校验
    registry.py          RiskModelRegistry（barra_cn / inhouse_v1）
    pipeline.py           编排入口（本文件对外重新导出的主要内容）
"""

from __future__ import annotations

from .covariance import (
    eigenfactor_adjust,
    estimate_factor_cov,
    ewma_covariance,
    newey_west_adjust,
)
from .exposures import (
    assemble_exposure_panels,
    check_cap_weighted_style_exposure_zero,
    exposures_at,
    standardize_style_panel,
)
from .factor_returns import estimate_factor_returns_panel
from .model import RiskModel, validate_risk_model
from .pipeline import RiskModelHistory, run_risk_model_pipeline
from .registry import BARRA_TEN_STYLE_FACTORS, RiskModelRegistry, RiskModelSpec
from .specific_risk import (
    bayesian_shrinkage,
    estimate_specific_risk,
    ewma_specific_vol,
    structural_model_fill,
)

__all__ = [
    "BARRA_TEN_STYLE_FACTORS",
    "RiskModel",
    "RiskModelHistory",
    "RiskModelRegistry",
    "RiskModelSpec",
    "assemble_exposure_panels",
    "bayesian_shrinkage",
    "check_cap_weighted_style_exposure_zero",
    "eigenfactor_adjust",
    "estimate_factor_cov",
    "estimate_factor_returns_panel",
    "estimate_specific_risk",
    "ewma_covariance",
    "ewma_specific_vol",
    "exposures_at",
    "newey_west_adjust",
    "run_risk_model_pipeline",
    "standardize_style_panel",
    "structural_model_fill",
    "validate_risk_model",
]
