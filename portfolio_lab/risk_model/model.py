"""RiskModel 数据契约（T6 §3.1）。

产出物形状被消费端 `backtesting/risk_decomp.py::factor_risk_decomposition`
定死：`(weights, factor_loadings, factor_cov, specific_risk)`。本模块只定义
契约本身与形状校验，不做任何估计逻辑（估计逻辑在 exposures.py /
factor_returns.py / covariance.py / specific_risk.py）。

口径写死（避免歧义）：
- ``specific_risk`` 存**标准差**，不是方差；
- ``factor_cov`` 存**日频**协方差，年化在消费端做；
- ``exposures`` 已标准化（去极值 → 行业中位数填充 → 市值加权去均值+等权标准差）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class RiskModel:
    """风险模型产出三元组 + 元数据。

    Attributes:
        date: 模型估计截止日（B/Σf/Δ 均对齐到这一天）。
        exposures: B，(n×k)，index=symbol，columns=factor。
        factor_cov: Σf，(k×k)，日频协方差，index=columns=factor。
        specific_risk: Δ 对角线，标准差口径（非方差），index=symbol。
        factor_returns: 当日因子收益，诊断用，可为 None。
        meta: 模型名 / 估计窗口 / 样本数等诊断信息。
    """

    date: pd.Timestamp
    exposures: pd.DataFrame
    factor_cov: pd.DataFrame
    specific_risk: pd.Series
    factor_returns: pd.Series | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def validate_risk_model(model: RiskModel) -> None:
    """契约校验（判据 1 的静态部分）：形状/索引对齐、无重复、协方差对称。

    不检查数值的经济合理性（那是判据 2/3/6 的事），只检查"这个三元组能不能
    直接喂给 risk_decomp.factor_risk_decomposition"。
    """
    exposures, factor_cov, specific_risk = (
        model.exposures,
        model.factor_cov,
        model.specific_risk,
    )

    if exposures.index.has_duplicates:
        msg = "exposures.index (symbol) 有重复"
        raise ValueError(msg)
    if exposures.columns.has_duplicates:
        msg = "exposures.columns (factor) 有重复"
        raise ValueError(msg)

    factor_names = list(exposures.columns)
    if (
        list(factor_cov.index) != factor_names
        or list(factor_cov.columns) != factor_names
    ):
        msg = "factor_cov 的 index/columns 必须与 exposures.columns 完全一致（同序）"
        raise ValueError(msg)

    if factor_cov.shape[0] != factor_cov.shape[1]:
        msg = "factor_cov 必须是方阵"
        raise ValueError(msg)

    cov = factor_cov.to_numpy()
    if cov.size and not (abs(cov - cov.T) < 1e-8).all():
        msg = "factor_cov 不对称"
        raise ValueError(msg)

    missing_specific = exposures.index.difference(specific_risk.index)
    if len(missing_specific) > 0:
        msg = (
            f"specific_risk 缺失 {len(missing_specific)} 个 exposures 里的 symbol，"
            f"例如: {list(missing_specific[:5])}"
        )
        raise ValueError(msg)

    if specific_risk.reindex(exposures.index).lt(0).any():
        msg = "specific_risk 含负值——契约要求存标准差，不能为负"
        raise ValueError(msg)

    if model.factor_returns is not None:
        extra = set(model.factor_returns.index) - set(factor_names)
        if extra:
            msg = f"factor_returns 含 exposures 之外的因子: {extra}"
            raise ValueError(msg)


__all__ = ["RiskModel", "validate_risk_model"]
