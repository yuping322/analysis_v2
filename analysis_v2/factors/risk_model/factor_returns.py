"""Step 2 — 因子收益横截面 WLS（T6 §3.3）。

    r_t = B_{t-1} · f_t + u_t

⚠ 全流程最容易写错的地方：必须用 **t-1** 的暴露配 **t 日**收益。本模块把
"取上一日暴露"做成显式的 ``.shift(1)``，并且设计矩阵对齐复用
``core/utils.py::align_risk_factor_panels``——中性化
（evaluation/neutralization.py::NeutralizationPipeline._build_design_matrix
委托的同一份实现）和风险模型用同一套对齐口径，两者的"因子暴露"定义不会
漂移。放在 core 是因为 factors 主层不允许依赖 evaluation（tach.toml），
core 是两边唯一的共同依赖。

权重 = sqrt(市值)（Barra 标准做法）；行业因子的市值加权和被约束为 0
（保留国家因子时的标准处理，见设计文档 §3.2 共线性处理）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from analysis_v2.core.utils import align_risk_factor_panels

if TYPE_CHECKING:
    from collections.abc import Sequence


def _constrained_wls(
    X: np.ndarray, y: np.ndarray, w: np.ndarray, C: np.ndarray | None
) -> np.ndarray:
    """等式约束加权最小二乘：min (y-Xb)'W(y-Xb) s.t. Cb=0。

    闭式解（Lagrange 乘子法）：
        b_ols = (X'WX)^-1 X'Wy
        b     = b_ols - (X'WX)^-1 C' [C(X'WX)^-1C']^-1 (C b_ols)

    W = diag(w)；用 sqrt(w) 预白化再最小二乘，数值上等价但更稳。
    用 ``pinv`` 而非 ``inv``：截面股票数不足或因子共线时 X'WX 可能病态/
    奇异，pinv 退化为最小范数解而不是直接抛异常中断整条流水线。
    """
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y * sw
    XtWX = Xw.T @ Xw
    XtWX_inv = np.linalg.pinv(XtWX)
    b_ols = XtWX_inv @ (Xw.T @ yw)

    if C is None or C.size == 0:
        return b_ols

    CB = C @ XtWX_inv @ C.T
    CB_inv = np.linalg.pinv(CB)
    correction = XtWX_inv @ C.T @ CB_inv @ (C @ b_ols)
    return b_ols - correction


def estimate_factor_returns_panel(
    returns_panel: pd.DataFrame,
    exposure_panels: dict[str, pd.DataFrame],
    market_cap_panel: pd.DataFrame,
    industry_factor_names: Sequence[str],
    min_obs: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """逐日横截面 WLS 估计因子收益，返回 (factor_returns, residuals)。

    Args:
        returns_panel: 当日已实现收益，date × symbol（``returns_panel.loc[t]``
            是"t 日收盘相对 t-1 收盘的收益"，不是前瞻收益）。
        exposure_panels: 因子名 → 暴露面板（date × symbol），**未滞后**——
            滞后在本函数内部统一处理，调用方不需要（也不应该）自己先 shift。
        market_cap_panel: 市值，date × symbol，用于 WLS 权重与行业约束权重。
        industry_factor_names: exposure_panels 中属于行业哑变量的因子名，
            用于施加"行业因子市值加权和为 0"的约束。
        min_obs: 单日回归所需的最少有效样本数，不足则跳过该日（因子收益/
            残差留空，不是留 0——0 会被误读成"当日无因子收益"而非"数据不足"）。

    Returns:
        factor_returns: date × factor（首日必然没有 t-1 暴露，不出现在结果里）。
        residuals: date × symbol（回归中未使用的 symbol 为 NaN）。
    """
    factor_names = list(exposure_panels.keys())
    aligned = align_risk_factor_panels(returns_panel, exposure_panels, factor_names)
    # ⚠ 前视闸门：所有暴露面板整体下移一天，第 t 行放的是 t-1 日的值。
    lagged = [panel.shift(1) for panel in aligned]
    cap_lagged = market_cap_panel.reindex(
        index=returns_panel.index, columns=returns_panel.columns
    ).shift(1)

    industry_set = set(industry_factor_names)
    factor_return_rows: dict[pd.Timestamp, pd.Series] = {}
    residual_rows: dict[pd.Timestamp, pd.Series] = {}

    for i, date in enumerate(returns_panel.index):
        if i == 0:
            continue  # 没有 t-1 暴露，无法回归

        y = returns_panel.loc[date]
        cap_prev = cap_lagged.loc[date]
        X = pd.DataFrame(
            {name: lagged[j].loc[date] for j, name in enumerate(factor_names)}
        )

        w_all = cap_prev.where(cap_prev > 0)
        common = y.dropna().index
        common = common.intersection(X.dropna(how="any").index)
        common = common.intersection(w_all.dropna().index)
        if len(common) < min_obs:
            continue

        y_c = y.loc[common].to_numpy(dtype=float)
        X_c = X.loc[common].to_numpy(dtype=float)
        cap_c = w_all.loc[common].to_numpy(dtype=float)
        w_c = np.sqrt(cap_c)  # WLS 权重 = sqrt(市值)

        C = None
        if industry_set:
            cap_norm = cap_c / cap_c.sum()
            C = np.zeros((1, len(factor_names)))
            for j, name in enumerate(factor_names):
                if name in industry_set:
                    C[0, j] = float((cap_norm * X.loc[common, name].to_numpy()).sum())

        b = _constrained_wls(X_c, y_c, w_c, C)
        factor_return_rows[date] = pd.Series(b, index=factor_names)
        residual_rows[date] = pd.Series(y_c - X_c @ b, index=common)

    factor_returns = pd.DataFrame(factor_return_rows).T
    if not factor_returns.empty:
        factor_returns = factor_returns.reindex(columns=factor_names)
        factor_returns.index.name = "date"

    residuals = pd.DataFrame(residual_rows).T
    if not residuals.empty:
        residuals = residuals.reindex(columns=returns_panel.columns)
        residuals.index.name = "date"

    return factor_returns, residuals


__all__ = ["estimate_factor_returns_panel"]
