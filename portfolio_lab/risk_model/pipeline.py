"""风险模型生产流水线编排：Step 1 → Step 2 → Step 3a/3b → `RiskModel`。

对外主入口是 `run_risk_model_pipeline`：输入原始风格因子面板 + 市值/行业/
收益面板，跑完标准化 + 因子收益回归，返回 `RiskModelHistory`——一个可以
在任意历史日期上 as-of 取出 `RiskModel` 的容器（`.model_at(date)`），这样
偏误检验（判据 2/3）可以对一串历史日期分别取模型、算标准化残差。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .covariance import estimate_factor_cov
from .exposures import assemble_exposure_panels, exposures_at
from .factor_returns import estimate_factor_returns_panel
from .model import RiskModel, validate_risk_model
from .specific_risk import estimate_specific_risk


@dataclass
class RiskModelHistory:
    """一次流水线运行的全部中间产物 + as-of 取模型的入口。"""

    exposure_panels: dict[str, pd.DataFrame]
    industry_factor_names: list[str]
    factor_returns: pd.DataFrame  # date × factor
    residuals: pd.DataFrame  # date × symbol
    market_cap_panel: pd.DataFrame
    liquidity_panel: pd.DataFrame
    industry_panel: pd.DataFrame
    model_name: str = "custom"

    # Σf / Δ 超参数（透传给 estimate_factor_cov / estimate_specific_risk）
    halflife_vol: float = 42.0
    halflife_corr: float = 200.0
    newey_west_lags: int = 5
    apply_eigenfactor_adjustment: bool = True
    eigenfactor_simulations: int = 1000
    eigenfactor_scale: float = 1.4
    specific_risk_halflife: float = 90.0
    specific_risk_min_obs: int = 10
    shrinkage_n0: float = 60.0
    seed: int | None = 0

    def model_at(
        self,
        date: pd.Timestamp,
        min_factor_obs: int = 2,
        apply_eigenfactor_adjustment: bool | None = None,
    ) -> RiskModel:
        """As-of 取某一天的完整 `RiskModel`：只用 date 及之前的因子收益/残差历史。

        Args:
            date: 估计截止日，必须是 exposure_panels 覆盖的日期。
            min_factor_obs: Σf 估计所需的最少历史因子收益样本数。
            apply_eigenfactor_adjustment: 覆盖 History 级别的默认设置——用于
                判据 3 的关闭/开启对比，不传则用 History 上记录的默认值。
        """
        exposures = exposures_at(self.exposure_panels, date)

        fr_hist = self.factor_returns.loc[self.factor_returns.index <= date]
        fr_hist = fr_hist.dropna(how="all")
        if len(fr_hist) < min_factor_obs:
            raise ValueError(
                f"{date} 之前的因子收益历史样本数不足 {min_factor_obs}"
                f"（实际 {len(fr_hist)}），无法估计 Σf"
            )

        use_eigen = (
            self.apply_eigenfactor_adjustment
            if apply_eigenfactor_adjustment is None
            else apply_eigenfactor_adjustment
        )
        factor_cov = estimate_factor_cov(
            fr_hist,
            halflife_vol=self.halflife_vol,
            halflife_corr=self.halflife_corr,
            newey_west_lags=self.newey_west_lags,
            apply_eigenfactor_adjustment=use_eigen,
            eigenfactor_simulations=self.eigenfactor_simulations,
            eigenfactor_scale=self.eigenfactor_scale,
            seed=self.seed,
        )

        resid_hist = self.residuals.loc[self.residuals.index <= date]
        cap_row = self.market_cap_panel.loc[date]
        liquidity_row = self.liquidity_panel.loc[date]
        industry_row = self.industry_panel.loc[date]
        log_size = np.log(cap_row.where(cap_row > 0))

        specific_risk = estimate_specific_risk(
            resid_hist,
            log_size=log_size,
            liquidity=liquidity_row,
            industry=industry_row,
            market_cap=cap_row,
            halflife=self.specific_risk_halflife,
            min_obs=self.specific_risk_min_obs,
            shrinkage_n0=self.shrinkage_n0,
        )

        # 契约要求 specific_risk 覆盖 exposures 的全部 symbol；仍缺失的
        # （连结构化模型都填不了，比如连市值都没有）退化为截面中位数，
        # 不能是 NaN——NaN 会在 risk_decomp 里直接算出 NaN 总风险。
        specific_risk = specific_risk.reindex(exposures.index)
        fallback = specific_risk.median()
        if not np.isfinite(fallback):
            fallback = 0.0
        specific_risk = specific_risk.fillna(fallback)

        factor_returns_today = (
            self.factor_returns.loc[date] if date in self.factor_returns.index else None
        )

        model = RiskModel(
            date=pd.Timestamp(date),
            exposures=exposures,
            factor_cov=factor_cov,
            specific_risk=specific_risk,
            factor_returns=factor_returns_today,
            meta={
                "model_name": self.model_name,
                "n_factor_obs": len(fr_hist),
                "n_residual_obs_dates": len(resid_hist),
                "eigenfactor_adjustment": use_eigen,
            },
        )
        validate_risk_model(model)
        return model


def run_risk_model_pipeline(
    raw_style_panels: dict[str, pd.DataFrame],
    market_cap_panel: pd.DataFrame,
    industry_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    liquidity_panel: pd.DataFrame | None = None,
    winsor_k: float = 3.0,
    min_obs: int = 30,
    model_name: str = "custom",
    **history_kwargs,
) -> RiskModelHistory:
    """Step 1（暴露标准化）+ Step 2（因子收益回归）一次性跑完，返回历史容器。

    Σf / Δ 的估计（Step 3a/3b）延迟到 ``RiskModelHistory.model_at(date)``——
    它们天然是"某一天为止"的 as-of 估计，不适合在流水线入口一次性算好。

    Args:
        raw_style_panels: 因子名 → 原始（未标准化）风格因子面板，date×symbol。
        market_cap_panel: 市值，date×symbol。
        industry_panel: 行业代码，date×symbol。
        returns_panel: 已实现日收益，date×symbol（当日收盘相对前收盘）。
        liquidity_panel: 流动性特征（供 Δ 的结构化模型使用），缺省则该模型
            退化为跳过流动性回归项（仍可用市值+行业填补）。
        **history_kwargs: 透传给 `RiskModelHistory`（Σf/Δ 超参数）。
    """
    exposure_panels, industry_factor_names = assemble_exposure_panels(
        raw_style_panels, market_cap_panel, industry_panel, winsor_k=winsor_k
    )
    factor_returns, residuals = estimate_factor_returns_panel(
        returns_panel,
        exposure_panels,
        market_cap_panel,
        industry_factor_names,
        min_obs=min_obs,
    )
    if liquidity_panel is None:
        liquidity_panel = pd.DataFrame(
            np.nan, index=market_cap_panel.index, columns=market_cap_panel.columns
        )

    return RiskModelHistory(
        exposure_panels=exposure_panels,
        industry_factor_names=industry_factor_names,
        factor_returns=factor_returns,
        residuals=residuals,
        market_cap_panel=market_cap_panel,
        liquidity_panel=liquidity_panel,
        industry_panel=industry_panel,
        model_name=model_name,
        **history_kwargs,
    )


__all__ = ["RiskModelHistory", "run_risk_model_pipeline"]
